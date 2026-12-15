import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .taxonomy import Taxonomy


SYSTEM_RESUME = (
    "上一次模型调用未能完成。请结合本会话已保存的内容、工具结果与产物，从当前进度继续完成"
    "用户原任务，不要从头开始，不要重复已完成的操作。不能确认操作是否成功时先核实状态，"
    "不要盲目重复执行。直接继续，不要开场白。"
)
OUTPUT_LIMIT_RESUME = (
    "上一段回复因输出长度上限中断。请从已保存的进度继续完成原任务，"
    "不要重复已生成的内容和已成功的操作"
)
SKILL = re.compile(
    r"^\s*(?:please\s+)?load\s*\[skill\s+([a-z0-9_-]+)\]\s*(?:and follow its instructions\.?)?",
    re.I,
)
METADATA = re.compile(
    r"\[附件文件:[^\]]*\]|<mobilework-attachment-policy>.*?</mobilework-attachment-policy>"
    r"|<memory_context>.*?</memory_context>"
    r"|[（(]\s*执行附注[：:]\s*除非上文[^）)]*[）)]",
    re.I | re.S,
)
TOOL_TRANSCRIPT = re.compile(r"\bCalled the [\w.-]+ tool with the following input[:：]", re.I)
SCHEDULED_RUN = re.compile(
    r"本次执行开始于\s*20\d{2}[-/]\d{1,2}[-/]\d{1,2}[^。]{0,48}。"
    r"以上是历史执行记录，请把本次视为一次新的任务执行。"
)
SOURCE_FIELDS = (
    "trace_id", "session_id", "res.user.name", "start_time", "input_value",
    "span_name", "parent_span_id", "attr.input.x_msg_id",
)


@dataclass(slots=True)
class Request:
    trace_id: str
    session_id: str
    user_name: str
    start_time: str
    message_id: str
    is_root: bool
    category: str
    features: str
    offset: int
    size: int


def filter_reason(row: dict[str, str], raw: str, is_root: bool) -> str | None:
    span = row["span_name"]
    if span.startswith("mobile_work.tool."):
        return "纯工具调用"
    if raw == SYSTEM_RESUME or (len(raw) < 260 and raw.startswith(OUTPUT_LIMIT_RESUME)):
        return "系统内部续跑"
    if raw.startswith("【已有记忆】") and "请输出整合后的完整记忆摘要" in raw:
        return "系统记忆汇总"
    if SCHEDULED_RUN.search(raw[:1000]) or raw.startswith("你是邮件指令守卫后台执行体。握手目录"):
        return "系统后台执行"
    if not is_root and not (span == "mobile_work.llm" and row["attr.input.x_msg_id"].strip()):
        return "其他非用户输入日志"
    if not raw:
        return "无输入内容"
    return None


def extract_body(raw: str) -> tuple[str, str]:
    body = METADATA.sub(" ", raw.replace("\\n", "\n")).strip()
    body = re.sub(
        r"^【技能实测】只输出结果，不要调用任何工具、不要读写文件、不要执行命令，"
        r"总长度不超过\s*\d+\s*字。\s*",
        "",
        body,
    ).strip()
    # A tool transcript inside a trace can follow a genuine user message.
    transcript = TOOL_TRANSCRIPT.search(body)
    if transcript:
        body = body[:transcript.start()].strip()
    header = SKILL.match(body)
    if header:
        return unicodedata.normalize("NFKC", body[header.end():].strip()), header[1].lower()
    return unicodedata.normalize("NFKC", body), ""


def collect(
    source: Path, spool: BinaryIO, taxonomy: Taxonomy
) -> tuple[list[Request], Counter[str], int]:
    csv.field_size_limit(16 * 1024 * 1024)
    traces: dict[str, Request] = {}
    counts: Counter[str] = Counter()
    total = 0
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if not rows.fieldnames or (missing := set(SOURCE_FIELDS) - set(rows.fieldnames)):
            fields = missing if rows.fieldnames else set(SOURCE_FIELDS)
            raise ValueError(f"输入 CSV 缺少字段：{', '.join(sorted(fields))}")
        for row in rows:
            total += 1
            if None in row or any(row[name] is None for name in SOURCE_FIELDS):
                raise ValueError(f"输入 CSV 第 {rows.line_num} 行列数与表头不一致")
            raw = row["input_value"]
            value = raw.strip()
            is_root = row["span_name"] == "mobile_work.session" and not row["parent_span_id"].strip()
            if reason := filter_reason(row, value, is_root):
                counts[reason] += 1
                continue
            body, skill = extract_body(value)
            # An attachment without an accompanying prompt still represents a submission.
            if not body and not skill and "[附件文件:" not in value:
                reason = "纯工具调用" if TOOL_TRANSCRIPT.match(value) else "无输入内容"
                counts[reason] += 1
                continue
            trace_id = row["trace_id"].strip()
            if not trace_id:
                raise ValueError(f"输入 CSV 第 {rows.line_num} 行的 trace_id 为空")
            message_id = row["attr.input.x_msg_id"].strip()
            existing = traces.get(trace_id)
            if existing:
                counts["同一 trace 的重复记录"] += 1
                if existing.is_root or not is_root:
                    if not existing.message_id:
                        existing.message_id = message_id
                    continue
                message_id = message_id or existing.message_id
            category, template = taxonomy.classify(body, skill)
            content = template or body
            if not content and skill:
                content = f"技能 {skill}"
            if len(raw) > 32767:
                raise ValueError(f"输入 CSV 第 {rows.line_num} 行的 input_value 超出 Excel 单元格长度")
            encoded = raw.encode("utf-8")
            offset = spool.tell()
            spool.write(encoded)
            traces[trace_id] = Request(
                trace_id, row["session_id"], row["res.user.name"], row["start_time"],
                message_id, is_root, category, content[:700], offset, len(encoded),
            )

    requests: list[Request] = []
    messages: dict[tuple[str, str], int] = {}
    for request in traces.values():
        if not request.session_id or not request.message_id:
            requests.append(request)
            continue
        key = request.session_id, request.message_id
        previous = messages.get(key)
        if previous is None:
            messages[key] = len(requests)
            requests.append(request)
            continue
        counts["同会话同消息 ID 的重复执行"] += 1
        old = requests[previous]
        if request.is_root > old.is_root or (
            request.is_root == old.is_root and request.start_time < old.start_time
        ):
            requests[previous] = request
    return requests, counts, total
