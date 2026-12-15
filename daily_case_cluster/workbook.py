from collections import Counter, defaultdict
from pathlib import Path
from typing import BinaryIO

from xlsxwriter import Workbook

from .clustering import cluster_category
from .ingest import Request


DETAIL_COLUMNS = (
    "trace_id", "session_id", "res.user.name", "请求时间", "input_value", "簇 ID",
    "类别规则分", "簇中心距离",
)
EXCEL_DATA_ROWS = 1_048_575


def write_workbook(
    destination: Path,
    categories: tuple[str, ...],
    requests: list[Request],
    excluded: Counter[str],
    total: int,
    spool: BinaryIO,
) -> None:
    grouped: dict[str, list[Request]] = defaultdict(list)
    for request in requests:
        grouped[request.category].append(request)
    if any(len(group) > EXCEL_DATA_ROWS for group in grouped.values()):
        raise ValueError("单个类别的记录数超过 Excel 工作表行数上限")

    options = {
        "constant_memory": True,
        "tmpdir": str(destination.parent),
        "strings_to_urls": False,
        "strings_to_formulas": False,
    }
    with Workbook(str(destination), options) as workbook:
        header = workbook.add_format(
            {"bold": True, "font_color": "white", "bg_color": "#254A63", "valign": "vcenter"}
        )
        percent = workbook.add_format({"num_format": "0.00%"})
        count = workbook.add_format({"num_format": "#,##0"})
        distance_format = workbook.add_format({"num_format": "0.0000"})
        summary = workbook.add_worksheet("总览")
        summary.set_column("A:A", 34)
        summary.set_column("B:C", 16)
        summary.set_column("E:E", 35)
        summary.set_column("F:F", 16)
        summary.freeze_panes(1, 0)
        summary.write_row(0, 0, ("类别", "请求数", "占比"), header)
        summary.write_row(0, 4, ("处理统计", "记录数"), header)
        metrics = (
            ("源 CSV 记录数", total), ("有效用户请求数", len(requests)),
            ("过滤及去重记录数", sum(excluded.values())), *sorted(excluded.items()),
        )
        for index in range(max(len(categories) + 1, len(metrics))):
            row = index + 1
            if index < len(categories):
                name = categories[index]
                size = len(grouped.get(name, ()))
                summary.write_string(row, 0, name)
                summary.write_number(row, 1, size, count)
                summary.write_number(row, 2, size / len(requests) if requests else 0, percent)
            elif index == len(categories):
                summary.write_string(row, 0, "合计", header)
                summary.write_number(row, 1, len(requests), count)
                summary.write_number(row, 2, 1 if requests else 0, percent)
            if index < len(metrics):
                name, value = metrics[index]
                summary.write_string(row, 4, name)
                summary.write_number(row, 5, value, count)

        for name in categories:
            sheet = workbook.add_worksheet(name)
            sheet.freeze_panes(1, 0)
            sheet.set_column("A:B", 31)
            sheet.set_column("C:C", 22)
            sheet.set_column("D:D", 32)
            sheet.set_column("E:E", 96)
            sheet.set_column("F:F", 10)
            sheet.set_column("G:H", 14)
            sheet.set_default_row(17)
            sheet.set_row(0, 24)
            sheet.write_row(0, 0, DETAIL_COLUMNS, header)
            group = grouped.get(name, [])
            if group:
                sheet.autofilter(0, 0, len(group), len(DETAIL_COLUMNS) - 1)
            print(f"写入 {name}（{len(group):,}）", flush=True)
            for row, (cluster, request, distance) in enumerate(cluster_category(group), start=1):
                spool.seek(request.offset)
                raw = spool.read(request.size).decode("utf-8")
                values = (request.trace_id, request.session_id, request.user_name, request.start_time, raw)
                for column, value in enumerate(values):
                    sheet.write_string(row, column, value)
                sheet.write_number(row, 5, cluster)
                sheet.write_number(row, 6, request.category_score)
                sheet.write_number(row, 7, distance, distance_format)
