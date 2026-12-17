import argparse
import csv
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from .ingest import collect
from .taxonomy import Taxonomy
from .workbook import write_workbook


def run(
    input_path: Path, output: Path | None, config: Path | None, *,
    use_llm: bool = False, llm_max_reviews: int | None = None, llm_workers: int = 3,
    llm_review_percent: int = 50,
) -> Path:
    input_path = input_path.resolve(strict=True)
    source = input_path / "input_values1.csv" if input_path.is_dir() else input_path
    if source.suffix.lower() != ".csv" or not source.is_file():
        raise ValueError("请提供日目录（包含 input_values1.csv）或指定导出的 CSV 文件")
    date = source.parent.name
    default_name = (
        f"Daily-Case-Cluster-{date}.xlsx" if re.fullmatch(r"\d{8}", date) else "Daily-Case-Cluster.xlsx"
    )
    destination = (output or source.parent / default_name).resolve()
    if destination.suffix.lower() != ".xlsx":
        raise ValueError("输出文件的扩展名须为 .xlsx")
    if destination.exists():
        raise FileExistsError(f"输出文件已存在：{destination}")

    taxonomy = Taxonomy(config)
    reviewer = None
    if use_llm:
        from .llm_review import LLMReviewer
        if not 1 <= llm_review_percent <= 100:
            raise ValueError("LLM 送审比例应为 1 到 100 之间的整数")
        if (llm_max_reviews is not None and llm_max_reviews < 1) or llm_workers < 1:
            raise ValueError("LLM 复核上限和并发数应为正整数")
        reviewer = LLMReviewer(
            taxonomy, llm_max_reviews, llm_workers, review_percent=llm_review_percent,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".daily-cluster-") as scratch:
        stage = Path(scratch) / destination.name
        with TemporaryFile(dir=scratch) as spool:
            print(f"读取 {source}", flush=True)
            requests, excluded, total = collect(
                source, spool, taxonomy, track_uncertainty=reviewer is not None,
            )
            print(f"源记录 {total:,}，有效请求 {len(requests):,}，过滤及去重 {sum(excluded.values()):,}", flush=True)
            if reviewer is not None:
                reviewer.apply(requests)
            write_workbook(stage, taxonomy.names, requests, excluded, total, spool)
        # Publish the complete workbook and preserve any file created concurrently.
        if os.name == "nt":
            stage.rename(destination)
        else:
            os.link(stage, destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="将每日 MobileWork 导出的用户请求分类、聚类并保存为 Excel")
    parser.add_argument("input", type=Path, metavar="INPUT", help="日目录或 input_values1.csv")
    parser.add_argument("--output", type=Path, metavar="XLSX", help="默认写回输入 CSV 所在目录")
    parser.add_argument("--config", type=Path, metavar="JSON", help="自定义类别配置")
    parser.add_argument("--use-llm", action=argparse.BooleanOptionalAction, default=False, help="启用 LLM 复核不确定请求")
    parser.add_argument("--llm-review-percent", type=int, default=50, help="目标送审比例，按候选记录数计算（默认 50）")
    parser.add_argument("--llm-max-reviews", type=int, help="可选的单次送审组数硬上限")
    parser.add_argument("--llm-workers", type=int, default=3, help="LLM 复核并发批次数")
    args = parser.parse_args()
    try:
        destination = run(
            args.input, args.output, args.config, use_llm=args.use_llm,
            llm_max_reviews=args.llm_max_reviews, llm_workers=args.llm_workers,
            llm_review_percent=args.llm_review_percent,
        )
    except (OSError, ValueError, KeyError, csv.Error, re.error) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"已保存 {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
