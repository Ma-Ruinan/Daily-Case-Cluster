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


def run(input_path: Path, output: Path | None, config: Path | None) -> Path:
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".daily-cluster-") as scratch:
        stage = Path(scratch) / destination.name
        with TemporaryFile(dir=scratch) as spool:
            print(f"读取 {source}", flush=True)
            requests, excluded, total = collect(source, spool, taxonomy)
            print(f"源记录 {total:,}，有效请求 {len(requests):,}，过滤及去重 {sum(excluded.values()):,}", flush=True)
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
    args = parser.parse_args()
    try:
        destination = run(args.input, args.output, args.config)
    except (OSError, ValueError, KeyError, csv.Error, re.error) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"已保存 {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
