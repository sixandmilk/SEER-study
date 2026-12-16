"""Collect test metrics for one routing sweep."""
import argparse
import csv
import re
from pathlib import Path


def read_metrics(directory):
    reports = sorted(directory.glob("test_report*.csv"))
    if len(reports) != 1:
        return {}
    with reports[0].open(encoding="utf-8-sig", newline="") as source:
        return {
            row[1]: float(row[2])
            for row in list(csv.reader(source))[1:]
            if len(row) >= 3 and row[1] in ("mse_norm", "mae_norm") and row[2].strip()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--succeeded", nargs="*", default=[])
    parser.add_argument("--failed", nargs="*", default=[])
    args = parser.parse_args()

    rows = [("experiment", "routing_mode", "k", "top_p", "seed", "horizon",
             "status", "mse_norm", "mae_norm")]
    for status, experiments in (("succeeded", args.succeeded), ("failed", args.failed)):
        for experiment in experiments:
            mode, option, value, seed, horizon = re.fullmatch(
                r"(topk|topp)_(k|top_p)([^_]+)_seed(-?\d+)_h(\d+)", experiment
            ).groups()
            metrics = read_metrics(args.batch / experiment)
            rows.append((
                experiment, mode, int(value) if option == "k" else None,
                float(value) if option == "top_p" else None, int(seed), int(horizon),
                status, metrics.get("mse_norm"), metrics.get("mae_norm"),
            ))

    args.batch.mkdir(parents=True, exist_ok=True)
    try:
        from openpyxl import Workbook
    except ImportError:
        output = args.batch / "metrics.csv"
        with output.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(rows)
        print(f"openpyxl unavailable. Excel-compatible CSV saved to {output}")
        return

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Test metrics"
    for row in rows:
        sheet.append(row)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    output = args.batch / "metrics.xlsx"
    workbook.save(output)
    print(f"Test metrics saved to {output}")


if __name__ == "__main__":
    main()
