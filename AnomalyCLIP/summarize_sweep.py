#!/usr/bin/env python3
import argparse
import re
from pathlib import Path


MEAN_PATTERN = re.compile(r"\|\s*mean\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|")


def parse_mean_metrics(log_path: Path):
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    matches = MEAN_PATTERN.findall(text)
    if not matches:
        return None
    image_auroc, image_ap = matches[-1]
    return float(image_auroc), float(image_ap)


def collect_rows(root: Path):
    rows = []
    for log_path in sorted(root.rglob("log.txt")):
        metrics = parse_mean_metrics(log_path)
        if metrics is None:
            continue
        image_auroc, image_ap = metrics
        rows.append((log_path.parent.relative_to(root).as_posix(), image_auroc, image_ap))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="./results/sweeps")
    parser.add_argument("--sort-by", choices=["auroc", "ap", "name"], default="auroc")
    args = parser.parse_args()

    root = Path(args.root)
    rows = collect_rows(root)
    if not rows:
        print(f"no log.txt with mean metrics found under {root}")
        return

    if args.sort_by == "auroc":
        rows.sort(key=lambda row: (-row[1], -row[2], row[0]))
    elif args.sort_by == "ap":
        rows.sort(key=lambda row: (-row[2], -row[1], row[0]))
    else:
        rows.sort(key=lambda row: row[0])

    name_width = max(len("run"), max(len(row[0]) for row in rows))
    print(f"{'run'.ljust(name_width)}  image_auroc  image_ap")
    print(f"{'-' * name_width}  -----------  --------")
    for run_name, image_auroc, image_ap in rows:
        print(f"{run_name.ljust(name_width)}  {image_auroc:11.1f}  {image_ap:8.1f}")


if __name__ == "__main__":
    main()
