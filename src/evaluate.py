import csv
from pathlib import Path
from typing import Dict

def append_metrics_csv(csv_path, row):
    header = list(row.keys())
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header:
            w.writeheader()
        w.writerow(row)