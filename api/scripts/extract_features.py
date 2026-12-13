"""Jednorazowy skrypt: wyciąga listę cech i przykładowy wiersz z pliku CSV CIC-IDS2017.

Użycie (z folderu api):
    python scripts/extract_features.py <ścieżka do pliku CSV>
"""

import csv
import json
import math
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
api_dir = Path(__file__).resolve().parent.parent 

with open(csv_path, newline="", encoding="latin-1") as f:
    reader = csv.reader(f)
    header = [name.strip() for name in next(reader)] 

    for row in reader:
        values = dict(zip(header, row))  
        if values["Label"] != "BENIGN":
            continue
        numbers = {k: float(v) for k, v in values.items() if k != "Label"}
        if all(math.isfinite(x) for x in numbers.values()): 
            break

features = list(numbers.keys())

features_file = api_dir / "app" / "features.json"
sample_file = api_dir / "tests" / "sample_flow.json"
features_file.write_text(json.dumps(features, indent=2), encoding="utf-8")
sample_file.write_text(json.dumps(numbers, indent=2), encoding="utf-8")

print(f"Zapisano {len(features)} cech i przykładowy wiersz.")