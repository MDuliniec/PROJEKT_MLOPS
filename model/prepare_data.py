import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = "fastparquet"
NON_FEATURES = ["Label", "is_attack", "day"]

FILES = {
    "mon":      "Monday-WorkingHours.pcap_ISCX.csv",
    "tue":      "Tuesday-WorkingHours.pcap_ISCX.csv",
    "wed":      "Wednesday-workingHours.pcap_ISCX.csv",
    "thu_web":  "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "thu_inf":  "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "fri_morn": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "fri_scan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "fri_ddos": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}


def read_csv(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def load_day(day, path):
    df = read_csv(path)
    df.columns = df.columns.str.strip()

    dup = "Fwd Header Length.1"
    if dup in df.columns:
        if not df[dup].equals(df["Fwd Header Length"]):
            raise ValueError(f"{path.name}: {dup} różni się od Fwd Header Length")
        df = df.drop(columns=dup)

    df["day"] = day
    feature_cols = [c for c in df.columns if c not in NON_FEATURES]
    df[feature_cols] = df[feature_cols].astype("float32")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"),
                        help="folder z plikami CSV (domyślnie data/raw)")
    parser.add_argument("--out", type=Path,
                        default=Path("data/processed/cic_ids2017_clean.parquet"))
    parser.add_argument("--features-out", type=Path, default=Path("features.json"))
    args = parser.parse_args()

    frames = []
    for day, filename in FILES.items():
        path = args.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Brak pliku: {path}")
        print(f"Wczytuję {filename}")
        frames.append(load_day(day, path))

    columns = [list(f.columns) for f in frames]
    if any(set(c) != set(columns[0]) for c in columns):
        raise ValueError("Pliki CSV mają różne zestawy kolumn")

    df = pd.concat(frames, ignore_index=True)
    del frames

    df["Label"] = df["Label"].str.replace(r"^Web Attack\s*\S\s*", "Web Attack - ", regex=True)
    df["is_attack"] = (df["Label"] != "BENIGN").astype(int)

    features = [c for c in df.columns if c not in NON_FEATURES]

    finite = np.ones(len(df), dtype=bool)
    for c in features:
        finite &= np.isfinite(df[c].to_numpy())
    n_bad = int((~finite).sum())

    clean = df.loc[finite].drop_duplicates().reset_index(drop=True)
    n_dup = len(df) - n_bad - len(clean)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(args.out, index=False, engine=ENGINE)
    args.features_out.parent.mkdir(parents=True, exist_ok=True)
    args.features_out.write_text(json.dumps(features, indent=2), encoding="utf-8")

    print(f"\nWiersze: {len(df)} -> {len(clean)} "
          f"(usunięto {n_bad} z NaN/inf i {n_dup} duplikatów)")
    print(f"Cechy: {len(features)} -> {args.features_out}")
    print(f"Dane:  {args.out}")
    print(clean["Label"].value_counts())


if __name__ == "__main__":
    main()
