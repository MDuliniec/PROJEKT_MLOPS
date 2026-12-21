import argparse
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (
    finite_only, flag, load_data, make_detector, sanitize, subsample_benign, window_metrics,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/cic_ids2017_clean.parquet"))
    p.add_argument("--features", type=Path, default=Path("features.json"))
    p.add_argument("--holdout-attacks", default="DDoS",
                   help="etykiety ataków po przecinku, których nie ma w treningu")
    p.add_argument("--test-size", type=float, default=0.3,
                   help="część pozostałych danych, która trafia do testu")
    p.add_argument("--models", default="rf,iforest", help="lista: rf, iforest")
    p.add_argument("--max-train-benign", type=int, default=500_000,
                   help="limit wierszy ruchu normalnego w treningu (ataki zostają wszystkie)")
    p.add_argument("--fpr-target", type=float, default=0.01,
                   help="Isolation Forest: docelowy odsetek fałszywych alarmów na treningu")
    p.add_argument("--experiment", default="ids-new-attacks")
    p.add_argument("--out-dir", type=Path, default=Path("reports"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def split_data(df, args):
    holdout = [x.strip() for x in args.holdout_attacks.split(",") if x.strip()]
    attacks = set(df.loc[df["is_attack"] == 1, "Label"])
    unknown = [x for x in holdout if x not in attacks]
    if unknown or not holdout:
        raise ValueError(f"Nieznane ataki: {unknown}. Dostępne: {sorted(attacks)}")

    hidden = df["Label"].isin(holdout)
    rest = df[~hidden]
    train, test = train_test_split(
        rest, test_size=args.test_size, stratify=rest["Label"], random_state=args.seed
    )
    train = subsample_benign(train, args.max_train_benign, args.seed)
    test = pd.concat([test, df[hidden]], ignore_index=True)
    return train, test, holdout


def mean_flagged(flagged, mask):
    return flagged[mask].mean() if mask.any() else float("nan")


def main():
    args = parse_args()
    df, features = load_data(args.data, args.features)
    train, test, holdout = split_data(df, args)
    seen_labels = set(train["Label"])
    atk = test["is_attack"].to_numpy() == 1
    is_seen = test["Label"].isin(seen_labels).to_numpy()

    print(f"Ukryte przed treningiem: {holdout}")
    print(f"Trening: {len(train)} wierszy, etykiety: {sorted(seen_labels)}")
    print(f"Test:    {len(test)} wierszy")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment(args.experiment)
    all_tables = []

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        detector = make_detector(name, seed=args.seed, fpr_target=args.fpr_target).fit(train, features)
        flagged = flag(detector, test)

        table = (test.assign(flagged=flagged)
                 .groupby("Label")
                 .agg(n=("flagged", "size"), flagged_rate=("flagged", "mean"))
                 .reset_index())
        table.insert(0, "model", name)
        table["seen_in_train"] = table["Label"].isin(seen_labels)
        all_tables.append(table)

        overall = window_metrics(atk, flagged)
        metrics = {
            "recall_unseen_attacks": mean_flagged(flagged, atk & ~is_seen),
            "recall_seen_attacks": mean_flagged(flagged, atk & is_seen),
            "fpr_test": overall["fpr"],
            "f1_test": overall["f1_attack"],
            "precision_test": overall["precision_attack"],
        }
        for label in sorted(set(test.loc[atk, "Label"])):
            metrics[f"recall_{sanitize(label)}"] = flagged[(test["Label"] == label).to_numpy()].mean()

        with mlflow.start_run(run_name=f"new-attacks-{name}"):
            mlflow.log_params({
                "model": name, "holdout_attacks": ",".join(holdout), "test_size": args.test_size,
                "n_train": len(train), "n_test": len(test), "fpr_target": args.fpr_target,
                "seed": args.seed,
            })
            mlflow.log_metrics(finite_only(metrics))
            csv_path = args.out_dir / f"new_attacks_{name}.csv"
            table.to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path))

        print(f"\n=== {name} ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    summary = pd.concat(all_tables, ignore_index=True)
    summary.to_csv(args.out_dir / "new_attacks.csv", index=False)
    print(f"\nTabela (model x etykieta): {args.out_dir / 'new_attacks.csv'}")
    print("flagged_rate: dla ataków = recall, dla BENIGN = odsetek fałszywych alarmów (FPR)")


if __name__ == "__main__":
    main()
