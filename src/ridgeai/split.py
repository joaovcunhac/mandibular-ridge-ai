"""Patient-level, class-stratified train/val/test split for YOLOv7.

All images of one patient go to the same split, so the model is never
evaluated on a patient it saw during training (data leakage). Classes are
kept as balanced as possible across splits.

Split sizes are approximate: the split is done in whole patients, using
StratifiedGroupKFold folds of size ~test_frac and ~val_frac.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_COLUMNS = ("image", "patient_id", "label")


def _one_fold(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.Index, pd.Index]:
    """Return (rest_index, held_out_index), holding out one fold of size ~frac."""
    n_splits = max(2, round(1 / frac))
    n_patients = df["patient_id"].nunique()
    if n_patients < n_splits:
        raise ValueError(
            f"Need at least {n_splits} patients to hold out {frac:.0%}, found {n_patients}."
        )
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_pos, held_pos = next(sgkf.split(df, df["label"], groups=df["patient_id"]))
    return df.index[rest_pos], df.index[held_pos]


def split_manifest(
    manifest: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a copy of the manifest with a 'split' column (train/val/test)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to less than 1.")

    df = manifest.reset_index(drop=True).copy()
    df["patient_id"] = df["patient_id"].astype(str)

    rest_idx, test_idx = _one_fold(df, test_frac, seed)
    rest = df.loc[rest_idx]
    # val_frac is a fraction of the whole dataset, so rescale it to the remainder
    train_idx, val_idx = _one_fold(rest, val_frac / (1 - test_frac), seed)

    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    check_no_leakage(df)
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """Raise if any patient appears in more than one split."""
    splits_per_patient = df.groupby("patient_id")["split"].nunique()
    leaked = splits_per_patient[splits_per_patient > 1]
    if not leaked.empty:
        raise AssertionError(f"Patients in more than one split: {list(leaked.index)}")


def write_outputs(df: pd.DataFrame, out_dir: Path) -> None:
    """Write YOLOv7 image lists and the manifest with its split column."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        paths = df.loc[df["split"] == name, "image"].astype(str)
        (out_dir / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    df.to_csv(out_dir / "split_manifest.csv", index=False)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Images per class and split, plus patients per split."""
    table = pd.crosstab(df["label"], df["split"], margins=True, margins_name="total")
    patients = df.groupby("split")["patient_id"].nunique().rename("patients")
    table.loc["patients"] = patients.reindex(table.columns).fillna(df["patient_id"].nunique())
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with image, patient_id, label")
    parser.add_argument("--out", type=Path, default=Path("data/splits"), help="output folder")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = pd.read_csv(args.manifest)
    df = split_manifest(manifest, args.val_frac, args.test_frac, args.seed)
    write_outputs(df, args.out)
    print(summary(df).to_string())
    print(f"\nWritten to {args.out}/")


if __name__ == "__main__":
    main()
