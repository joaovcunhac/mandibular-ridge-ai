import numpy as np
import pandas as pd
import pytest

from ridgeai.split import check_no_leakage, split_manifest, write_outputs


def make_manifest(n_patients=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        label = ["I", "II", "III", "IV"][p % 4]
        for k in range(rng.integers(1, 4)):  # 1 to 3 images per patient
            rows.append({"image": f"data/images/P{p:03d}_{k}.png", "patient_id": f"P{p:03d}", "label": label})
    return pd.DataFrame(rows)


def test_no_patient_in_two_splits():
    df = split_manifest(make_manifest())
    assert df.groupby("patient_id")["split"].nunique().max() == 1


def test_every_image_assigned_once():
    manifest = make_manifest()
    df = split_manifest(manifest)
    assert len(df) == len(manifest)
    assert set(df["split"]) == {"train", "val", "test"}


def test_sizes_roughly_match_fractions():
    df = split_manifest(make_manifest(n_patients=200))
    patients = df.groupby("split")["patient_id"].nunique() / df["patient_id"].nunique()
    assert patients["test"] == pytest.approx(0.15, abs=0.05)
    assert patients["val"] == pytest.approx(0.15, abs=0.05)


def test_every_class_in_every_split():
    df = split_manifest(make_manifest(n_patients=200))
    assert (pd.crosstab(df["label"], df["split"]) > 0).all().all()


def test_same_seed_same_split():
    m = make_manifest()
    assert split_manifest(m, seed=1)["split"].equals(split_manifest(m, seed=1)["split"])


def test_leakage_check_fails_when_it_should():
    df = pd.DataFrame({"patient_id": ["P1", "P1"], "split": ["train", "test"]})
    with pytest.raises(AssertionError):
        check_no_leakage(df)


def test_missing_column_raises():
    with pytest.raises(ValueError):
        split_manifest(make_manifest().drop(columns="patient_id"))


def test_writes_yolo_lists(tmp_path):
    df = split_manifest(make_manifest())
    write_outputs(df, tmp_path)
    for name in ("train", "val", "test"):
        lines = (tmp_path / f"{name}.txt").read_text().split()
        assert len(lines) == (df["split"] == name).sum()
    assert (tmp_path / "split_manifest.csv").exists()
