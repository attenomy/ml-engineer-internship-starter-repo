"""Tests for src/utils.py."""

import pandas as pd
import pytest

from src.utils import (
    detect_outliers_iqr,
    load_data,
    summarize_dataframe_health,
    train_val_test_split,
)

RAW_CSV = "data/raw/attenomy_telemetry_raw.csv"


@pytest.fixture
def small_df():
    return pd.DataFrame(
        {
            "id": range(100),
            "value": [i % 10 for i in range(100)],
            "label": [0] * 80 + [1] * 20,
        }
    )


@pytest.fixture(scope="module")
def raw_df():
    return load_data(RAW_CSV)


# ---- load_data ----


def test_load_csv_json_and_parquet(tmp_path, small_df):
    small_df.to_csv(tmp_path / "d.csv", index=False)
    small_df.to_json(tmp_path / "d.json", orient="records")
    small_df.to_parquet(tmp_path / "d.parquet")
    for name in ["d.csv", "d.json", "d.parquet"]:
        assert len(load_data(str(tmp_path / name))) == 100


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_data("no_such_file.csv")


def test_empty_file_raises(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_data(str(empty_file))


def test_unsupported_extension_raises(tmp_path):
    bad_file = tmp_path / "data.xlsx"
    bad_file.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Unsupported"):
        load_data(str(bad_file))


def test_missing_required_column_raises(tmp_path, small_df):
    small_df.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="nope"):
        load_data(str(tmp_path / "d.csv"), required_columns=["id", "nope"])


def test_load_strips_spaces_and_keeps_all_rows(tmp_path):
    messy_file = tmp_path / "messy.csv"
    messy_file.write_text(" a ,b\n 1 ,x\n2, y \n,z\n")
    df = load_data(str(messy_file))
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 3
    assert df["b"].tolist() == ["x", "y", "z"]


def test_real_dataset_shape(raw_df):
    assert raw_df.shape == (25_000, 13)


# ---- summarize_dataframe_health ----


def test_health_has_expected_keys(small_df):
    health = summarize_dataframe_health(small_df)
    assert health["shape"] == (100, 3)
    assert set(health["dtypes"]) == set(small_df.columns)
    assert set(health["null_percent"]) == set(small_df.columns)
    assert health["duplicate_rows"] == 0
    assert health["memory_mb"] > 0


def test_health_counts_nulls_and_duplicates():
    df = pd.DataFrame({"a": [1, 1, None, None], "b": ["x", "x", "y", "y"]})
    health = summarize_dataframe_health(df)
    assert health["null_percent"] == {"a": 50.0, "b": 0.0}
    assert health["duplicate_rows"] == 2


# ---- detect_outliers_iqr ----


def test_outlier_is_detected():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 1000]})
    assert detect_outliers_iqr(df, "x").tolist() == [False] * 5 + [True]


# ---- train_val_test_split ----


def test_split_sizes_match_ratios(raw_df):
    train_df, val_df, test_df = train_val_test_split(raw_df)
    assert len(train_df) == 17_500
    assert len(val_df) == 3_750
    assert len(test_df) == 3_750


def test_split_parts_do_not_overlap(raw_df):
    train_df, val_df, test_df = train_val_test_split(raw_df)
    train_ids = set(train_df.index)
    val_ids = set(val_df.index)
    test_ids = set(test_df.index)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids | val_ids | test_ids) == len(raw_df)


def test_split_keeps_anomaly_rate(raw_df):
    overall_rate = raw_df["is_anomaly"].mean()
    assert overall_rate == pytest.approx(0.0392, abs=0.0001)
    parts = train_val_test_split(raw_df, stratify_col="is_anomaly")
    for part_df in parts:
        assert part_df["is_anomaly"].mean() == pytest.approx(overall_rate, abs=0.002)


def test_split_same_seed_gives_same_rows(raw_df):
    first = train_val_test_split(raw_df, seed=7, stratify_col="is_anomaly")
    second = train_val_test_split(raw_df, seed=7, stratify_col="is_anomaly")
    other = train_val_test_split(raw_df, seed=8, stratify_col="is_anomaly")
    assert first[0].index.equals(second[0].index)
    assert not first[0].index.equals(other[0].index)


def test_split_bad_ratios_raise(small_df):
    with pytest.raises(ValueError, match="ratios"):
        train_val_test_split(small_df, ratios=(0.5, 0.1, 0.1))
