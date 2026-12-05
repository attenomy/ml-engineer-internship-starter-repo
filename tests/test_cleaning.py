"""Tests for src/cleaning.py."""

import subprocess
import sys

import pandas as pd
import pytest

from src.cleaning import (
    apply_stats,
    clean_rows,
    clean_telemetry_pipeline,
    fit_stats,
)
from src.utils import load_data

RAW_CSV = "data/raw/attenomy_telemetry_raw.csv"
GOOD_CHANNELS = {"web_app", "python_sdk", "rest_api", "cli_tool"}


def make_raw_rows():
    """Three tiny raw rows with typical problems."""
    return pd.DataFrame(
        {
            "transaction_id": ["TRX_000001", "TRX_000002", "TRX_000003"],
            "timestamp": ["2026-09-01T00:00:00Z"] * 3,
            "channel": ["web_app", "WEB_APP", " Python_SDK "],
            "session_duration_sec": [10.0, -3.0, None],
            "error_code": [None, "ERR_TIMEOUT", ""],
            "client_tier": ["Pro", "", None],
            "interaction_type": ["api_query"] * 3,
            "region": ["us-east-1"] * 3,
        }
    )


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """Run the whole pipeline once and return the saved file path."""
    path = str(tmp_path_factory.mktemp("out") / "clean.parquet")
    clean_telemetry_pipeline(RAW_CSV, path)
    return path


# ---- row cleaning on tiny frames ----


def test_bad_and_repeated_ids_are_dropped():
    df = make_raw_rows()
    df["transaction_id"] = ["TRX_000001", "TRX_000001", None]
    assert clean_rows(df)["transaction_id"].tolist() == ["TRX_000001"]


def test_channel_and_missing_text_are_cleaned():
    df = clean_rows(make_raw_rows())
    assert df["channel"].tolist() == ["web_app", "web_app", "python_sdk"]
    assert df["error_code"].tolist() == ["NONE", "ERR_TIMEOUT", "NONE"]
    assert df["client_tier"].tolist() == ["Pro", "UNKNOWN", "UNKNOWN"]


def test_negative_duration_becomes_missing():
    df = clean_rows(make_raw_rows())
    assert df["session_duration_sec"].isna().tolist() == [False, True, True]


# ---- the leakage proof ----


def test_median_comes_from_train_only():
    train_df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    extreme_df = pd.DataFrame({"x": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0]})
    all_df = pd.concat([train_df, extreme_df])

    stats = fit_stats(train_df, ["x"])

    assert stats["x"]["median"] == 3.0
    assert all_df["x"].median() != 3.0  # a median over everything would be different
    assert stats["x"]["high"] < 10  # the extreme rows did not stretch the limit

    capped_df = apply_stats(extreme_df, stats)
    assert capped_df["x"].max() == stats["x"]["high"]


def test_apply_stats_fills_and_caps():
    stats = {"x": {"median": 7.0, "low": 0.0, "high": 100.0}}
    out = apply_stats(pd.DataFrame({"x": [None, 5.0, 500.0]}), stats)
    assert out["x"].tolist() == [7.0, 5.0, 100.0]
    assert out["x_was_capped"].tolist() == [0, 0, 1]


# ---- the saved file ----


def test_saved_file_has_no_nulls_or_negatives(saved):
    df = load_data(saved)
    assert df.isna().sum().sum() == 0
    assert (df["session_duration_sec"] >= 0).all()


def test_saved_channels_are_the_four_good_ones(saved):
    df = load_data(saved)
    assert set(df["channel"].astype(str)) == GOOD_CHANNELS


def test_saved_ids_are_unique_and_timestamp_is_utc(saved):
    df = load_data(saved)
    assert df["transaction_id"].is_unique
    assert str(df["timestamp"].dtype).endswith("UTC]")


def test_saved_split_sizes_and_anomaly_rate(saved):
    df = load_data(saved)
    sizes = df["split"].astype(str).value_counts()
    assert sizes["train"] == 17_500
    assert sizes["val"] == 3_750
    assert sizes["test"] == 3_750
    rates = df.groupby("split", observed=True)["is_anomaly"].mean()
    assert rates.max() - rates.min() < 0.002


def test_script_runs_as_plain_python(tmp_path):
    out_path = tmp_path / "clean.parquet"
    command = [sys.executable, "src/cleaning.py", "--input", RAW_CSV, "--output", str(out_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert out_path.exists()
