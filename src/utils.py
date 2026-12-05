"""Core data utilities: load files safely, check data health, find outliers, split data."""

import os

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path: str, required_columns: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV, JSON or Parquet file and tidy the basics.

    Strips spaces from column names and text values, and turns text columns that
    contain only numbers into number columns. No rows are dropped.

    Args:
        path: Path to a .csv, .json or .parquet file.
        required_columns: Column names that must exist in the file.

    Returns:
        The loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty, has an unsupported type, cannot be read,
            has no rows, or is missing a required column.

    Examples:
        >>> import tempfile
        >>> path = tempfile.mkdtemp() + "/demo.csv"
        >>> pd.DataFrame({" a ": [1, 2]}).to_csv(path, index=False)
        >>> load_data(path)["a"].tolist()
        [1, 2]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset path not found: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError(f"Dataset file is empty (0 bytes): {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext not in (".csv", ".json", ".parquet"):
        raise ValueError(f"Unsupported file type '{ext}'. Use .csv, .json or .parquet")

    try:
        if ext == ".csv":
            df = pd.read_csv(path)
        elif ext == ".json":
            df = pd.read_json(path)
        else:
            df = pd.read_parquet(path)
    except Exception as error:  # the readers raise many error types, so give one clear message
        raise ValueError(f"Could not read {path}: {error}") from error

    if df.empty:
        raise ValueError(f"Dataset in {path} contains no rows.")

    df.columns = [str(name).strip() for name in df.columns]
    for name in required_columns or []:
        if name not in df.columns:
            raise ValueError(f"Missing required column '{name}' in {path}")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        text = df[col].str.strip()
        numbers = pd.to_numeric(text, errors="coerce")
        # Only convert when every non-empty value is a number, so no value is lost.
        if numbers.notna().sum() == text.notna().sum():
            df[col] = numbers
        else:
            df[col] = text
    return df


def summarize_dataframe_health(df: pd.DataFrame) -> dict:
    """Return the shape, dtypes, null percent per column, duplicates and memory of a DataFrame.

    Args:
        df: The DataFrame to check.

    Returns:
        A dict with the keys shape, dtypes, null_percent, duplicate_rows, memory_mb.

    Examples:
        >>> df = pd.DataFrame({"a": [1, 1, None], "b": ["x", "x", "y"]})
        >>> health = summarize_dataframe_health(df)
        >>> health["shape"], health["duplicate_rows"], health["null_percent"]["a"]
        ((3, 2), 1, 33.33)
    """
    null_percent = df.isnull().mean() * 100
    memory_bytes = df.memory_usage(deep=True).sum()
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_percent": null_percent.round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(float(memory_bytes) / (1024 * 1024), 4),
    }


def detect_outliers_iqr(df: pd.DataFrame, column: str, multiplier: float = 1.5) -> pd.Series:
    """Mark values far outside the middle 50% of a column as outliers.

    A value is an outlier if it is below Q1 - multiplier * IQR or above
    Q3 + multiplier * IQR. Missing values are never marked.

    Args:
        df: The DataFrame.
        column: Name of a numeric column.
        multiplier: How many IQRs away counts as an outlier (1.5 is the usual rule).

    Returns:
        A True/False Series, True where the row is an outlier.

    Examples:
        >>> df = pd.DataFrame({"x": [1, 2, 3, 4, 100]})
        >>> detect_outliers_iqr(df, "x").tolist()
        [False, False, False, False, True]
    """
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    low = q1 - multiplier * iqr
    high = q3 + multiplier * iqr
    return (df[column] < low) | (df[column] > high)


def train_val_test_split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    stratify_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train, validation and test parts that never overlap.

    Do the split first, and fit imputers, scalers and encoders on train_df only.
    Rows keep their original index.

    Args:
        df: The DataFrame to split.
        ratios: Shares for (train, val, test). They must be positive and add up to 1.
        seed: Random seed. The same seed always gives the same split.
        stratify_col: If given, each part keeps the same share of each value of this column.

    Returns:
        The three DataFrames (train_df, val_df, test_df).

    Raises:
        ValueError: If the ratios are not three positive numbers adding up to 1.

    Examples:
        >>> df = pd.DataFrame({"x": range(100), "y": [0, 1] * 50})
        >>> train_df, val_df, test_df = train_val_test_split(df, stratify_col="y")
        >>> len(train_df), len(val_df), len(test_df)
        (70, 15, 15)
    """
    if len(ratios) != 3 or min(ratios) <= 0 or abs(sum(ratios) - 1) > 0.001:
        raise ValueError(f"ratios must be three positive numbers adding up to 1, got {ratios}")
    train_ratio, val_ratio, test_ratio = ratios

    labels = None
    if stratify_col is not None:
        labels = df[stratify_col]
    train_df, rest_df = train_test_split(
        df, train_size=train_ratio, random_state=seed, stratify=labels
    )

    # val_ratio is a share of the whole data, so rescale it to a share of what is left.
    val_share = val_ratio / (val_ratio + test_ratio)
    rest_labels = None
    if stratify_col is not None:
        rest_labels = rest_df[stratify_col]
    val_df, test_df = train_test_split(
        rest_df, train_size=val_share, random_state=seed, stratify=rest_labels
    )
    return train_df, val_df, test_df
