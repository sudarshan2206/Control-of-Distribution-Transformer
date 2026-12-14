"""Data loading and validation for the transformer monitoring workflow."""

from pathlib import Path

import numpy as np
import pandas as pd

TIMESTAMP_COLUMN = "DeviceTimeStamp"
TARGET_COLUMN = "MOG_A"


def _validate_timestamped_frame(
    frame: pd.DataFrame, source_name: str, timestamp_column: str
) -> pd.DataFrame:
    if timestamp_column not in frame.columns:
        raise ValueError(
            f"{source_name} must contain a '{timestamp_column}' column."
        )
    frame = frame.copy()
    timestamps = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True)
    invalid_count = int(timestamps.isna().sum())
    if invalid_count:
        raise ValueError(
            f"{source_name} contains {invalid_count} invalid or missing timestamps."
        )
    frame[timestamp_column] = timestamps
    if frame[timestamp_column].duplicated().any():
        raise ValueError(
            f"{source_name} contains duplicate '{timestamp_column}' values; "
            "resolve them before merging."
        )
    return frame


def _read_timestamped_csv(path: str | Path, timestamp_column: str) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    return _validate_timestamped_frame(
        pd.read_csv(source), source.name, timestamp_column
    )


def merge_sensor_frames(
    overview: pd.DataFrame,
    current_voltage: pd.DataFrame,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pd.DataFrame:
    """Validate and merge in-memory overview and electrical sensor records."""
    overview = _validate_timestamped_frame(
        overview, "Overview data", timestamp_column
    )
    current_voltage = _validate_timestamped_frame(
        current_voltage, "CurrentVoltage data", timestamp_column
    )
    merged = overview.merge(
        current_voltage,
        on=timestamp_column,
        how="inner",
        validate="one_to_one",
        suffixes=("", "_current_voltage"),
    )
    if merged.empty:
        raise ValueError(
            "The sensor files have no matching timestamps; no rows can be merged."
        )
    return merged.sort_values(timestamp_column).reset_index(drop=True)


def merge_sensor_files(
    overview_path: str | Path,
    current_voltage_path: str | Path,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pd.DataFrame:
    """Merge the notebook's two sensor CSVs using a validated timestamp join."""
    overview = _read_timestamped_csv(overview_path, timestamp_column)
    current_voltage = _read_timestamped_csv(current_voltage_path, timestamp_column)
    return merge_sensor_frames(overview, current_voltage, timestamp_column)


def make_training_data(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return numeric features and a validated binary MOG_A target."""
    if target_column not in frame.columns:
        raise ValueError(f"Training data must contain target '{target_column}'.")

    target = pd.to_numeric(frame[target_column], errors="coerce")
    valid_target = target.notna()
    if not valid_target.all():
        frame = frame.loc[valid_target].copy()
        target = target.loc[valid_target]
        if frame.empty:
            raise ValueError(f"All rows have a missing or invalid '{target_column}'.")

    labels = set(target.unique().tolist())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(
            f"'{target_column}' must contain both binary labels 0 and 1; "
            f"found {sorted(labels)}."
        )
    counts = target.value_counts()
    if int(counts.min()) < 2:
        raise ValueError(
            f"Each '{target_column}' class needs at least two rows for evaluation."
        )

    excluded = {target_column, timestamp_column}
    feature_columns = [column for column in frame.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("No sensor feature columns remain after excluding target/time.")

    features = frame.loc[:, feature_columns].copy()
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)

    all_missing = features.columns[features.isna().all()].tolist()
    if all_missing:
        raise ValueError(
            "These sensor feature columns contain no usable numeric values: "
            + ", ".join(all_missing)
        )

    return features, target.astype("int64").rename(target_column)

