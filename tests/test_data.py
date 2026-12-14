import pandas as pd
import pytest

from transformer_monitor.data import (
    make_training_data,
    merge_sensor_files,
    merge_sensor_frames,
)


def test_merge_sensor_files_joins_by_timestamp_and_sorts(tmp_path):
    overview = pd.DataFrame(
        {
            "DeviceTimeStamp": ["2024-01-02T00:00:00Z", "2024-01-01T00:00:00Z"],
            "MOG_A": [1, 0],
        }
    )
    current_voltage = pd.DataFrame(
        {
            "DeviceTimeStamp": ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"],
            "VL1": [220, 230],
        }
    )
    overview_path = tmp_path / "Overview.csv"
    current_path = tmp_path / "CurrentVoltage.csv"
    overview.to_csv(overview_path, index=False)
    current_voltage.to_csv(current_path, index=False)

    merged = merge_sensor_files(overview_path, current_path)

    assert merged["MOG_A"].tolist() == [0, 1]
    assert merged["VL1"].tolist() == [220, 230]


def test_merge_rejects_duplicate_timestamps(tmp_path):
    repeated = pd.DataFrame(
        {
            "DeviceTimeStamp": ["2024-01-01", "2024-01-01"],
            "sensor": [1, 2],
        }
    )
    valid = pd.DataFrame(
        {"DeviceTimeStamp": ["2024-01-01"], "voltage": [230]}
    )
    repeated_path = tmp_path / "repeated.csv"
    valid_path = tmp_path / "valid.csv"
    repeated.to_csv(repeated_path, index=False)
    valid.to_csv(valid_path, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        merge_sensor_files(repeated_path, valid_path)


def test_merge_sensor_frames_supports_uploaded_dataframes():
    overview = pd.DataFrame(
        {
            "DeviceTimeStamp": ["2024-01-02", "2024-01-01"],
            "MOG_A": [1, 0],
        }
    )
    current_voltage = pd.DataFrame(
        {
            "DeviceTimeStamp": ["2024-01-01", "2024-01-02"],
            "VL1": [220, 230],
        }
    )

    merged = merge_sensor_frames(overview, current_voltage)

    assert merged["MOG_A"].tolist() == [0, 1]
    assert merged["VL1"].tolist() == [220, 230]


def test_training_data_checks_binary_target_and_coerces_sensor_values():
    frame = pd.DataFrame(
        {
            "DeviceTimeStamp": pd.date_range("2024-01-01", periods=4),
            "sensor": ["1.0", "bad", "3.0", "4.0"],
            "MOG_A": [0, 0, 1, 1],
        }
    )

    features, target = make_training_data(frame)

    assert list(features.columns) == ["sensor"]
    assert pd.isna(features.loc[1, "sensor"])
    assert target.tolist() == [0, 0, 1, 1]

    frame["MOG_A"] = [0, 0, 0, 0]
    with pytest.raises(ValueError, match="both binary labels"):
        make_training_data(frame)

