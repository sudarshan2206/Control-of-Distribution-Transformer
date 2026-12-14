"""Dataset summaries and diagnostic plots."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from transformer_monitor.data import TARGET_COLUMN


def analyze_dataset(
    frame: pd.DataFrame,
    output_dir: str | Path,
    target_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Write a compact EDA report and target-distribution plot."""
    if frame.empty:
        raise ValueError("Cannot analyze an empty dataset.")
    if target_column not in frame.columns:
        raise ValueError(f"Dataset does not contain target '{target_column}'.")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    numeric = frame.select_dtypes(include="number")
    report: dict[str, Any] = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "target_column": target_column,
        "target_counts": {
            str(label): int(count)
            for label, count in frame[target_column].value_counts(dropna=False).items()
        },
        "missing_values": {
            str(column): int(count)
            for column, count in frame.isna().sum().items()
            if count
        },
        "numeric_summary": json.loads(
            numeric.describe().transpose().to_json(orient="index")
        ),
    }
    with (destination / "data_summary.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)

    counts = frame[target_column].value_counts(dropna=False).sort_index()
    figure, axis = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", ax=axis, color=["#2a9d8f", "#e76f51"])
    axis.set_title(f"{target_column} class distribution")
    axis.set_xlabel("Label")
    axis.set_ylabel("Samples")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "target_distribution.png", dpi=150)
    plt.close(figure)
    return report

