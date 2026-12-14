"""Deterministic synthetic sensor records for an offline smoke test/demo only."""

from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_data(rows: int = 600, seed: int = 21) -> pd.DataFrame:
    """Create illustrative binary sensor data; it is not operational telemetry."""
    if rows < 30:
        raise ValueError("Synthetic demo data must contain at least 30 rows.")

    rng = np.random.default_rng(seed)
    fault = rng.binomial(1, 0.22, size=rows)
    ambient = rng.normal(25, 4, size=rows)
    oil_temperature = rng.normal(62, 7, size=rows) + fault * 24
    winding_temperature = oil_temperature + rng.normal(9, 3, size=rows) + fault * 12

    data = {
        "DeviceTimeStamp": pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC"),
        "OTI": oil_temperature,
        "WTI": winding_temperature,
        "ATI": ambient,
        "OLI": rng.normal(72, 5, size=rows) - fault * 30,
        "OTI_A": (oil_temperature > 95).astype(int),
        "OTI_T": (oil_temperature > 108).astype(int),
        "VL1": rng.normal(230, 3, size=rows) - fault * 7,
        "VL2": rng.normal(230, 3, size=rows) - fault * 5,
        "VL3": rng.normal(230, 3, size=rows) - fault * 8,
        "IL1": rng.normal(85, 10, size=rows) + fault * 24,
        "IL2": rng.normal(82, 9, size=rows) + fault * 20,
        "IL3": rng.normal(84, 11, size=rows) + fault * 23,
        "MOG_A": fault,
    }
    return pd.DataFrame(data)


def write_synthetic_data(path: str | Path, rows: int = 600, seed: int = 21) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_data(rows=rows, seed=seed).to_csv(destination, index=False)
    return destination

