"""Package pre-trained NASA production .joblib models and processed .parquet datasets for GitHub Releases."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import load_config, resolve_path


REQUIRED_PARQUETS = [
    "nasa_battery_audit.parquet",
    "nasa_cycle_summaries.parquet",
    "nasa_discharge_timeseries.parquet",
    "nasa_cycle_features.parquet",
    "nasa_cycle_horizon_dataset.parquet",
    "nasa_rul_dataset.parquet",
    "nasa_ts_forecast_features.parquet",
]

REQUIRED_MODELS = [
    "soh_model.joblib",
    "capacity_model.joblib",
    "rul_model.joblib",
    "voltage_model.joblib",
    "current_model.joblib",
    "power_model.joblib",
    "energy_model.joblib",
    "temperature_model.joblib",
    "anomaly_model.joblib",
]


def build_bundle() -> Path:
    cfg = load_config()
    root = Path(__file__).resolve().parents[1]
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    out_dir = root / "release_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "nasa_release_assets.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fname in REQUIRED_PARQUETS:
            p = proc_dir / fname
            if p.exists():
                zf.write(p, arcname=f"data/processed/{fname}")
        # Include per-battery time-series shards for memory-efficient cloud loading.
        ts_shard_dir = proc_dir / "nasa_ts_by_battery"
        if ts_shard_dir.exists():
            for shard in sorted(ts_shard_dir.glob("*.parquet")):
                zf.write(
                    shard,
                    arcname=f"data/processed/nasa_ts_by_battery/{shard.name}",
                )
        for mname in REQUIRED_MODELS:
            mp = models_dir / mname
            if mp.exists():
                zf.write(mp, arcname=f"artifacts/models/{mname}")

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Release Bundle] Created {zip_path} ({size_mb:.1f} MB)")
    return zip_path


if __name__ == "__main__":
    build_bundle()
