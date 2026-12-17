"""NASA-Only Model Registry: loads validated NASA ML artifacts and computes conformal intervals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path


MODEL_FILES = {
    "soh": "soh_model.joblib",
    "capacity": "capacity_model.joblib",
    "rul": "rul_model.joblib",
    "voltage": "voltage_model.joblib",
    "current": "current_model.joblib",
    "power": "power_model.joblib",
    "energy": "energy_model.joblib",
    "temperature": "temperature_model.joblib",
    "anomaly": "anomaly_model.joblib",
}


def _force_single_thread_inference(obj: Any) -> None:
    """Force n_jobs=1 on loaded scikit-learn ensembles to avoid worker-pool overhead on real-time single-row calls."""
    if hasattr(obj, "n_jobs"):
        try:
            obj.set_params(n_jobs=1)
        except Exception:
            pass
    if hasattr(obj, "named_steps"):
        for step in obj.named_steps.values():
            _force_single_thread_inference(step)


class ModelRegistry:
    """Thread-safe NASA artifact loader & predictor."""

    def __init__(self, models_dir: Path | None = None) -> None:
        config = load_config()
        self.models_dir = models_dir or resolve_path(config["paths"]["models_dir"])
        self._cache: dict[str, dict[str, Any]] = {}
        self._status_cache: dict[str, Any] | None = None

    def is_available(self, key: str) -> bool:
        fname = MODEL_FILES.get(key)
        return bool(fname and (self.models_dir / fname).exists())

    def load(self, key: str) -> dict[str, Any]:
        if key in self._cache:
            return self._cache[key]
        fname = MODEL_FILES.get(key)
        if not fname:
            raise KeyError(f"Unknown model key '{key}'")
        path = self.models_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Trained NASA model artifact for '{key}' not found at {path}")
        art = joblib.load(path)
        if isinstance(art, dict) and "pipeline" in art:
            _force_single_thread_inference(art["pipeline"])
        self._cache[key] = art
        return art

    def status_summary(self) -> dict[str, Any]:
        if self._status_cache is not None:
            return self._status_cache
        out: dict[str, Any] = {}
        for key, fname in MODEL_FILES.items():
            path = self.models_dir / fname
            if path.exists():
                art = self.load(key)
                out[key] = {
                    "available": True,
                    "dataset_source": art.get("dataset_source", "nasa_pcoe"),
                    "task_name": art.get("task_name"),
                    "model_name": art.get("model_name"),
                    "model_version": art.get("model_version"),
                    "trained_at": art.get("trained_at"),
                    "metrics": art.get("metrics", {}),
                    "conformal_alpha": art.get("conformal_alpha"),
                    "conformal_half_width": art.get("conformal_half_width"),
                    "train_groups": art.get("train_groups"),
                    "test_groups": art.get("test_groups"),
                    "test_battery_ids": art.get("test_battery_ids", []),
                    "censoring_evaluation": art.get("censoring_evaluation"),
                    "chronological_metrics": art.get("chronological_metrics"),
                    "global_shap_importance": art.get("global_shap_importance", []),
                }
            else:
                out[key] = {"available": False, "reason": f"Missing NASA artifact {fname}"}
        self._status_cache = out
        return out

    def predict_with_interval(self, key: str, features: dict[str, Any]) -> dict[str, Any]:
        """Run single-instance inference and return point prediction + split conformal interval."""
        art = self.load(key)
        feature_cols = art["feature_cols"]
        row = {col: features.get(col, np.nan) for col in feature_cols}
        X = pd.DataFrame([row], columns=feature_cols)

        pred = float(art["pipeline"].predict(X)[0])
        lo_clip, hi_clip = art.get("clip_bounds", (None, None))
        if lo_clip is not None:
            pred = max(pred, float(lo_clip))
        if hi_clip is not None:
            pred = min(pred, float(hi_clip))

        hw = art.get("conformal_half_width")
        if hw is not None and not pd.isna(hw):
            lower = pred - float(hw)
            upper = pred + float(hw)
            if lo_clip is not None:
                lower = max(lower, float(lo_clip))
            if hi_clip is not None:
                upper = min(upper, float(hi_clip))
            uncertainty_calibrated = True
        else:
            lower, upper, uncertainty_calibrated = None, None, False

        return {
            "prediction": round(pred, 4),
            "lower_bound": round(lower, 4) if lower is not None else None,
            "upper_bound": round(upper, 4) if upper is not None else None,
            "uncertainty_calibrated": uncertainty_calibrated,
            "conformal_alpha": art.get("conformal_alpha"),
            "model_name": art.get("model_name"),
            "model_version": art.get("model_version"),
            "feature_values_used": row,
        }
