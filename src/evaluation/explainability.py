"""NASA SHAP Explainability & Evaluation Figure Generation.

Computes global and local SHAP explanations for NASA tree-based pipelines
(`TreeExplainer`), `IsolationForest` anomaly decision scores (`KernelExplainer`),
and the PyTorch `HybridSoHTCN` model (`GradientExplainer`).
Distinguishes learned statistical feature contributions from physical causation.
"""

from __future__ import annotations

import gc
import json
import threading
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.utils.config import load_config, resolve_path


_CACHE_LOCK = threading.RLock()
_KERNEL_SHAP_LOCK = threading.Lock()
_NN_SHAP_LOCK = threading.Lock()
_TREE_EXPLAINER_CACHE: dict[int, shap.TreeExplainer] = {}
_ANOMALY_EXPLAINER_CACHE: dict[int, tuple[shap.KernelExplainer, list[str], Any, Any]] = {}
_HYBRID_NN_CACHE: dict[str, tuple[Any, Any, list[str], int, np.ndarray, np.ndarray, float]] = {}


def _extract_tree_model_and_transformed_X(artifact: dict[str, Any], df: pd.DataFrame) -> tuple[Any, np.ndarray]:
    """Run imputer step from Pipeline and return inner tree estimator + imputed numpy array."""
    pipe = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    imputer = pipe.named_steps["imputer"]
    model = pipe.named_steps["model"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        X_imp = np.asarray(imputer.transform(df[feature_cols]), dtype=float)
    return model, X_imp


def _build_factor_list(
    feature_cols: list[str],
    feature_values: np.ndarray,
    shap_values: np.ndarray,
) -> list[dict[str, Any]]:
    order = np.argsort(np.abs(shap_values))[::-1]
    factors: list[dict[str, Any]] = []
    for idx in order:
        col = feature_cols[int(idx)]
        sv = float(shap_values[int(idx)])
        fv = float(feature_values[int(idx)])
        factors.append({
            "feature": col,
            "feature_value": round(fv, 4),
            "shap_contribution": round(sv, 6),
            "direction": "increases_prediction" if sv >= 0 else "decreases_prediction",
            "attribution_note": "model_contribution_not_proven_causation",
        })
    return factors


def explain_single_prediction(
    artifact: dict[str, Any],
    features: dict[str, Any],
    top_k: int = 6,
    cache_explainer: bool = True,
) -> dict[str, Any]:
    """Compute exact local SHAP contributions for one tree-based prediction instance."""
    feature_cols = artifact["feature_cols"]
    row_vals = [features.get(c, np.nan) for c in feature_cols]
    row_df = pd.DataFrame([row_vals], columns=feature_cols)
    model, X_imp = _extract_tree_model_and_transformed_X(artifact, row_df)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model_pred = float(model.predict(X_imp)[0])

    cache_key = id(model)
    with _CACHE_LOCK:
        explainer = _TREE_EXPLAINER_CACHE.get(cache_key)
        if explainer is None:
            explainer = shap.TreeExplainer(model)
            if cache_explainer:
                _TREE_EXPLAINER_CACHE[cache_key] = explainer

    shap_vals = explainer.shap_values(X_imp)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    vals = np.asarray(shap_vals, dtype=float).ravel()
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    shap_sum = float(np.sum(vals))
    additivity_diff = abs((base_val + shap_sum) - model_pred)

    all_factors = _build_factor_list(feature_cols, X_imp[0], vals)
    top_factors = all_factors[:top_k]

    return {
        "explainer_type": f"TreeExplainer ({artifact.get('model_name', type(model).__name__)})",
        "base_value": round(base_val, 6),
        "prediction_value": round(model_pred, 6),
        "shap_sum": round(shap_sum, 6),
        "additivity_diff": float(f"{additivity_diff:.2e}"),
        "top_factors": top_factors,
        "all_factors": all_factors,
        "main_factor": top_factors[0]["feature"] if top_factors else None,
    }


def predict_interval_with_shap(
    artifact: dict[str, Any],
    features: dict[str, Any],
    top_k: int = 6,
    cache_explainer: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run single-pass prediction + conformal interval + exact TreeExplainer SHAP without duplicate imputation."""
    shap_res = explain_single_prediction(artifact, features, top_k=top_k, cache_explainer=cache_explainer)
    pred = float(shap_res["prediction_value"])
    lo_clip, hi_clip = artifact.get("clip_bounds", (None, None))
    if lo_clip is not None:
        pred = max(pred, float(lo_clip))
    if hi_clip is not None:
        pred = min(pred, float(hi_clip))

    hw = artifact.get("conformal_half_width")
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

    interval_res = {
        "prediction": round(pred, 4),
        "lower_bound": round(lower, 4) if lower is not None else None,
        "upper_bound": round(upper, 4) if upper is not None else None,
        "uncertainty_calibrated": uncertainty_calibrated,
        "conformal_alpha": artifact.get("conformal_alpha"),
        "model_name": artifact.get("model_name"),
        "model_version": artifact.get("model_version"),
    }
    return interval_res, shap_res


def explain_isolation_forest_anomaly(
    artifact: dict[str, Any],
    features: dict[str, Any],
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute local SHAP contributions for IsolationForest.decision_function using KernelExplainer."""
    pipe = artifact["pipeline"]
    feature_cols = list(artifact["feature_cols"])
    row_df = pd.DataFrame([{c: features.get(c, np.nan) for c in feature_cols}], columns=feature_cols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        score_pred = float(pipe.decision_function(row_df)[0])

    cache_key = id(pipe)
    with _CACHE_LOCK:
        cached = _ANOMALY_EXPLAINER_CACHE.get(cache_key)
        if cached is None:
            config = load_config()
            proc_dir = resolve_path(config["paths"]["processed_dir"])
            required_cols = list(dict.fromkeys(
                ["split", "is_clean_cycle", "cycle_idx", *feature_cols]
            ))
            df = pd.read_parquet(
                proc_dir / "nasa_cycle_features.parquet",
                columns=required_cols,
                filters=[
                    ("split", "=", "dev"),
                    ("is_clean_cycle", "=", True),
                    ("cycle_idx", ">=", 2),
                ],
            )
            clean_dev = df[feature_cols]
            if clean_dev.empty:
                raise ValueError("No clean development cycles available for anomaly SHAP.")

            medians = clean_dev.median()
            background_pool = clean_dev.sample(
                n=min(1000, len(clean_dev)),
                random_state=42,
            )
            bg = shap.kmeans(
                background_pool.fillna(medians),
                min(8, len(background_pool)),
            ).data
            del background_pool, clean_dev, df
            scaler = pipe.named_steps.get("scaler")
            iforest = pipe.named_steps.get("iforest") or pipe.named_steps.get("model")

            def _predict_fn(arr: np.ndarray) -> np.ndarray:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    if scaler is not None and iforest is not None:
                        return iforest.decision_function(scaler.transform(arr))
                    df_in = pd.DataFrame(arr, columns=feature_cols)
                    return pipe.decision_function(df_in)

            explainer = shap.KernelExplainer(_predict_fn, bg)
            cached = (explainer, feature_cols, pipe.named_steps.get("imputer"), scaler)
            _ANOMALY_EXPLAINER_CACHE[cache_key] = cached

    explainer, _, imputer, _ = cached

    # Impute missing entries in the input row via the pipeline's fitted imputer before KernelExplainer
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x_row = imputer.transform(row_df) if imputer is not None else row_df.to_numpy(dtype=float)

    with _KERNEL_SHAP_LOCK:
        sv = explainer.shap_values(x_row, nsamples=128, silent=True)
    vals = np.asarray(sv, dtype=float).ravel()
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    shap_sum = float(np.sum(vals))
    additivity_diff = abs((base_val + shap_sum) - score_pred)

    all_factors = _build_factor_list(feature_cols, x_row[0], vals)
    top_factors = all_factors[:top_k]

    return {
        "explainer_type": "KernelExplainer (IsolationForest decision_function)",
        "base_value": round(base_val, 6),
        "prediction_value": round(score_pred, 6),
        "shap_sum": round(shap_sum, 6),
        "additivity_diff": float(f"{additivity_diff:.2e}"),
        "top_factors": top_factors,
        "all_factors": all_factors,
        "main_factor": top_factors[0]["feature"] if top_factors else None,
        "note": "Positive SHAP increases decision_function (more normal); negative SHAP lowers decision_function (toward outlier threshold).",
    }


def explain_hybrid_soh_nn(
    hi_sequence: np.ndarray | pd.DataFrame,
    checkpoint_path: Path | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute local SHAP contributions for PyTorch HybridSoHTCN using GradientExplainer."""
    import torch
    import torch.nn as nn
    from src.models.soh_hybrid_nn import HybridSoHTCN, build_causal_sequences

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cfg = load_config()
    ckpt_path = checkpoint_path or resolve_path(
        cfg.get("paths", {}).get("soh_hybrid_nn_path", "artifacts/models/soh_hybrid_nn.pt")
    )
    cache_key = str(ckpt_path.resolve())
    with _CACHE_LOCK:
        if cache_key not in _HYBRID_NN_CACHE:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            feats = list(ckpt["feature_cols"])
            seq_len = int(ckpt["seq_len"])
            mu = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
            sd = np.asarray(ckpt["scaler_std"], dtype=np.float32)
            model = HybridSoHTCN(n_features=len(feats), hidden_dim=int(ckpt.get("hidden_dim", 32)))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            del ckpt

            class _WrappedHybrid(nn.Module):
                def __init__(self, inner: nn.Module) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.inner(x).unsqueeze(-1)

            wrapped = _WrappedHybrid(model).eval()
            proc_dir = resolve_path(cfg["paths"]["processed_dir"])
            req_cols = list(dict.fromkeys(["battery_id", "cycle_idx", "split", "soh_initial_pct", *feats]))
            df_dev = pd.read_parquet(
                proc_dir / "nasa_hybrid_hi_dataset.parquet",
                columns=req_cols,
                filters=[("split", "=", "dev")],
            )
            X_dev, _, _, _, _ = build_causal_sequences(df_dev, feats, seq_len=seq_len, mean=mu, std=sd)
            step = max(1, len(X_dev) // 64)
            bg = torch.from_numpy(np.ascontiguousarray(X_dev[::step][:64]))
            del df_dev, X_dev
            with torch.no_grad():
                base_val = float(wrapped(bg).mean().item())
            explainer = shap.GradientExplainer(wrapped, bg)
            _HYBRID_NN_CACHE[cache_key] = (wrapped, explainer, feats, seq_len, mu, sd, base_val)
            gc.collect()

    wrapped, explainer, feats, seq_len, mu, sd, base_val = _HYBRID_NN_CACHE[cache_key]
    if isinstance(hi_sequence, pd.DataFrame):
        arr = hi_sequence[feats].to_numpy(dtype=np.float32)
    else:
        arr = np.asarray(hi_sequence, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]

    arr_norm = (arr - mu) / sd
    if len(arr_norm) >= seq_len:
        win = arr_norm[-seq_len:]
    else:
        pad = np.repeat(arr_norm[0:1], seq_len - len(arr_norm), axis=0)
        win = np.vstack([pad, arr_norm])

    x_tensor = torch.from_numpy(win[None, ...])
    with torch.no_grad():
        pred_raw = float(wrapped(x_tensor).item())

    with _NN_SHAP_LOCK:
        sv = np.asarray(explainer.shap_values(x_tensor, nsamples=200), dtype=float)
    # sv shape: (1, seq_len, n_features, 1) or (1, seq_len, n_features)
    sv_2d = sv.reshape(seq_len, len(feats))
    # Sum contributions over the causal sequence window per feature (preserves additivity across window)
    feat_shap = sv_2d.sum(axis=0)
    shap_sum = float(np.sum(feat_shap))
    additivity_diff = abs((base_val + shap_sum) - pred_raw)

    latest_raw_vals = arr[-1]
    all_factors = _build_factor_list(feats, latest_raw_vals, feat_shap)
    top_factors = all_factors[:top_k]

    return {
        "explainer_type": "GradientExplainer (HybridSoHTCN 1D-TCN+MLP)",
        "base_value": round(base_val, 4),
        "prediction_value": round(pred_raw, 4),
        "shap_sum": round(shap_sum, 4),
        "additivity_diff": round(additivity_diff, 4),
        "top_factors": top_factors,
        "all_factors": all_factors,
        "main_factor": top_factors[0]["feature"] if top_factors else None,
        "note": f"Monte-Carlo GradientExplainer aggregated over {seq_len}-cycle causal window (approximate additivity diff={additivity_diff:.3f}% SoH).",
    }


def _get_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compute_global_shap_and_plots(
    artifact_stem: str,
    df_test: pd.DataFrame,
    title_prefix: str,
    unit: str,
    max_samples: int = 500,
) -> list[dict[str, Any]]:
    """Compute global SHAP values on held-out NASA test set and save summary/residual plots."""
    config = load_config()
    models_dir = resolve_path(config["paths"]["models_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(models_dir / f"{artifact_stem}.joblib")
    sample_df = df_test.sample(min(len(df_test), max_samples), random_state=42)
    model, X_imp = _extract_tree_model_and_transformed_X(artifact, sample_df)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_imp)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_arr = np.asarray(shap_vals, dtype=float)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    importance = [
        {"feature": col, "mean_abs_shap": round(float(val), 4)}
        for col, val in sorted(zip(artifact["feature_cols"], mean_abs), key=lambda x: x[1], reverse=True)
    ]

    artifact["global_shap_importance"] = importance[:15]
    joblib.dump(artifact, models_dir / f"{artifact_stem}.joblib")
    (meta_dir / f"{artifact_stem}_shap_global.json").write_text(json.dumps(importance, indent=2), encoding="utf-8")

    # 1. SHAP Beeswarm Summary Plot
    plt = _get_pyplot()
    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_arr, X_imp, max_display=12, show=False)
    plt.title(f"{title_prefix} — Global SHAP Summary ({artifact['model_name']})")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{artifact_stem}_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Top-10 SHAP Bar Plot
    top10 = importance[:10][::-1]
    plt.figure(figsize=(8, 4.5))
    plt.barh([x["feature"] for x in top10], [x["mean_abs_shap"] for x in top10], color="#1f6c9f")
    plt.xlabel(f"Mean |SHAP contribution| ({unit})")
    plt.title(f"{title_prefix} — Top Feature Contributions ({artifact['model_name']})")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{artifact_stem}_feature_importance.png", dpi=150)
    plt.close()

    # 3. Actual vs Predicted & Residuals from saved test predictions
    pred_df = pd.read_parquet(meta_dir / f"{artifact_stem}_test_preds.parquet")
    y_t = pred_df["y_true"].to_numpy()
    y_p = pred_df["y_pred"].to_numpy()
    residuals = y_t - y_p

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_t, y_p, alpha=0.35, s=12, color="#0284c7", edgecolors="none")
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Ideal y = x")
    axes[0].set_xlabel(f"Actual ({unit})")
    axes[0].set_ylabel(f"Predicted ({unit})")
    axes[0].set_title(f"{title_prefix}: Actual vs Predicted (Test)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(residuals, bins=30, color="#6b9b76", edgecolor="white", alpha=0.85)
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.2)
    axes[1].set_xlabel(f"Residual = Actual - Predicted ({unit})")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"{title_prefix}: Test Residual Distribution")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / f"{artifact_stem}_actual_vs_pred_residuals.png", dpi=150)
    plt.close()

    return importance


def generate_nasa_summary_plots() -> None:
    """Generate NASA battery degradation, impedance growth, and operational profile plots."""
    plt = _get_pyplot()
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    cycles = pd.read_parquet(proc_dir / "nasa_cycle_features.parquet")
    test_bats = sorted(cycles[(cycles["split"] == "test") & cycles["is_clean_cycle"]]["battery_id"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for bid in test_bats:
        g = cycles[(cycles["battery_id"] == bid) & cycles["is_clean_cycle"]].sort_values("cycle_idx")
        axes[0].plot(g["cycle_idx"], g["soh_initial_pct"], marker=".", markersize=3, alpha=0.85, label=bid)
        if g["re_growth_pct"].notna().any():
            axes[1].plot(g["cycle_idx"], g["re_growth_pct"], marker=".", markersize=3, alpha=0.85, label=bid)
    axes[0].axhline(80.0, color="red", linestyle="--", lw=1.2, label="80% Initial SoH EoL")
    axes[0].set_xlabel("Cycle Index")
    axes[0].set_ylabel("SoH (% of Initial Capacity)")
    axes[0].set_title("Held-Out NASA Test Cells — SoH Degradation")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Cycle Index")
    axes[1].set_ylabel("Electrolyte Resistance Re Growth (%)")
    axes[1].set_title("Held-Out NASA Test Cells — EIS Re Growth")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "battery_degradation_curves.png", dpi=150)
    plt.close()

    nasa_ts = pd.read_parquet(proc_dir / "nasa_discharge_timeseries.parquet")
    if len(test_bats) > 0:
        b0 = test_bats[0]
        b_df = nasa_ts[nasa_ts["battery_id"] == b0]
        cycs = sorted(b_df["cycle_idx"].unique())
        sample_cycs = [cycs[0], cycs[len(cycs) // 2], cycs[-1]]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for c in sample_cycs:
            sub = b_df[b_df["cycle_idx"] == c].sort_values("Time")
            axes[0].plot(sub["Time"], sub["power_discharge_W"], label=f"Cycle {c} (SoH {sub['cycle_soh_initial_pct'].iloc[0]:.1f}%)")
            axes[1].plot(sub["Time"], sub["cum_energy_Wh"], label=f"Cycle {c}")
        axes[0].set_xlabel("Elapsed Discharge Time (s)")
        axes[0].set_ylabel("Discharge Power (W)")
        axes[0].set_title(f"NASA Test Cell {b0} — Discharge Power Curves")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)

        axes[1].set_xlabel("Elapsed Discharge Time (s)")
        axes[1].set_ylabel("Cumulative Energy Delivered (Wh)")
        axes[1].set_title(f"NASA Test Cell {b0} — Integrated Energy")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(fig_dir / "nasa_power_energy_profiles.png", dpi=150)
        plt.close()
