"""Hybrid Physics-Informed SoH Neural Network (1D-TCN + MLP) with Leave-One-Cell-Out CV.

Extracts cycle-level physical health indicators from NASA PCoE (and optional Oxford) aging data:
  1. Derived Rdc = dV / dI from load-step transitions
  2. Constant-current (CC) charge duration & CV taper duration from preceding charge cycle
  3. Voltage drop slope (dV/dt) across active discharge
  4. Temperature rise (degC) and operating context (ambient temp, discharge current, duration)

Trains a lightweight PyTorch 1D-TCN + MLP hybrid network with Leave-One-Cell-Out (LOCO)
cross-validation across development cells and evaluates on untouched held-out test cells.
Exports weights, normalization stats, and validation metrics to artifacts/models/soh_hybrid_nn.pt.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.loader import load_nasa_cycle_timeseries, load_nasa_metadata
from src.utils.config import load_config, resolve_path


HYBRID_HI_FEATURES = [
    "rdc_ohm",
    "cc_charge_duration_s",
    "cv_charge_duration_s",
    "voltage_drop_slope_V_per_s",
    "temp_rise_degC",
    "discharge_duration_s",
    "mean_discharge_current_A",
    "ambient_temperature",
    "start_voltage_V",
    "end_voltage_V",
    "mean_temp_degC",
    "total_energy_Wh",
]


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (output at t depends only on <= t)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=self.pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out[:, :, : -self.pad] if self.pad > 0 else out


class HybridSoHTCN(nn.Module):
    """Lightweight Hybrid 1D-TCN + Physics-HI MLP for cycle-level SoH (%) estimation."""

    def __init__(self, n_features: int, hidden_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.tcn1 = CausalConv1d(n_features, hidden_dim, kernel_size=3, dilation=1)
        self.tcn2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.tcn_norm = nn.LayerNorm(hidden_dim)
        self.mlp_branch = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (batch, seq_len, n_features)
        xt = x_seq.transpose(1, 2)  # (batch, n_features, seq_len)
        h = self.drop(self.act(self.tcn1(xt)))
        h = self.tcn2(h)
        h_last = self.tcn_norm(h[:, :, -1])

        x_curr = x_seq[:, -1, :]
        h_mlp = self.mlp_branch(x_curr)
        out = self.head(torch.cat([h_last, h_mlp], dim=-1))
        return out.squeeze(-1)


def _compute_rdc_and_slope(df_dis: pd.DataFrame) -> tuple[float, float]:
    """Extract derived Rdc = dV/dI (Ohm) and active discharge voltage drop slope (V/s)."""
    t = df_dis["Time"].to_numpy(dtype=float)
    v = df_dis["Voltage_measured"].to_numpy(dtype=float)
    i_raw = df_dis["Current_measured"].to_numpy(dtype=float)

    # 1. Derived Rdc from current step edges |dI| >= 0.5 A
    di = np.diff(i_raw)
    dv = np.diff(v)
    step_mask = np.abs(di) >= 0.5
    if np.any(step_mask):
        rdc_vals = np.abs(dv[step_mask]) / np.abs(di[step_mask])
        rdc_vals = rdc_vals[(rdc_vals > 0.005) & (rdc_vals < 1.0)]
        rdc_ohm = float(np.median(rdc_vals)) if len(rdc_vals) > 0 else np.nan
    else:
        rdc_ohm = np.nan

    if np.isnan(rdc_ohm):
        active = np.abs(i_raw) >= 0.2
        if np.any(active):
            idx0 = int(np.argmax(active))
            dv0 = abs(float(v[0] - v[idx0]))
            di0 = abs(float(i_raw[idx0] - i_raw[0]))
            rdc_ohm = float(np.clip(dv0 / max(di0, 0.2), 0.01, 0.8))
        else:
            rdc_ohm = 0.08

    # 2. Voltage drop slope (V/s) across active discharge (magnitude positive = faster drop)
    active_idx = np.where(i_raw < -0.2)[0]
    if len(active_idx) >= 5:
        ta = t[active_idx]
        va = v[active_idx]
        dt_span = max(float(ta[-1] - ta[0]), 1.0)
        slope = float((va[0] - va[-1]) / dt_span)
    else:
        dt_span = max(float(t[-1] - t[0]), 1.0)
        slope = float((v[0] - v[-1]) / dt_span)

    return float(np.clip(rdc_ohm, 0.005, 0.8)), float(np.clip(slope, 0.0, 0.05))


def _extract_charge_hi(df_chg: pd.DataFrame) -> tuple[float, float]:
    """Extract constant-current (CC) charge duration and CV taper duration (s)."""
    t = df_chg["Time"].to_numpy(dtype=float)
    i = df_chg["Current_measured"].to_numpy(dtype=float)
    v = df_chg["Voltage_measured"].to_numpy(dtype=float)
    if len(t) < 4:
        return 0.0, 0.0

    pos_i = i[i > 0.2]
    i_cc_ref = float(np.percentile(pos_i, 90)) if len(pos_i) > 0 else 1.5
    cc_mask = (i >= 0.80 * i_cc_ref) & (v < 4.195)
    cv_mask = (i > 0.02) & (~cc_mask) & (v >= 4.15)

    dt = np.diff(t, prepend=t[0])
    dt[0] = 0.0
    cc_dur = float(np.sum(dt[cc_mask]))
    cv_dur = float(np.sum(dt[cv_mask]))
    if cc_dur <= 1.0 and len(pos_i) >= 3:
        cc_dur = float(np.sum(dt[i >= 0.75 * i_cc_ref]))
    return max(0.0, cc_dur), max(0.0, cv_dur)


def _load_optional_oxford_hi(oxford_dir: Path) -> pd.DataFrame:
    """Optionally ingest Oxford Battery Degradation CSVs if present in data/external/oxford/."""
    if not oxford_dir.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for p in sorted(oxford_dir.glob("*.csv")):
        try:
            df = pd.read_csv(p)
            req = {"battery_id", "cycle_idx", "soh_initial_pct", "rdc_ohm", "cc_charge_duration_s"}
            if req.issubset(df.columns):
                df = df.copy()
                df["dataset_source"] = "oxford"
                df["split"] = "dev"
                rows.append(df)
        except Exception:
            continue
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_hybrid_hi_dataset(force_rebuild: bool = False) -> pd.DataFrame:
    """Extract & cache cycle-level physics health indicators across clean NASA (and optional Oxford) cells."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    cache_path = proc_dir / "nasa_hybrid_hi_dataset.parquet"
    if cache_path.exists() and not force_rebuild:
        return pd.read_parquet(cache_path)

    print("[Hybrid SoH NN] Extracting Rdc, CC/CV charge durations, voltage slope & thermal rise...")
    cycles = pd.read_parquet(proc_dir / "nasa_cycle_features.parquet")
    meta = load_nasa_metadata()

    # Build lookup of immediately preceding charge filename per (battery_id, discharge uid)
    prev_chg_map: dict[tuple[str, int], str] = {}
    for bid, grp in meta.groupby("battery_id", sort=False):
        grp = grp.sort_values("uid", kind="stable")
        last_chg_file: str | None = None
        for r in grp.itertuples(index=False):
            if r.type == "charge":
                last_chg_file = str(r.filename)
            elif r.type == "discharge" and last_chg_file is not None:
                prev_chg_map[(str(bid), int(r.uid))] = last_chg_file

    clean = cycles[cycles["is_clean_cycle"]].sort_values(["battery_id", "cycle_idx"]).copy()
    chg_feature_cache: dict[str, tuple[float, float]] = {}

    hi_rows: list[dict[str, Any]] = []
    for r in clean.itertuples(index=False):
        df_dis = load_nasa_cycle_timeseries(str(r.filename)).dropna(
            subset=["Time", "Voltage_measured", "Current_measured", "Temperature_measured"]
        )
        df_dis = df_dis.drop_duplicates(subset=["Time"]).sort_values("Time").reset_index(drop=True)
        if len(df_dis) < 5:
            continue
        rdc_ohm, v_slope = _compute_rdc_and_slope(df_dis)

        chg_file = prev_chg_map.get((str(r.battery_id), int(r.uid)))
        if chg_file is not None:
            if chg_file not in chg_feature_cache:
                df_chg = load_nasa_cycle_timeseries(chg_file).dropna(
                    subset=["Time", "Voltage_measured", "Current_measured"]
                )
                df_chg = df_chg.drop_duplicates(subset=["Time"]).sort_values("Time").reset_index(drop=True)
                chg_feature_cache[chg_file] = _extract_charge_hi(df_chg)
            cc_dur, cv_dur = chg_feature_cache[chg_file]
        else:
            cc_dur, cv_dur = np.nan, np.nan

        hi_rows.append({
            "dataset_source": "nasa_pcoe",
            "battery_id": str(r.battery_id),
            "cycle_idx": int(r.cycle_idx),
            "split": str(r.split),
            "soh_initial_pct": float(r.soh_initial_pct),
            "soh_nominal_pct": float(r.soh_nominal_pct),
            "capacity_Ah": float(r.capacity_Ah),
            "rdc_ohm": rdc_ohm,
            "cc_charge_duration_s": cc_dur,
            "cv_charge_duration_s": cv_dur,
            "voltage_drop_slope_V_per_s": v_slope,
            "temp_rise_degC": float(r.temp_rise_degC),
            "discharge_duration_s": float(r.duration_s),
            "mean_discharge_current_A": float(r.mean_discharge_current_A),
            "ambient_temperature": float(r.ambient_temperature),
            "start_voltage_V": float(r.start_voltage_V),
            "end_voltage_V": float(r.end_voltage_V),
            "mean_temp_degC": float(r.mean_temp_degC),
            "total_energy_Wh": float(r.total_energy_Wh),
        })

    hi_df = pd.DataFrame(hi_rows)
    # Fill any missing initial-cycle charge duration causally per battery (median of dev or battery first valid)
    for col in ("cc_charge_duration_s", "cv_charge_duration_s"):
        hi_df[col] = hi_df.groupby("battery_id")[col].bfill().ffill()
    dev_medians = hi_df[hi_df["split"] == "dev"][HYBRID_HI_FEATURES].median()
    hi_df[HYBRID_HI_FEATURES] = hi_df[HYBRID_HI_FEATURES].fillna(dev_medians)

    oxford_df = _load_optional_oxford_hi(resolve_path("data/external/oxford"))
    if not oxford_df.empty:
        hi_df = pd.concat([hi_df, oxford_df], ignore_index=True)

    hi_df.to_parquet(cache_path, index=False)
    print(f"[Hybrid SoH NN] Extracted {len(hi_df)} clean cycle HI rows across {hi_df['battery_id'].nunique()} cells.")
    return hi_df


def build_causal_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int = 5,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Construct causal sliding cycle windows (B, seq_len, F) per battery without future leakage."""
    if mean is None or std is None:
        raw_x = df[feature_cols].to_numpy(dtype=np.float32)
        mean = np.nanmean(raw_x, axis=0)
        std = np.nanstd(raw_x, axis=0)
        std = np.where(std < 1e-6, 1.0, std)

    seqs: list[np.ndarray] = []
    targets: list[float] = []
    bats: list[str] = []

    for bid, grp in df.sort_values(["battery_id", "cycle_idx"]).groupby("battery_id", sort=False):
        x_mat = (grp[feature_cols].to_numpy(dtype=np.float32) - mean) / std
        y_vec = grp["soh_initial_pct"].to_numpy(dtype=np.float32)
        for i in range(len(grp)):
            start = i - seq_len + 1
            if start >= 0:
                win = x_mat[start : i + 1]
            else:
                pad_n = -start
                pad = np.repeat(x_mat[0:1], pad_n, axis=0)
                win = np.vstack([pad, x_mat[0 : i + 1]])
            seqs.append(win)
            targets.append(float(y_vec[i]))
            bats.append(str(bid))

    return np.asarray(seqs, dtype=np.float32), np.asarray(targets, dtype=np.float32), bats, mean, std


def _train_single_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 35,
    lr: float = 2e-3,
    batch_size: int = 64,
    seed: int = 42,
) -> HybridSoHTCN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HybridSoHTCN(n_features=X_train.shape[-1], hidden_dim=32, dropout=0.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=2.0)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=min(batch_size, max(8, len(ds))), shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def train_hybrid_soh_nn(
    seq_len: int = 5,
    epochs: int = 45,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run Leave-One-Cell-Out CV on dev cells, train final PyTorch model, evaluate on test cells, export .pt."""
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    out_path = output_path or resolve_path(cfg.get("paths", {}).get("soh_hybrid_nn_path", "artifacts/models/soh_hybrid_nn.pt"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hi_df = build_hybrid_hi_dataset(force_rebuild=False)
    df_dev = hi_df[hi_df["split"] == "dev"].copy()
    df_test = hi_df[hi_df["split"] == "test"].copy()

    # 1. Leave-One-Cell-Out Cross-Validation strictly inside dev cells
    dev_batteries = sorted(df_dev["battery_id"].unique().tolist())
    loco_records: list[dict[str, Any]] = []
    oof_true: list[float] = []
    oof_pred: list[float] = []

    for held_bid in dev_batteries:
        tr_df = df_dev[df_dev["battery_id"] != held_bid]
        va_df = df_dev[df_dev["battery_id"] == held_bid]
        if len(va_df) < 3:
            continue

        X_tr, y_tr, _, mu, sd = build_causal_sequences(tr_df, HYBRID_HI_FEATURES, seq_len=seq_len)
        X_va, y_va, _, _, _ = build_causal_sequences(va_df, HYBRID_HI_FEATURES, seq_len=seq_len, mean=mu, std=sd)

        fold_model = _train_single_model(X_tr, y_tr, epochs=30, lr=2.5e-3, seed=seed)
        with torch.no_grad():
            preds = np.clip(fold_model(torch.from_numpy(X_va)).numpy(), 35.0, 105.0)

        mae = float(mean_absolute_error(y_va, preds))
        rmse = float(np.sqrt(mean_squared_error(y_va, preds)))
        loco_records.append({
            "battery_id": held_bid,
            "n_cycles": int(len(y_va)),
            "mae_pct": round(mae, 3),
            "rmse_pct": round(rmse, 3),
        })
        oof_true.extend(y_va.tolist())
        oof_pred.extend(preds.tolist())

    loco_mae = float(mean_absolute_error(oof_true, oof_pred))
    loco_rmse = float(np.sqrt(mean_squared_error(oof_true, oof_pred)))
    loco_r2 = float(r2_score(oof_true, oof_pred))

    # 2. Train final production HybridSoHTCN on all dev cells
    X_dev, y_dev, _, mu_full, sd_full = build_causal_sequences(df_dev, HYBRID_HI_FEATURES, seq_len=seq_len)
    X_test, y_test, _, _, _ = build_causal_sequences(df_test, HYBRID_HI_FEATURES, seq_len=seq_len, mean=mu_full, std=sd_full)

    final_model = _train_single_model(X_dev, y_dev, epochs=epochs, lr=2.5e-3, seed=seed)
    with torch.no_grad():
        test_preds = np.clip(final_model(torch.from_numpy(X_test)).numpy(), 35.0, 105.0)

    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
    test_r2 = float(r2_score(y_test, test_preds))

    checkpoint = {
        "model_class": "HybridSoHTCN",
        "dataset_source": "nasa_pcoe",
        "feature_cols": HYBRID_HI_FEATURES,
        "seq_len": int(seq_len),
        "hidden_dim": 32,
        "scaler_mean": mu_full.tolist(),
        "scaler_std": sd_full.tolist(),
        "state_dict": final_model.state_dict(),
        "loco_cv_metrics": {
            "n_dev_cells": len(loco_records),
            "oof_mae_pct": round(loco_mae, 4),
            "oof_rmse_pct": round(loco_rmse, 4),
            "oof_r2": round(loco_r2, 4),
            "per_cell": loco_records,
        },
        "held_out_test_metrics": {
            "test_cells": sorted(df_test["battery_id"].unique().tolist()),
            "n_cycles": int(len(y_test)),
            "test_mae_pct": round(test_mae, 4),
            "test_rmse_pct": round(test_rmse, 4),
            "test_r2": round(test_r2, 4),
        },
    }
    torch.save(checkpoint, out_path)
    print(
        f"[Hybrid SoH NN] Saved {out_path.name} | LOCO-CV ({len(loco_records)} cells) MAE={loco_mae:.2f}%, RMSE={loco_rmse:.2f}%, R2={loco_r2:.3f} | "
        f"Held-out Test MAE={test_mae:.2f}%, RMSE={test_rmse:.2f}%, R2={test_r2:.3f}"
    )
    return checkpoint


_MODEL_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: dict[str, tuple[HybridSoHTCN, list[str], int, np.ndarray, np.ndarray]] = {}


def load_hybrid_soh_model(
    checkpoint_path: Path | None = None,
) -> tuple[HybridSoHTCN, list[str], int, np.ndarray, np.ndarray]:
    """Load and cache the exported HybridSoHTCN checkpoint safely in memory."""
    torch.set_num_threads(1)
    cfg = load_config()
    p = checkpoint_path or resolve_path(cfg.get("paths", {}).get("soh_hybrid_nn_path", "artifacts/models/soh_hybrid_nn.pt"))
    key = str(p.resolve())
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        feats = list(ckpt["feature_cols"])
        seq_len = int(ckpt["seq_len"])
        mu = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        sd = np.asarray(ckpt["scaler_std"], dtype=np.float32)
        model = HybridSoHTCN(n_features=len(feats), hidden_dim=int(ckpt.get("hidden_dim", 32)))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        bundle = (model, feats, seq_len, mu, sd)
        _MODEL_CACHE[key] = bundle
        return bundle


def predict_hybrid_soh_sequence(
    hi_sequence: np.ndarray | pd.DataFrame,
    checkpoint_path: Path | None = None,
) -> float:
    """Run inference with exported soh_hybrid_nn.pt on a causal HI window (or single row)."""
    model, feats, seq_len, mu, sd = load_hybrid_soh_model(checkpoint_path=checkpoint_path)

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

    with torch.no_grad():
        pred = float(model(torch.from_numpy(win[None, ...])).item())
    return float(np.clip(pred, 0.0, 105.0))


if __name__ == "__main__":
    train_hybrid_soh_nn()
