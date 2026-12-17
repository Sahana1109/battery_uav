"""Particle Filter (Sequential Monte Carlo) for Battery Remaining Useful Life (RUL).

Calibrates baseline exponential and power-law capacity fade & resistance growth priors
across full cell lifetimes on NASA PCoE dev cells, then initializes 500-1,000 particles
(default 800) that assimilate each new flight cycle observation and project when capacity
crosses the 80% SoH End-of-Life retirement threshold.

Exports calibrated priors and held-out test benchmarks to artifacts/models/particle_filter_rul.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.utils.config import load_config, resolve_path


def _regime_from_temp(temp_c: float | None) -> str:
    if temp_c is None or np.isnan(temp_c):
        return "room"
    t = float(temp_c)
    if t <= 10.0:
        return "cold"
    if t >= 35.0:
        return "hot"
    return "room"


def _fit_cell_priors(k_arr: np.ndarray, q_arr: np.ndarray, r_arr: np.ndarray | None = None) -> dict[str, float]:
    """Fit power-law capacity fade q(k)=1-a*k^b, exponential fade, and resistance growth rate."""
    k = np.maximum(k_arr.astype(float), 1.0)
    fade = np.clip(1.0 - q_arr.astype(float), 0.0, 0.8)

    # 1. Power-law fit: fade(k) = a * k^b (well-conditioned exponent bounds [0.65, 1.35])
    res_pow = least_squares(
        lambda p: p[0] * (k ** p[1]) - fade,
        x0=np.array([0.003, 0.95]),
        bounds=([1e-4, 0.65], [0.08, 1.35]),
        loss="soft_l1",
        f_scale=0.02,
        max_nfev=200,
    )
    a_pow, b_pow = float(res_pow.x[0]), float(res_pow.x[1])
    pow_rmse = float(np.sqrt(np.mean((res_pow.fun) ** 2)))

    # 2. Exponential fit: fade(k) = c * (exp(d * k) - 1)
    res_exp = least_squares(
        lambda p: p[0] * (np.exp(np.clip(p[1] * k, 0.0, 10.0)) - 1.0) - fade,
        x0=np.array([0.05, 0.008]),
        bounds=([1e-4, 1e-4], [0.80, 0.15]),
        loss="soft_l1",
        f_scale=0.02,
        max_nfev=200,
    )
    c_exp, d_exp = float(res_exp.x[0]), float(res_exp.x[1])
    exp_rmse = float(np.sqrt(np.mean((res_exp.fun) ** 2)))

    # 3. Resistance growth rate lambda_R in r(k) = exp(lambda_R * k)
    lambda_r = 0.0025
    if r_arr is not None:
        valid = np.isfinite(r_arr) & (r_arr > 0.5) & (r_arr < 5.0)
        if np.sum(valid) >= 5:
            kv = k[valid]
            rv = r_arr[valid]
            res_r = least_squares(
                lambda p: np.exp(np.clip(p[0] * kv, -1.0, 3.0)) - rv,
                x0=np.array([0.003]),
                bounds=([0.0], [0.05]),
                loss="soft_l1",
                f_scale=0.05,
                max_nfev=100,
            )
            lambda_r = float(res_r.x[0])

    return {
        "a_pow": a_pow,
        "b_pow": b_pow,
        "pow_rmse": pow_rmse,
        "c_exp": c_exp,
        "d_exp": d_exp,
        "exp_rmse": exp_rmse,
        "lambda_r": lambda_r,
    }


_PF_PRIORS_CACHE: dict[str, dict[str, Any]] = {}


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


class ParticleFilterRUL:
    """Sequential Monte Carlo Particle Filter (500-1,000 particles) for cycle-by-cycle RUL."""

    def __init__(
        self,
        priors: dict[str, Any],
        regime: str = "room",
        n_particles: int = 800,
        seed: int = 42,
    ) -> None:
        if not (500 <= n_particles <= 1000):
            raise ValueError(f"n_particles must be in [500, 1000], got {n_particles}")
        self.priors = priors
        self.regime = regime if regime in priors["regimes"] else "global"
        self.n_particles = int(n_particles)
        self.rng = np.random.default_rng(seed)

        reg_p = priors["regimes"][self.regime]
        self.c_knee = float(priors.get("c_knee", 0.25))
        self.sigma_q_obs = float(priors.get("sigma_q_obs", 0.018))
        self.sigma_r_obs = float(priors.get("sigma_r_obs", 0.08))
        self.sigma_q_proc = float(priors.get("sigma_q_proc", 0.005))
        self.sigma_r_proc = float(priors.get("sigma_r_proc", 0.012))

        # Sample (log_a, b) from calibrated 2D multivariate normal prior to preserve a-b correlation
        log_a_mu = float(reg_p.get("log_a_mean", np.log(max(reg_p["a_pow_mean"], 2e-4))))
        log_a_sd = float(np.clip(reg_p.get("log_a_std", 0.90), 0.60, 1.35))
        b_mu = float(reg_p["b_pow_mean"])
        b_sd = float(np.clip(reg_p["b_pow_std"], 0.10, 0.25))
        corr_ab = float(np.clip(reg_p.get("corr_log_a_b", -0.65), -0.90, 0.20))

        mean_2d = np.array([log_a_mu, b_mu], dtype=float)
        cov_2d = np.array([
            [log_a_sd ** 2, corr_ab * log_a_sd * b_sd],
            [corr_ab * log_a_sd * b_sd, b_sd ** 2],
        ], dtype=float)
        samples_2d = self.rng.multivariate_normal(mean_2d, cov_2d, size=self.n_particles)
        self.a = np.clip(np.exp(samples_2d[:, 0]), 2e-4, 0.08)
        self.b = np.clip(samples_2d[:, 1], 0.55, 1.45)
        self.lam_r = np.clip(
            self.rng.normal(reg_p["lambda_r_mean"], float(np.clip(reg_p["lambda_r_std"], 8e-4, 0.004)), size=self.n_particles),
            2e-4,
            0.03,
        )
        self.q = np.clip(self.rng.normal(1.0, 0.01, size=self.n_particles), 0.92, 1.02)
        self.r = np.clip(self.rng.normal(1.0, 0.03, size=self.n_particles), 0.90, 1.15)
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=float)
        self.current_cycle = 0
        self.history: list[dict[str, float]] = []

    @classmethod
    def from_json(
        cls,
        regime: str = "room",
        n_particles: int = 800,
        seed: int = 42,
        path: Path | None = None,
    ) -> "ParticleFilterRUL":
        cfg = load_config()
        p = path or resolve_path(cfg.get("paths", {}).get("particle_filter_path", "artifacts/models/particle_filter_rul.json"))
        key = str(p.resolve())
        priors = _PF_PRIORS_CACHE.get(key)
        if priors is None:
            with open(p, "r", encoding="utf-8") as fh:
                priors = json.load(fh)
            _PF_PRIORS_CACHE[key] = priors
        return cls(priors=priors, regime=regime, n_particles=n_particles, seed=seed)

    def _step_particles(self, target_cycle: int) -> None:
        start_c = self.current_cycle + 1
        for k in range(start_c, target_cycle + 1):
            kf = float(max(k, 1))
            r_inc = self.lam_r * self.r + self.rng.normal(0.0, self.sigma_r_proc, size=self.n_particles)
            self.r = np.clip(self.r + r_inc, 0.85, 4.5)

            knee_mult = np.exp(np.clip(self.c_knee * (self.r - 1.0), -0.3, 1.5))
            dq = self.a * self.b * (kf ** (self.b - 1.0)) * knee_mult
            dq = np.clip(dq, 0.0, 0.08)
            self.q = np.clip(self.q - dq + self.rng.normal(0.0, self.sigma_q_proc, size=self.n_particles), 0.30, 1.04)

            # Mild parameter random walk to track sudden shifts / knee points
            self.a = np.clip(self.a * np.exp(self.rng.normal(0.0, 0.015, size=self.n_particles)), 1e-4, 0.10)
            self.b = np.clip(self.b + self.rng.normal(0.0, 0.008, size=self.n_particles), 0.35, 1.90)
            self.lam_r = np.clip(self.lam_r * np.exp(self.rng.normal(0.0, 0.015, size=self.n_particles)), 1e-4, 0.04)

        self.current_cycle = int(target_cycle)

    def update(
        self,
        cycle_idx: int,
        observed_soh_pct: float,
        observed_resistance_ratio: float | None = None,
    ) -> dict[str, float]:
        """Assimilate one flight cycle observation (SoH % and optional resistance ratio R/R0)."""
        q_obs = float(observed_soh_pct) / 100.0
        if self.current_cycle == 0 and cycle_idx <= 1:
            self.q = np.clip(self.rng.normal(q_obs, 0.012, size=self.n_particles), 0.50, 1.03)
            if observed_resistance_ratio is not None and np.isfinite(observed_resistance_ratio):
                self.r = np.clip(self.rng.normal(float(observed_resistance_ratio), 0.03, size=self.n_particles), 0.80, 4.0)
            self.current_cycle = int(cycle_idx)
        else:
            if cycle_idx > self.current_cycle:
                self._step_particles(int(cycle_idx))

        # Log-likelihood update
        ll = -0.5 * ((q_obs - self.q) / self.sigma_q_obs) ** 2
        if observed_resistance_ratio is not None and np.isfinite(observed_resistance_ratio):
            r_obs = float(observed_resistance_ratio)
            ll = ll - 0.5 * ((r_obs - self.r) / self.sigma_r_obs) ** 2

        ll = ll - np.max(ll)
        w = self.weights * np.exp(np.clip(ll, -50.0, 0.0))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-300 or not np.isfinite(w_sum):
            self.weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=float)
        else:
            self.weights = w / w_sum

        n_eff = float(1.0 / np.sum(self.weights ** 2))
        if n_eff < 0.5 * self.n_particles:
            idx = _systematic_resample(self.weights, self.rng)
            self.q = self.q[idx]
            self.r = self.r[idx]
            self.a = self.a[idx]
            self.b = self.b[idx]
            self.lam_r = self.lam_r[idx]

            # Liu-West kernel shrinkage to avoid particle collapse
            a_lw = 0.96
            h_lw = np.sqrt(1.0 - a_lw ** 2)
            for arr, lo, hi in [
                (self.a, 1e-4, 0.10),
                (self.b, 0.35, 1.90),
                (self.lam_r, 1e-4, 0.04),
            ]:
                mu = float(np.mean(arr))
                sd = max(float(np.std(arr)), 1e-6)
                arr[:] = np.clip(a_lw * arr + (1.0 - a_lw) * mu + self.rng.normal(0.0, h_lw * sd, size=self.n_particles), lo, hi)

            self.weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=float)
            n_eff = float(self.n_particles)

        est_soh = float(np.sum(self.weights * self.q) * 100.0)
        est_r_ratio = float(np.sum(self.weights * self.r))
        self.history.append({
            "cycle_idx": int(self.current_cycle),
            "observed_soh_pct": round(float(observed_soh_pct), 3),
            "filtered_soh_pct": round(est_soh, 3),
            "filtered_r_ratio": round(est_r_ratio, 3),
            "n_eff": round(n_eff, 1),
        })
        return self.history[-1]

    def predict_rul(
        self,
        eol_soh_pct: float = 80.0,
        max_horizon: int = 400,
        trajectory_horizons: tuple[int, ...] = (5, 10, 20, 30, 50),
    ) -> dict[str, Any]:
        """Project particle ensemble forward to estimate cycles until crossing 80% SoH threshold."""
        q_thresh = float(eol_soh_pct) / 100.0

        # Sample unweighted ensemble for fast vectorized rollout
        idx = _systematic_resample(self.weights, self.rng)
        q_sim = self.q[idx].copy()
        r_sim = self.r[idx].copy()
        a_sim = self.a[idx]
        b_sim = self.b[idx]
        lam_sim = self.lam_r[idx]

        rul_arr = np.full(self.n_particles, float(max_horizon), dtype=float)
        already_eol = q_sim <= q_thresh
        rul_arr[already_eol] = 0.0
        crossed = already_eol.copy()

        traj_summary: list[dict[str, float]] = []
        max_h_set = set(trajectory_horizons)

        for m in range(1, max_horizon + 1):
            kf = float(max(self.current_cycle + m, 1))
            r_sim = np.clip(r_sim + lam_sim * r_sim, 0.85, 5.0)
            knee_mult = np.exp(np.clip(self.c_knee * (r_sim - 1.0), -0.3, 1.5))
            dq = np.clip(a_sim * b_sim * (kf ** (b_sim - 1.0)) * knee_mult, 0.0, 0.08)
            q_sim = np.clip(q_sim - dq, 0.25, 1.04)

            newly = (~crossed) & (q_sim <= q_thresh)
            rul_arr[newly] = float(m)
            crossed |= newly

            if m in max_h_set:
                traj_summary.append({
                    "horizon_cycles": int(m),
                    "target_cycle_idx": int(self.current_cycle + m),
                    "median_soh_pct": round(float(np.median(q_sim) * 100.0), 2),
                    "p05_soh_pct": round(float(np.percentile(q_sim, 5) * 100.0), 2),
                    "p95_soh_pct": round(float(np.percentile(q_sim, 95) * 100.0), 2),
                })

        return {
            "current_cycle_idx": int(self.current_cycle),
            "n_particles": self.n_particles,
            "eol_threshold_pct": float(eol_soh_pct),
            "rul_median_cycles": round(float(np.median(rul_arr)), 2),
            "rul_mean_cycles": round(float(np.mean(rul_arr)), 2),
            "rul_lower_p05_cycles": round(float(np.percentile(rul_arr, 5)), 2),
            "rul_upper_p95_cycles": round(float(np.percentile(rul_arr, 95)), 2),
            "eol_within_50_cycles_prob": round(float(np.mean(rul_arr <= 50.0)), 4),
            "projected_soh_horizons": traj_summary,
        }


def calibrate_particle_filter(
    n_particles: int = 800,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Fit exponential/power-law capacity & resistance priors on dev cells and benchmark on test cells."""
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    out_path = output_path or resolve_path(cfg.get("paths", {}).get("particle_filter_path", "artifacts/models/particle_filter_rul.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cycles = pd.read_parquet(proc_dir / "nasa_cycle_features.parquet")
    clean = cycles[cycles["is_clean_cycle"] & (~cycles["is_crashed_cohort"])].sort_values(["battery_id", "cycle_idx"]).copy()
    dev = clean[clean["split"] == "dev"].copy()
    test = clean[clean["split"] == "test"].copy()

    cell_fits: list[dict[str, Any]] = []
    for bid, grp in dev.groupby("battery_id", sort=True):
        if len(grp) < 12:
            continue
        k = grp["cycle_idx"].to_numpy(dtype=float)
        q = grp["soh_initial_pct"].to_numpy(dtype=float) / 100.0
        if "last_Re_Ohm" in grp.columns and grp["last_Re_Ohm"].notna().sum() >= 5:
            re = grp["last_Re_Ohm"].to_numpy(dtype=float)
            first_valid = re[np.isfinite(re)][0]
            r_ratio = re / max(float(first_valid), 1e-4)
        else:
            r_ratio = None
        fit = _fit_cell_priors(k, q, r_ratio)
        fit["battery_id"] = str(bid)
        fit["regime"] = _regime_from_temp(float(grp["ambient_temperature"].median()))
        fit["n_cycles"] = int(len(grp))
        cell_fits.append(fit)

    fit_df = pd.DataFrame(cell_fits)

    def _agg_stats(sub_df: pd.DataFrame) -> dict[str, float]:
        log_a = np.log(np.clip(sub_df["a_pow"].to_numpy(dtype=float), 1e-4, 0.2))
        b_arr = sub_df["b_pow"].to_numpy(dtype=float)
        corr = float(np.corrcoef(log_a, b_arr)[0, 1]) if len(sub_df) >= 3 and np.std(log_a) > 1e-6 and np.std(b_arr) > 1e-6 else -0.65
        return {
            "n_cells": int(len(sub_df)),
            "a_pow_mean": round(float(sub_df["a_pow"].median()), 6),
            "a_pow_std": round(float(sub_df["a_pow"].std(ddof=0)), 6),
            "log_a_mean": round(float(np.median(log_a)), 4),
            "log_a_std": round(float(np.std(log_a, ddof=0)), 4),
            "b_pow_mean": round(float(sub_df["b_pow"].median()), 4),
            "b_pow_std": round(float(sub_df["b_pow"].std(ddof=0)), 4),
            "corr_log_a_b": round(corr if np.isfinite(corr) else -0.65, 4),
            "c_exp_mean": round(float(sub_df["c_exp"].median()), 6),
            "d_exp_mean": round(float(sub_df["d_exp"].median()), 6),
            "lambda_r_mean": round(float(sub_df["lambda_r"].median()), 6),
            "lambda_r_std": round(float(sub_df["lambda_r"].std(ddof=0)), 6),
            "mean_pow_fit_rmse": round(float(sub_df["pow_rmse"].mean()), 5),
            "mean_exp_fit_rmse": round(float(sub_df["exp_rmse"].mean()), 5),
        }

    regimes: dict[str, Any] = {"global": _agg_stats(fit_df)}
    for reg_name in ("cold", "room", "hot"):
        sub = fit_df[fit_df["regime"] == reg_name]
        regimes[reg_name] = _agg_stats(sub) if len(sub) >= 2 else regimes["global"]

    priors = {
        "model_type": "ParticleFilterRUL (Power-Law + Resistance-Coupled Knee)",
        "dataset_source": "nasa_pcoe",
        "default_n_particles": int(n_particles),
        "eol_threshold_pct": float(cfg["modeling"]["eol_soh_initial_threshold_pct"]),
        "c_knee": 0.25,
        "sigma_q_obs": 0.022,
        "sigma_r_obs": 0.08,
        "sigma_q_proc": 0.0045,
        "sigma_r_proc": 0.012,
        "regimes": regimes,
        "dev_cell_fits": cell_fits,
    }

    # Benchmark sequential updates on held-out uncensored test cells
    eval_rows: list[dict[str, Any]] = []
    uncens_test = test[(~test["is_censored"]) & test["rul_cycles"].notna()].copy()
    for bid, grp in uncens_test.groupby("battery_id", sort=True):
        grp = grp.sort_values("cycle_idx").reset_index(drop=True)
        pre_eol = grp[grp["soh_initial_pct"] > 80.0]
        if len(pre_eol) < 6:
            continue
        reg = _regime_from_temp(float(grp["ambient_temperature"].median()))
        pf = ParticleFilterRUL(priors=priors, regime=reg, n_particles=n_particles, seed=seed)

        first_re = grp["last_Re_Ohm"].dropna().iloc[0] if grp["last_Re_Ohm"].notna().any() else np.nan
        checkpoints = {int(len(pre_eol) * f) for f in (0.3, 0.5, 0.75)}
        for idx_row, row in enumerate(pre_eol.itertuples(index=False)):
            r_ratio = (float(row.last_Re_Ohm) / float(first_re)) if (pd.notna(row.last_Re_Ohm) and pd.notna(first_re)) else None
            pf.update(int(row.cycle_idx), float(row.soh_initial_pct), r_ratio)
            if idx_row in checkpoints:
                proj = pf.predict_rul(eol_soh_pct=80.0)
                eval_rows.append({
                    "battery_id": str(bid),
                    "cycle_idx": int(row.cycle_idx),
                    "true_rul_cycles": float(row.rul_cycles),
                    "pred_rul_median_cycles": proj["rul_median_cycles"],
                    "lower_p05_cycles": proj["rul_lower_p05_cycles"],
                    "upper_p95_cycles": proj["rul_upper_p95_cycles"],
                    "covered_90": bool(proj["rul_lower_p05_cycles"] <= float(row.rul_cycles) <= proj["rul_upper_p95_cycles"]),
                })

    if eval_rows:
        ev_df = pd.DataFrame(eval_rows)
        err = ev_df["pred_rul_median_cycles"] - ev_df["true_rul_cycles"]
        priors["held_out_test_evaluation"] = {
            "n_checkpoints": int(len(ev_df)),
            "test_cells": sorted(ev_df["battery_id"].unique().tolist()),
            "test_mae_cycles": round(float(np.mean(np.abs(err))), 2),
            "test_rmse_cycles": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "empirical_90_coverage": round(float(ev_df["covered_90"].mean()), 4),
            "checkpoints": eval_rows,
        }
    else:
        priors["held_out_test_evaluation"] = {"n_checkpoints": 0}

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(priors, fh, indent=2)

    te = priors["held_out_test_evaluation"]
    print(
        f"[Particle Filter RUL] Saved {out_path.name} ({n_particles} particles) | "
        f"Dev fits={len(cell_fits)} cells | Held-out test MAE={te.get('test_mae_cycles')} cycles, "
        f"90% coverage={te.get('empirical_90_coverage')}"
    )
    return priors


if __name__ == "__main__":
    calibrate_particle_filter()
