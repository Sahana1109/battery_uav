"""Pack-Level Digital Twin integrating 2RC-ECM, EKF SoC/SoP + Coulomb Drift, Hybrid SoH NN,
Particle Filter RUL, Physics Anomaly Rules, and SHAP Attribution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.explainability import (
    explain_isolation_forest_anomaly,
    explain_single_prediction,
    predict_interval_with_shap,
)
from src.models.model_registry import ModelRegistry
from src.models.particle_filter_rul import ParticleFilterRUL, _regime_from_temp
from src.physics.ekf_estimator import EKFSoCEstimator, TwoRCECM
from src.utils.config import load_config, resolve_path


class PackDigitalTwin:
    """Thread-safe coordinator for pack & cell physics + neural + SMC + SHAP diagnostics."""

    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.config = load_config()
        self.ecm = TwoRCECM.from_json()
        self.registry = registry if registry is not None else ModelRegistry()
        self._pf_priors_path = resolve_path(
            self.config.get("paths", {}).get("particle_filter_path", "artifacts/models/particle_filter_rul.json")
        )
        self._soh_nn_path = resolve_path(
            self.config.get("paths", {}).get("soh_hybrid_nn_path", "artifacts/models/soh_hybrid_nn.pt")
        )

    def evaluate_cell_physics(
        self,
        ts_cycle: pd.DataFrame,
        cycles_history: pd.DataFrame,
        hi_history: pd.DataFrame | None = None,
        n_particles: int = 800,
        coulomb_drift_threshold_pct: float = 12.0,
        compute_nn_shap: bool = True,
    ) -> dict[str, Any]:
        """Run 2RC-ECM + EKF + Hybrid NN (with SHAP) + Particle Filter on a single cell."""
        ts_sorted = ts_cycle.sort_values("Time").reset_index(drop=True)
        cyc_sorted = cycles_history.sort_values("cycle_idx").reset_index(drop=True)
        latest = cyc_sorted.iloc[-1]

        if "cycle_capacity_Ah" in ts_sorted.columns and pd.notna(ts_sorted["cycle_capacity_Ah"].iloc[0]):
            cap_obs = float(ts_sorted["cycle_capacity_Ah"].iloc[0])
        elif pd.notna(latest["capacity_Ah"]):
            cap_obs = float(latest["capacity_Ah"])
        else:
            cap_obs = 1.85
        soh_obs = float(latest["soh_initial_pct"]) if pd.notna(latest["soh_initial_pct"]) else 100.0
        amb_temp = float(latest["ambient_temperature"])
        q_eff = max(cap_obs, 1.40) if amb_temp > 10.0 else max(cap_obs, 1.85)
        r_scale = max(1.0, 100.0 / max(soh_obs, 55.0))
        init_soc = (
            float(ts_sorted["soc_cycle_pct"].iloc[0]) / 100.0
            if "soc_cycle_pct" in ts_sorted.columns and pd.notna(ts_sorted["soc_cycle_pct"].iloc[0])
            else None
        )

        ekf = EKFSoCEstimator(ecm=self.ecm, q_eff_ah=q_eff, r_scale=r_scale)
        ekf_steps = ekf.run_trajectory(
            t_s=ts_sorted["Time"].to_numpy(dtype=float),
            voltage_v=ts_sorted["Voltage_measured"].to_numpy(dtype=float),
            current_a=ts_sorted["Current_measured"].to_numpy(dtype=float),
            temp_c=ts_sorted["Temperature_measured"].to_numpy(dtype=float),
            discharge_negative=True,
            initial_soc=init_soc,
            coulomb_drift_threshold_pct=coulomb_drift_threshold_pct,
        )

        last_step = ekf_steps[-1]
        mid_step = ekf_steps[len(ekf_steps) // 2]
        max_abs_drift = max(abs(s.coulomb_drift_pct) for s in ekf_steps)
        drift_flagged = any(s.coulomb_drift_detected for s in ekf_steps)
        mean_abs_innov_mv = float(np.mean([abs(s.innovation_v) for s in ekf_steps]) * 1000.0)

        # Hybrid SoH NN prediction + GradientExplainer SHAP (if HI sequence provided)
        hybrid_soh_pred = None
        hybrid_soh_shap = None
        if hi_history is not None and not hi_history.empty:
            from src.models.soh_hybrid_nn import HYBRID_HI_FEATURES, predict_hybrid_soh_sequence

            if compute_nn_shap:
                from src.evaluation.explainability import explain_hybrid_soh_nn

                hybrid_soh_shap = explain_hybrid_soh_nn(
                    hi_history[HYBRID_HI_FEATURES],
                    checkpoint_path=self._soh_nn_path,
                    top_k=8,
                )
                # Reuse the exact forward-pass prediction computed inside explain_hybrid_soh_nn
                hybrid_soh_pred = round(
                    float(np.clip(float(hybrid_soh_shap["prediction_value"]), 0.0, 105.0)),
                    2,
                )
            else:
                hybrid_soh_pred = round(
                    predict_hybrid_soh_sequence(hi_history[HYBRID_HI_FEATURES], checkpoint_path=self._soh_nn_path),
                    2,
                )

        # Sequential Particle Filter RUL update across cell's observed cycles
        reg = _regime_from_temp(amb_temp)
        pf = ParticleFilterRUL.from_json(regime=reg, n_particles=n_particles, path=self._pf_priors_path)
        first_re = (
            float(cyc_sorted["last_Re_Ohm"].dropna().iloc[0])
            if "last_Re_Ohm" in cyc_sorted.columns and cyc_sorted["last_Re_Ohm"].notna().any()
            else None
        )
        for row in cyc_sorted.itertuples(index=False):
            r_ratio = None
            if first_re and hasattr(row, "last_Re_Ohm") and pd.notna(row.last_Re_Ohm):
                r_ratio = float(row.last_Re_Ohm) / max(first_re, 1e-4)
            pf.update(int(row.cycle_idx), float(row.soh_initial_pct), observed_resistance_ratio=r_ratio)
        pf_rul = pf.predict_rul(eol_soh_pct=float(self.config["modeling"]["eol_soh_initial_threshold_pct"]))

        return {
            "ecm_ekf": {
                "soc_ekf_mid_pct": mid_step.soc_ekf_pct,
                "soc_ekf_end_pct": last_step.soc_ekf_pct,
                "soc_coulomb_end_pct": last_step.soc_coulomb_pct,
                "coulomb_drift_end_pct": last_step.coulomb_drift_pct,
                "max_abs_coulomb_drift_pct": round(max_abs_drift, 3),
                "coulomb_drift_detected": drift_flagged,
                "mean_abs_innovation_mV": round(mean_abs_innov_mv, 2),
                "sop_discharge_mid_w": mid_step.sop_discharge_w,
                "sop_charge_mid_w": mid_step.sop_charge_w,
                "sop_max_discharge_a": mid_step.sop_max_discharge_a,
                "ekf_soc_std_pct": last_step.ekf_soc_std_pct,
            },
            "hybrid_soh_nn_pct": hybrid_soh_pred,
            "hybrid_soh_shap": hybrid_soh_shap,
            "particle_filter_rul": pf_rul,
        }

    def _compute_pack_shap_attribution(
        self,
        focus_cell_id: str,
        cell_cycles_map: dict[str, pd.DataFrame],
        cell_outputs: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute SHAP attribution for the pack's weakest/anomalous cell using trained ML models."""
        cyc_df = cell_cycles_map.get(focus_cell_id)
        if cyc_df is None or cyc_df.empty:
            return {"available": False, "focus_cell_id": focus_cell_id, "reason": "No cycle history for focus cell."}

        latest_row = cyc_df.sort_values("cycle_idx").iloc[-1].to_dict()
        latest_row["horizon_cycles"] = 10

        soh_shap = None
        rul_shap = None
        anomaly_shap = None
        soh_pred = None
        rul_pred = None
        if self.registry.is_available("soh"):
            soh_res, soh_shap = predict_interval_with_shap(self.registry.load("soh"), latest_row, top_k=6)
            soh_pred = soh_res["prediction"]
        if self.registry.is_available("rul"):
            rul_res, rul_shap = predict_interval_with_shap(self.registry.load("rul"), latest_row, top_k=6)
            rul_pred = rul_res["prediction"]
        if self.registry.is_available("anomaly"):
            anomaly_shap = explain_isolation_forest_anomaly(self.registry.load("anomaly"), latest_row, top_k=6)

        return {
            "available": True,
            "focus_cell_id": focus_cell_id,
            "focus_cycle_idx": int(latest_row.get("cycle_idx", 1)),
            "focus_soh_pct": soh_pred,
            "focus_rul_cycles": rul_pred,
            "soh_shap": soh_shap,
            "rul_shap": rul_shap,
            "anomaly_shap": anomaly_shap,
            "ekf_innovation_mV": cell_outputs[focus_cell_id]["ecm_ekf"]["mean_abs_innovation_mV"],
            "coulomb_drift_pct": cell_outputs[focus_cell_id]["ecm_ekf"]["max_abs_coulomb_drift_pct"],
            "note": (
                "SHAP attributions explain the trained SoH, RUL, and IsolationForest models on the weakest/focus cell's "
                "cycle features. Instantaneous pack ΔV, ΔT, and EKF Coulomb-drift alerts come from deterministic physics limits."
            ),
        }

    def evaluate_pack(
        self,
        cell_timeseries_map: dict[str, pd.DataFrame],
        cell_cycles_map: dict[str, pd.DataFrame],
        n_particles: int = 800,
        coulomb_drift_threshold_pct: float = 12.0,
    ) -> dict[str, Any]:
        """Evaluate an N-cell series UAV pack with pack-level SoC, SoP, RUL, physics rules & SHAP attribution."""
        cell_outputs: dict[str, dict[str, Any]] = {}
        for cid in sorted(cell_timeseries_map.keys()):
            cell_outputs[cid] = self.evaluate_cell_physics(
                ts_cycle=cell_timeseries_map[cid],
                cycles_history=cell_cycles_map[cid],
                n_particles=n_particles,
                coulomb_drift_threshold_pct=coulomb_drift_threshold_pct,
                compute_nn_shap=False,
            )

        # Pack-level series aggregation (weakest-cell limited)
        mid_socs = [v["ecm_ekf"]["soc_ekf_mid_pct"] for v in cell_outputs.values()]
        sops_w = [v["ecm_ekf"]["sop_discharge_mid_w"] for v in cell_outputs.values()]
        ruls = [v["particle_filter_rul"]["rul_median_cycles"] for v in cell_outputs.values()]
        drifts = [v["ecm_ekf"]["max_abs_coulomb_drift_pct"] for v in cell_outputs.values()]
        innovs = [v["ecm_ekf"]["mean_abs_innovation_mV"] for v in cell_outputs.values()]
        drift_cells = [cid for cid, v in cell_outputs.items() if v["ecm_ekf"]["coulomb_drift_detected"]]

        weakest_rul_cell = min(cell_outputs.keys(), key=lambda c: cell_outputs[c]["particle_filter_rul"]["rul_median_cycles"])
        weakest_sop_cell = min(cell_outputs.keys(), key=lambda c: cell_outputs[c]["ecm_ekf"]["sop_discharge_mid_w"])
        highest_innov_cell = max(cell_outputs.keys(), key=lambda c: cell_outputs[c]["ecm_ekf"]["mean_abs_innovation_mV"])

        n_series = len(cell_outputs)
        # Series pack SoP = N_series * weakest cell SoP
        pack_sop_kw = round((min(sops_w) * n_series) / 1000.0, 3)

        # Pack-level voltage imbalance (dV), thermal gradient (dT), and ECM innovation rules
        mid_voltages = [
            float(df.sort_values("Time")["Voltage_measured"].iloc[len(df) // 2])
            for df in cell_timeseries_map.values()
        ]
        max_temps = [
            float(df["Temperature_measured"].max())
            for df in cell_timeseries_map.values()
        ]
        pack_dv_mv = round((max(mid_voltages) - min(mid_voltages)) * 1000.0, 1) if mid_voltages else 0.0
        pack_dt_c = round(max(max_temps) - min(max_temps), 2) if max_temps else 0.0

        pack_alerts: list[dict[str, str]] = []
        if pack_dv_mv >= 200.0:
            pack_alerts.append({"severity": "critical", "code": "PACK_IMBALANCE_RED", "detail": f"Pack voltage imbalance ΔV = {pack_dv_mv:.1f} mV (>= 200 mV critical threshold)."})
        elif pack_dv_mv >= 120.0:
            pack_alerts.append({"severity": "warning", "code": "PACK_IMBALANCE_AMBER", "detail": f"Pack voltage imbalance ΔV = {pack_dv_mv:.1f} mV (>= 120 mV load warning threshold)."})

        if pack_dt_c >= 12.0:
            pack_alerts.append({"severity": "critical", "code": "PACK_THERMAL_GRADIENT_RED", "detail": f"Pack thermal gradient ΔT = {pack_dt_c:.1f} °C (>= 12 °C critical threshold)."})
        elif pack_dt_c >= 5.0:
            pack_alerts.append({"severity": "warning", "code": "PACK_THERMAL_GRADIENT_AMBER", "detail": f"Pack thermal gradient ΔT = {pack_dt_c:.1f} °C (>= 5 °C warning threshold)."})

        if drift_cells:
            pack_alerts.append({"severity": "critical", "code": "COULOMB_DRIFT_FAULT", "detail": f"EKF vs Coulomb counting divergence detected on cell(s): {', '.join(drift_cells)}."})

        max_innov_mv = max(innovs) if innovs else 0.0
        if max_innov_mv >= 250.0:
            pack_alerts.append({"severity": "critical", "code": "ECM_RESIDUAL_FAULT", "detail": f"2RC-ECM voltage innovation residual on {highest_innov_cell} reached {max_innov_mv:.1f} mV (>= 250 mV limit)."})

        pack_rul = round(float(min(ruls)), 2)
        if pack_rul <= 15.0:
            pack_alerts.append({"severity": "critical", "code": "PACK_RUL_CRITICAL", "detail": f"Weakest cell {weakest_rul_cell} projected RUL is {pack_rul:.0f} cycles (<= 15 cycle retirement threshold)."})
        elif pack_rul <= 30.0:
            pack_alerts.append({"severity": "warning", "code": "PACK_RUL_AMBER", "detail": f"Weakest cell {weakest_rul_cell} projected RUL is {pack_rul:.0f} cycles (<= 30 cycle advisory threshold)."})

        focus_cell = (
            drift_cells[0]
            if drift_cells
            else (highest_innov_cell if max_innov_mv >= 150.0 else weakest_rul_cell)
        )
        pack_shap = self._compute_pack_shap_attribution(focus_cell, cell_cycles_map, cell_outputs)

        telemetry_frames = self._build_pack_telemetry_frames(
            cell_timeseries_map=cell_timeseries_map,
            cell_outputs=cell_outputs,
            drift_cells=drift_cells,
            pack_sop_kw=pack_sop_kw,
            pack_rul=pack_rul,
        )
        tfet_max_c = max((f["tfet_c"] for f in telemetry_frames), default=0.0)
        latest_bal_mask = telemetry_frames[-1]["bal_stat_mask"] if telemetry_frames else 0
        latest_fault_flags = telemetry_frames[-1]["fault_reg_flags"] if telemetry_frames else []

        return {
            "pack_cells_count": n_series,
            "pack_soc_ekf_pct": round(float(min(mid_socs)), 2),
            "pack_sop_discharge_kw": pack_sop_kw,
            "pack_rul_median_cycles": round(float(min(ruls)), 2),
            "pack_voltage_imbalance_mv": pack_dv_mv,
            "pack_thermal_gradient_c": pack_dt_c,
            "pack_alerts": pack_alerts,
            "weakest_rul_cell": weakest_rul_cell,
            "weakest_sop_cell": weakest_sop_cell,
            "max_coulomb_drift_pct": round(float(max(drifts)), 3),
            "coulomb_drift_cells": drift_cells,
            "pack_shap_attribution": pack_shap,
            "cells": cell_outputs,
            "pack_tfet_max_c": tfet_max_c,
            "pack_bal_stat_mask": latest_bal_mask,
            "pack_fault_reg_flags": latest_fault_flags,
            "pack_telemetry_frames": telemetry_frames,
        }

    def _build_pack_telemetry_frames(
        self,
        cell_timeseries_map: dict[str, pd.DataFrame],
        cell_outputs: dict[str, dict[str, Any]],
        drift_cells: list[str],
        pack_sop_kw: float,
        pack_rul: float = 100.0,
        n_frames: int = 36,
    ) -> list[dict[str, Any]]:
        """Extract synchronized per-cell Vc/Tc/Tfet/BAL_STAT/FAULT_REG replay frames."""
        sorted_cids = sorted(cell_timeseries_map.keys())
        sorted_dfs = {
            cid: cell_timeseries_map[cid].sort_values("Time").reset_index(drop=True)
            for cid in sorted_cids
        }
        max_duration_s = max(
            (float(df["Time"].iloc[-1]) - float(df["Time"].iloc[0]) for df in sorted_dfs.values() if len(df) > 1),
            default=1800.0,
        )
        frames: list[dict[str, Any]] = []
        for k in range(n_frames):
            frac = k / max(1, n_frames - 1)
            raw_cells: list[dict[str, Any]] = []
            for cid in sorted_cids:
                df = sorted_dfs[cid]
                if df.empty:
                    continue
                idx = min(len(df) - 1, int(round(frac * (len(df) - 1))))
                prev_idx = max(0, idx - max(1, len(df) // n_frames))
                v = float(df["Voltage_measured"].iloc[idx])
                i_dis = abs(float(df["Current_measured"].iloc[idx]))
                temp = float(df["Temperature_measured"].iloc[idx])
                t_s = float(df["Time"].iloc[idx])
                dt_s = max(1.0, t_s - float(df["Time"].iloc[prev_idx]))
                dt_rate = ((temp - float(df["Temperature_measured"].iloc[prev_idx])) / dt_s) * 60.0
                ekf = cell_outputs[cid]["ecm_ekf"]
                if "soc_cycle_pct" in df.columns and pd.notna(df["soc_cycle_pct"].iloc[idx]):
                    soc_pct = float(df["soc_cycle_pct"].iloc[idx])
                else:
                    soc_pct = float(max(0.0, min(100.0, 100.0 * (1.0 - frac) + ekf["soc_ekf_end_pct"] * frac)))
                raw_cells.append(
                    {
                        "cell_id": cid,
                        "voltage_v": round(v, 4),
                        "current_a": round(i_dis, 3),
                        "temp_c": round(temp, 2),
                        "dT_dt_c_per_min": round(dt_rate, 2),
                        "soc_ekf_pct": round(soc_pct, 1),
                        "sop_w": round(float(ekf["sop_discharge_mid_w"]), 2),
                        "t_s": t_s,
                    }
                )
            if not raw_cells:
                continue

            voltages = [c["voltage_v"] for c in raw_cells]
            temps = [c["temp_c"] for c in raw_cells]
            currents = [c["current_a"] for c in raw_cells]
            v_min, v_max = min(voltages), max(voltages)
            v_mean = sum(voltages) / len(voltages)
            t_min, t_max = min(temps), max(temps)
            mean_i = sum(currents) / len(currents)
            dv_mv = round((v_max - v_min) * 1000.0, 1)
            dt_c = round(t_max - t_min, 2)
            max_dt_rate = round(max(c["dT_dt_c_per_min"] for c in raw_cells), 2)
            tfet_c = round(t_max + 7.5 + 1.15 * (mean_i ** 2) + (9.0 if dv_mv >= 150.0 else 0.0), 2)

            bal_mask = 0
            for bit_idx, c in enumerate(raw_cells):
                delta_mv = round((c["voltage_v"] - v_mean) * 1000.0, 1)
                c["delta_from_mean_mv"] = delta_mv
                # Passive balancing can only bleed charge, so only cells above the lowest one qualify.
                bal_active = dv_mv >= 50.0 and round((c["voltage_v"] - v_min) * 1000.0, 1) >= 50.0
                c["balancing"] = bool(bal_active)
                if bal_active:
                    bal_mask |= 1 << bit_idx
                if c["voltage_v"] <= 2.85 or c["voltage_v"] >= 4.22 or c["temp_c"] >= 60.0:
                    c["status"] = "red"
                elif c["voltage_v"] <= 3.10 or c["voltage_v"] >= 4.18 or c["temp_c"] >= 50.0 or bal_active:
                    c["status"] = "amber"
                else:
                    c["status"] = "green"

            flags: list[str] = []
            if v_min <= 2.85:
                flags.append("CUV_RED")
            elif v_min <= 3.10:
                flags.append("CUV_AMBER")
            if v_max >= 4.22:
                flags.append("COV_RED")
            elif v_max >= 4.18:
                flags.append("COV_AMBER")
            if dv_mv >= 200.0:
                flags.append("DV_RED")
            elif dv_mv >= 120.0:
                flags.append("DV_AMBER")
            if t_max >= 60.0:
                flags.append("OTD_RED")
            elif t_max >= 50.0:
                flags.append("OTD_AMBER")
            if dt_c >= 12.0:
                flags.append("DT_RED")
            elif dt_c >= 5.0:
                flags.append("DT_AMBER")
            if tfet_c >= 85.0:
                flags.append("TFET_RED")
            elif tfet_c >= 65.0:
                flags.append("TFET_AMBER")
            if drift_cells and frac >= 0.20:
                flags.append("COULOMB_DRIFT")
            if pack_rul <= 15.0 and frac >= 0.35:
                flags.append("RUL_LOW")

            if any(f.endswith("_RED") or f in ("COULOMB_DRIFT", "RUL_LOW") for f in flags):
                frame_status = "red"
            elif any(f.endswith("_AMBER") for f in flags) or bal_mask > 0:
                frame_status = "amber"
            else:
                frame_status = "green"

            min_soc = min(c["soc_ekf_pct"] for c in raw_cells)
            endurance_min = round(max(0.0, (min_soc / 100.0) * (max_duration_s / 60.0)), 1)
            frames.append(
                {
                    "frame_idx": k,
                    "t_s": round(sum(c["t_s"] for c in raw_cells) / len(raw_cells), 1),
                    "progress_pct": round(frac * 100.0, 1),
                    "pack_voltage_v": round(sum(voltages), 3),
                    "pack_current_a": round(mean_i, 3),
                    "pack_soc_pct": round(min_soc, 1),
                    "pack_sop_kw": round(pack_sop_kw * max(0.35, min_soc / 100.0), 3),
                    "estimated_endurance_min": endurance_min,
                    "pack_dv_mv": dv_mv,
                    "pack_dt_c": dt_c,
                    "max_dT_dt_c_per_min": max_dt_rate,
                    "tfet_c": tfet_c,
                    "bal_stat_mask": bal_mask,
                    "fault_reg_flags": flags,
                    "status": frame_status,
                    "cells": [{k2: v2 for k2, v2 in c.items() if k2 != "t_s"} for c in raw_cells],
                }
            )
        return frames

