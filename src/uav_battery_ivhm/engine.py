"""Master IVHMEngine Orchestrator for UAV Li-Ion Battery Health Monitoring."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from uav_battery_ivhm.anomaly_xai import AnomalyXAIProcessor
from uav_battery_ivhm.config_utils import load_pack_config, require_artifact, resolve_artifact_path
from uav_battery_ivhm.daq_reader import DAQFrame, DAQReader
from uav_battery_ivhm.feature_extractor import FeatureExtractor
from uav_battery_ivhm.rul_particle_filter import ParticleFilterRUL, _regime_from_temp
from uav_battery_ivhm.soc_ekf import PackEKFManager, TwoRCECM
from uav_battery_ivhm.soh_predictor import HybridSoHPredictor


class IVHMEngine:
    """Real-time & replay Integrated Vehicle Health Management (IVHM) orchestrator."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        ecm_params_path: str | Path | None = None,
        soh_model_path: str | Path | None = None,
        pf_priors_path: str | Path | None = None,
        n_particles: int | None = None,
        enable_profiling: bool = True,
    ) -> None:
        self.cfg = load_pack_config(config_path)
        pack_cfg = self.cfg.get("pack", {})
        feat_cfg = self.cfg.get("features", {})
        mod_cfg = self.cfg.get("models", {})
        art_cfg = self.cfg.get("artifacts", {})

        self.enable_profiling = bool(enable_profiling)
        self.nominal_capacity_ah = float(pack_cfg.get("nominal_capacity_ah", 2.0))
        self.baseline_rdc_ohm = float(pack_cfg.get("baseline_rdc_ohm", 0.085))
        self.eol_soh_pct = float(pack_cfg.get("eol_soh_pct", 80.0))

        # Explicit constructor paths win over the config's `artifacts:` section, which wins over
        # the defaults. Resolution falls back to the bundled copies; anything still missing raises.
        ecm_path = require_artifact(
            resolve_artifact_path(
                ecm_params_path or art_cfg.get("ecm_params_path", "artifacts/models/ecm_params.json"),
                self.cfg,
            ),
            "ECM parameters file (ecm_params_path)",
        )
        soh_path = require_artifact(
            resolve_artifact_path(
                soh_model_path or art_cfg.get("soh_hybrid_nn_path", "artifacts/models/soh_hybrid_nn.pt"),
                self.cfg,
            ),
            "SoH hybrid NN checkpoint (soh_hybrid_nn_path)",
        )
        pf_path = require_artifact(
            resolve_artifact_path(
                pf_priors_path or art_cfg.get("particle_filter_path", "artifacts/models/particle_filter_rul.json"),
                self.cfg,
            ),
            "particle-filter RUL priors file (particle_filter_path)",
        )

        self.ecm = TwoRCECM.from_json(ecm_path)
        self.ekf_manager = PackEKFManager(
            ecm=self.ecm,
            nominal_capacity_ah=self.nominal_capacity_ah,
            i_max_cell_a=float(pack_cfg.get("i_max_cell_a", 6.0)),
            coulomb_drift_threshold_pct=float(mod_cfg.get("ekf_coulomb_drift_amber_pct", 12.0)),
        )
        self.feature_extractor = FeatureExtractor(
            baseline_rdc_ohm=self.baseline_rdc_ohm,
            dcir_min_step_a=float(feat_cfg.get("dcir_min_step_a", 0.5)),
            dcir_min_ohm=float(feat_cfg.get("dcir_min_ohm", 0.005)),
            dcir_max_ohm=float(feat_cfg.get("dcir_max_ohm", 2.0)),
            dcir_ema_alpha=float(feat_cfg.get("dcir_ema_alpha", 0.30)),
            bal_duty_window_frames=int(feat_cfg.get("bal_duty_window_frames", 200)),
            rest_current_threshold_a=float(self.cfg.get("thresholds", {}).get("load_current_rest_threshold_a", 0.25)),
        )
        self.soh_predictor = HybridSoHPredictor(
            checkpoint_path=soh_path,
            baseline_rdc_ohm=self.baseline_rdc_ohm,
        )
        self.anomaly_xai = AnomalyXAIProcessor(cfg=self.cfg)
        pf_particles = int(n_particles or mod_cfg.get("particle_filter_n_particles", 800))
        pf_seed = int(mod_cfg.get("particle_filter_seed", 42))
        self.particle_filter = ParticleFilterRUL.from_json(
            path=pf_path,
            regime="room",
            n_particles=pf_particles,
            seed=pf_seed,
        )

        self._dict_adapter = DAQReader(
            mode="replay",
            source=[],
            lowpass_alpha=float(self.cfg.get("daq", {}).get("lowpass_alpha", 0.35)),
            staleness_timeout_s=float(self.cfg.get("daq", {}).get("staleness_timeout_s", 0.75)),
            hard_timeout_s=float(self.cfg.get("daq", {}).get("hard_timeout_s", 1.5)),
            discharge_positive=bool(self.cfg.get("daq", {}).get("discharge_positive", True)),
        )

        self._step_idx = 0
        self._last_pf_cycle = 0
        self._last_soh_out: dict[str, Any] | None = None
        self._last_rul_out: dict[str, Any] | None = None
        self._step_latencies_ms: list[float] = []
        self._stage_latencies_ms: dict[str, list[float]] = {
            "features_ms": [],
            "ekf_ms": [],
            "soh_ms": [],
            "rul_pf_ms": [],
            "anomaly_xai_ms": [],
        }

    def reset(self) -> None:
        self.ekf_manager.reset()
        self.feature_extractor.reset()
        self.soh_predictor.reset()
        self.anomaly_xai.reset()
        self.particle_filter.reset()
        self._step_idx = 0
        self._last_pf_cycle = 0
        self._last_soh_out = None
        self._last_rul_out = None
        self._step_latencies_ms.clear()
        for lst in self._stage_latencies_ms.values():
            lst.clear()

    def record_cycle_completion(
        self,
        cycle_idx: int,
        observed_soh_pct: float,
        observed_resistance_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Explicitly assimilate a completed flight cycle into the Particle Filter."""
        self.particle_filter.update(
            cycle_idx=cycle_idx,
            observed_soh_pct=observed_soh_pct,
            observed_resistance_ratio=observed_resistance_ratio,
        )
        self._last_pf_cycle = int(cycle_idx)
        return self.particle_filter.predict_rul(eol_soh_pct=self.eol_soh_pct)

    def _compute_health_score(
        self,
        soh_pct: float,
        dv_mv: float,
        dt_c: float,
        status: str,
    ) -> float:
        score = float(np.clip(soh_pct, 0.0, 100.0))
        score -= min(18.0, max(0.0, (dv_mv - 30.0) * 0.08))
        score -= min(15.0, max(0.0, (dt_c - 3.0) * 1.1))
        if status == "red":
            score = min(score, 49.0)
        elif status == "amber":
            score = min(score, 84.0)
        return round(float(np.clip(score, 0.0, 100.0)), 1)

    def step(self, frame: DAQFrame | dict[str, Any]) -> dict[str, Any]:
        """Run one full IVHM step on a DAQFrame (or raw dict) and return JSON-ready health_state."""
        t0 = time.perf_counter_ns()

        if isinstance(frame, dict):
            daq_frame = self._dict_adapter.normalize_record(frame)
            if daq_frame is None:
                raise ValueError("Input dict was rejected by DAQ quality gate.")
        else:
            daq_frame = frame

        self._step_idx += 1

        # 1. Feature Extraction
        t_feat0 = time.perf_counter_ns()
        feats = self.feature_extractor.step(daq_frame)
        t_feat1 = time.perf_counter_ns()

        # 2. 2RC-ECM + EKF SoC / SoP / Coulomb Drift
        t_ekf0 = time.perf_counter_ns()
        r_scales = [
            max(0.8, r / max(self.baseline_rdc_ohm, 1e-4))
            for r in feats.rdc_per_cell_ohm
        ]
        ekf_out = self.ekf_manager.step_pack(
            cell_voltages_v=daq_frame.cell_voltages_v,
            pack_current_a=daq_frame.pack_current_a,
            dt_s=daq_frame.dt_s,
            cell_temps_c=daq_frame.cell_temps_c,
            r_scale_per_cell=r_scales,
        )
        t_ekf1 = time.perf_counter_ns()

        # 3. Hybrid Physics-NN SoH
        t_soh0 = time.perf_counter_ns()
        soh_out = self.soh_predictor.step(
            cycle_idx=daq_frame.cycle_idx,
            cycle_hi_vector=feats.cycle_hi_vector,
            rdc_max_ohm=feats.rdc_max_ohm,
            bms_soh_pct=daq_frame.bms_soh_pct,
        )
        t_soh1 = time.perf_counter_ns()

        # 4. Particle Filter RUL (update and re-project only on cycle transitions or first frame)
        t_pf0 = time.perf_counter_ns()
        pf_updated = False
        if daq_frame.cycle_idx > self._last_pf_cycle:
            if self._step_idx == 1:
                reg = _regime_from_temp(daq_frame.ambient_temp_c)
                if reg != self.particle_filter.regime:
                    self.particle_filter.reset(regime=reg)
            soh_obs = (
                self._last_soh_out["soh_combined_pct"]
                if self._last_soh_out is not None
                else soh_out["soh_combined_pct"]
            )
            self.particle_filter.update(
                cycle_idx=daq_frame.cycle_idx,
                observed_soh_pct=float(soh_obs),
                observed_resistance_ratio=float(soh_out["rdc_ratio_vs_baseline"]),
            )
            self._last_pf_cycle = daq_frame.cycle_idx
            pf_updated = True
        self._last_soh_out = soh_out
        if pf_updated or self._last_rul_out is None:
            self._last_rul_out = self.particle_filter.predict_rul(eol_soh_pct=self.eol_soh_pct)
        rul_out = self._last_rul_out
        t_pf1 = time.perf_counter_ns()

        # 5. 3-Layer Anomaly & XAI Attribution
        t_ae0 = time.perf_counter_ns()
        anom_out = self.anomaly_xai.evaluate(
            frame=daq_frame,
            feats=feats,
            ekf_out=ekf_out,
            soh_out=soh_out,
            rul_out=rul_out,
        )
        t_ae1 = time.perf_counter_ns()

        t1 = time.perf_counter_ns()

        features_ms = (t_feat1 - t_feat0) / 1e6
        ekf_ms = (t_ekf1 - t_ekf0) / 1e6
        soh_ms = (t_soh1 - t_soh0) / 1e6
        rul_pf_ms = (t_pf1 - t_pf0) / 1e6
        anomaly_xai_ms = (t_ae1 - t_ae0) / 1e6
        total_ms = (t1 - t0) / 1e6

        if self.enable_profiling:
            self._step_latencies_ms.append(total_ms)
            self._stage_latencies_ms["features_ms"].append(features_ms)
            self._stage_latencies_ms["ekf_ms"].append(ekf_ms)
            self._stage_latencies_ms["soh_ms"].append(soh_ms)
            self._stage_latencies_ms["rul_pf_ms"].append(rul_pf_ms)
            self._stage_latencies_ms["anomaly_xai_ms"].append(anomaly_xai_ms)

        # Build per-cell diagnostics list
        n_cells = len(daq_frame.cell_voltages_v)
        n_temps = len(daq_frame.cell_temps_c)
        thr_cfg = self.cfg.get("thresholds", {})
        cells_payload: list[dict[str, Any]] = []
        for idx in range(n_cells):
            v_c = daq_frame.cell_voltages_v[idx]
            t_idx = min(n_temps - 1, int(idx * n_temps / max(n_cells, 1)))
            t_c = daq_frame.cell_temps_c[t_idx]
            bal_on = bool(daq_frame.bal_stat_mask & (1 << idx))
            if (
                v_c <= float(thr_cfg.get("cell_v_red_low_v", 2.85))
                or v_c >= float(thr_cfg.get("cell_v_red_high_v", 4.22))
                or t_c >= float(thr_cfg.get("temp_discharge_red_high_c", 60.0))
            ):
                c_status = "red"
            elif (
                v_c <= float(thr_cfg.get("cell_v_amber_low_v", 3.10))
                or v_c >= float(thr_cfg.get("cell_v_amber_high_v", 4.18))
                or t_c >= float(thr_cfg.get("temp_discharge_amber_high_c", 50.0))
                or bal_on
                or feats.rdc_growth_pct_per_cell[idx] >= float(thr_cfg.get("dcir_growth_amber_pct", 25.0))
            ):
                c_status = "amber"
            else:
                c_status = "green"

            cells_payload.append(
                {
                    "cell_id": f"C{idx + 1}",
                    "voltage_v": round(v_c, 4),
                    "delta_from_mean_mv": feats.cell_deltas_mv[idx],
                    "temp_c": round(t_c, 2),
                    "soc_ekf_pct": ekf_out["per_cell_soc_ekf_pct"][idx],
                    "soc_coulomb_pct": ekf_out["per_cell_soc_coulomb_pct"][idx],
                    "rdc_ohm": feats.rdc_per_cell_ohm[idx],
                    "rdc_growth_pct": feats.rdc_growth_pct_per_cell[idx],
                    "balancing": bal_on,
                    "bal_duty_cycle_pct": feats.bal_duty_cycle_pct[idx],
                    "status": c_status,
                }
            )

        health_score = self._compute_health_score(
            soh_pct=float(soh_out["soh_combined_pct"]),
            dv_mv=feats.dv_imbalance_mv,
            dt_c=feats.dt_pack_c,
            status=anom_out["status"],
        )

        return {
            "timestamp_s": daq_frame.timestamp_s,
            "cycle_idx": daq_frame.cycle_idx,
            "step_idx": self._step_idx,
            "go_nogo": anom_out["go_nogo"],
            "status": anom_out["status"],
            "health_score": health_score,
            "xai_summary": anom_out["xai_summary"],
            "fault_flags": anom_out["fault_flags"],
            "reasons_red": anom_out["reasons_red"],
            "reasons_amber": anom_out["reasons_amber"],
            "pack": {
                "pack_voltage_v": round(daq_frame.pack_voltage_v, 4),
                "load_voltage_v": round(daq_frame.load_voltage_v, 4) if daq_frame.load_voltage_v is not None else None,
                "vpack_vload_diff_v": feats.vpack_vload_diff_v,
                "pack_current_a": round(daq_frame.pack_current_a, 3),
                "soc_ekf_pct": ekf_out["pack_soc_ekf_pct"],
                "soc_coulomb_pct": ekf_out["pack_soc_coulomb_pct"],
                "coulomb_drift_pct": ekf_out["max_abs_coulomb_drift_pct"],
                "coulomb_drift_detected": ekf_out["coulomb_drift_detected"],
                "max_abs_innovation_v": ekf_out["max_abs_innovation_v"],
                "sop_discharge_kw": ekf_out["pack_sop_discharge_kw"],
                "sop_charge_kw": ekf_out["pack_sop_charge_kw"],
                "estimated_endurance_min": ekf_out["estimated_endurance_min"],
                "dv_imbalance_mv": feats.dv_imbalance_mv,
                "dt_pack_c": feats.dt_pack_c,
                "max_dt_dt_c_per_min": feats.max_dt_dt_c_per_min,
                "tfet_c": feats.tfet_c,
                "rdc_mean_ohm": feats.rdc_mean_ohm,
                "rdc_max_ohm": feats.rdc_max_ohm,
                "rdc_max_growth_pct": feats.rdc_max_growth_pct,
                "rdc_step_updated": feats.rdc_step_updated,
                "q_acc_ah": feats.q_acc_ah,
                "energy_wh": feats.energy_wh,
                "weakest_cell_id": feats.weakest_cell_id,
                "active_balancing_cells": feats.active_balancing_cells,
                "bal_stat_mask": daq_frame.bal_stat_mask,
                "fault_reg_mask": daq_frame.fault_reg_mask,
                "stale": daq_frame.stale,
                "stale_age_s": round(daq_frame.stale_age_s, 3),
                "qc_flags": daq_frame.qc_flags,
                "bms_soc_pct": daq_frame.bms_soc_pct,
            },
            "cells": cells_payload,
            "soh": soh_out,
            "rul": rul_out,
            "timing_ms": {
                "total_step_ms": round(total_ms, 4),
                "features_ms": round(features_ms, 4),
                "ekf_ms": round(ekf_ms, 4),
                "soh_ms": round(soh_ms, 4),
                "rul_pf_ms": round(rul_pf_ms, 4),
                "anomaly_xai_ms": round(anomaly_xai_ms, 4),
            },
        }

    def step_json(self, frame: DAQFrame | dict[str, Any]) -> str:
        """Convenience helper returning JSON-serialized health_state."""
        return json.dumps(self.step(frame))

    def get_latency_stats(self) -> dict[str, Any]:
        """Return aggregate per-step and per-stage latency statistics (ms)."""
        if not self._step_latencies_ms:
            return {"n_steps": 0}
        arr = np.asarray(self._step_latencies_ms, dtype=float)
        mean_ms = float(np.mean(arr))
        return {
            "n_steps": int(len(arr)),
            "mean_ms": round(mean_ms, 4),
            "median_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
            "min_ms": round(float(np.min(arr)), 4),
            "max_ms": round(float(np.max(arr)), 4),
            "throughput_hz": round(1000.0 / max(mean_ms, 1e-6), 1),
            "stages_mean_ms": {
                k: round(float(np.mean(v)), 4) for k, v in self._stage_latencies_ms.items() if v
            },
        }
