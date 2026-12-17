"""2RC-ECM Extended Kalman Filter (EKF) for SoC, SoP, and Coulomb Drift Cross-Check.

Provides:
- Temperature-interpolated 2RC-ECM lookup (0, 25, 45 degC) from ecm_params.json
- 3-state EKF [SoC, V1, V2] with Joseph-form covariance update
- Horizon-constrained State of Power (SoP) estimator (discharge & charge limits)
- Parallel open-loop Coulomb counter with drift cross-check & innovation diagnostics
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.config import load_config, resolve_path


@dataclass
class EKFStepResult:
    soc_ekf_pct: float
    soc_coulomb_pct: float
    coulomb_drift_pct: float
    coulomb_drift_detected: bool
    innovation_v: float
    v_pred_v: float
    sop_discharge_w: float
    sop_charge_w: float
    sop_max_discharge_a: float
    v1_v: float
    v2_v: float
    ekf_soc_std_pct: float


class TwoRCECM:
    """Temperature-interpolated 2RC Equivalent Circuit Model backed by ecm_params.json."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.soc_grid = np.asarray(params["soc_grid"], dtype=float)
        self.temp_bins = sorted(float(k) for k in params["temperature_tables"].keys())
        self.tables = {float(k): v for k, v in params["temperature_tables"].items()}
        self.nominal_capacity_ah = float(params.get("nominal_capacity_Ah", 2.0))

    @classmethod
    def from_json(cls, path: Path | None = None) -> "TwoRCECM":
        cfg = load_config()
        p = path or resolve_path(cfg.get("paths", {}).get("ecm_params_path", "artifacts/models/ecm_params.json"))
        with open(p, "r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def interpolate_params(self, temp_c: float) -> dict[str, Any]:
        """Linearly interpolate (R0, R1, C1, tau1, R2, C2, tau2, OCV) across calibrated temperature bins."""
        t = float(np.clip(temp_c, self.temp_bins[0], self.temp_bins[-1]))
        if t <= self.temp_bins[0]:
            tb = self.tables[self.temp_bins[0]]
            return {
                "R0_ohm": float(tb["R0_ohm"]),
                "R1_ohm": float(tb["R1_ohm"]),
                "C1_F": float(tb["C1_F"]),
                "tau1_s": float(tb["tau1_s"]),
                "R2_ohm": float(tb["R2_ohm"]),
                "C2_F": float(tb["C2_F"]),
                "tau2_s": float(tb["tau2_s"]),
                "ocv_table": np.asarray(tb["ocv_voltage_V"], dtype=float),
            }
        if t >= self.temp_bins[-1]:
            tb = self.tables[self.temp_bins[-1]]
            return {
                "R0_ohm": float(tb["R0_ohm"]),
                "R1_ohm": float(tb["R1_ohm"]),
                "C1_F": float(tb["C1_F"]),
                "tau1_s": float(tb["tau1_s"]),
                "R2_ohm": float(tb["R2_ohm"]),
                "C2_F": float(tb["C2_F"]),
                "tau2_s": float(tb["tau2_s"]),
                "ocv_table": np.asarray(tb["ocv_voltage_V"], dtype=float),
            }

        lo = max(b for b in self.temp_bins if b <= t)
        hi = min(b for b in self.temp_bins if b >= t)
        if lo == hi:
            tb = self.tables[lo]
            return {
                "R0_ohm": float(tb["R0_ohm"]),
                "R1_ohm": float(tb["R1_ohm"]),
                "C1_F": float(tb["C1_F"]),
                "tau1_s": float(tb["tau1_s"]),
                "R2_ohm": float(tb["R2_ohm"]),
                "C2_F": float(tb["C2_F"]),
                "tau2_s": float(tb["tau2_s"]),
                "ocv_table": np.asarray(tb["ocv_voltage_V"], dtype=float),
            }

        w = (t - lo) / (hi - lo)
        t_lo = self.tables[lo]
        t_hi = self.tables[hi]

        def lerp(key: str) -> float:
            return (1.0 - w) * float(t_lo[key]) + w * float(t_hi[key])

        r1 = lerp("R1_ohm")
        tau1 = lerp("tau1_s")
        r2 = lerp("R2_ohm")
        tau2 = lerp("tau2_s")
        ocv_tbl = (1.0 - w) * np.asarray(t_lo["ocv_voltage_V"], dtype=float) + w * np.asarray(
            t_hi["ocv_voltage_V"], dtype=float
        )
        return {
            "R0_ohm": lerp("R0_ohm"),
            "R1_ohm": r1,
            "C1_F": tau1 / max(r1, 1e-6),
            "tau1_s": tau1,
            "R2_ohm": r2,
            "C2_F": tau2 / max(r2, 1e-6),
            "tau2_s": tau2,
            "ocv_table": ocv_tbl,
        }

    def ocv(self, soc: float, temp_c: float) -> float:
        p = self.interpolate_params(temp_c)
        return float(np.interp(np.clip(soc, 0.0, 1.0), self.soc_grid, p["ocv_table"]))

    def docv_dsoc(self, soc: float, temp_c: float) -> float:
        p = self.interpolate_params(temp_c)
        s = float(np.clip(soc, 0.02, 0.98))
        dz = 0.015
        v_hi = float(np.interp(min(1.0, s + dz), self.soc_grid, p["ocv_table"]))
        v_lo = float(np.interp(max(0.0, s - dz), self.soc_grid, p["ocv_table"]))
        return max((v_hi - v_lo) / (2.0 * dz), 0.05)

    def invert_ocv(self, ocv_v: float, temp_c: float) -> float:
        p = self.interpolate_params(temp_c)
        return float(np.clip(np.interp(ocv_v, p["ocv_table"], self.soc_grid), 0.01, 1.0))

    def estimate_sop(
        self,
        soc: float,
        v1: float,
        v2: float,
        temp_c: float,
        q_eff_ah: float = 1.85,
        pulse_duration_s: float = 10.0,
        v_min: float = 2.7,
        v_max: float = 4.2,
        i_max_cell_a: float = 6.0,
        r_scale: float = 1.0,
        soc_min: float = 0.05,
        soc_max: float = 0.98,
    ) -> dict[str, float]:
        """Estimate continuous State of Power (SoP) over a pulse horizon via 2RC-ECM constraints."""
        p = self.interpolate_params(temp_c)
        r0 = p["R0_ohm"] * r_scale
        r1 = p["R1_ohm"] * r_scale
        r2 = p["R2_ohm"] * r_scale
        a1 = float(np.exp(-pulse_duration_s / max(p["tau1_s"], 0.1)))
        a2 = float(np.exp(-pulse_duration_s / max(p["tau2_s"], 0.5)))

        ocv_now = self.ocv(soc, temp_c)
        docv = self.docv_dsoc(soc, temp_c)
        r_eff = r0 + r1 * (1.0 - a1) + r2 * (1.0 - a2) + docv * (pulse_duration_s / (3600.0 * max(q_eff_ah, 0.2)))

        # Discharge peak current limited by voltage floor, SoC floor, and cell rating
        v_headroom_dis = ocv_now - a1 * v1 - a2 * v2 - v_min
        i_volt_dis = max(v_headroom_dis / max(r_eff, 1e-4), 0.0)
        i_soc_dis = max(3600.0 * q_eff_ah * max(soc - soc_min, 0.0) / max(pulse_duration_s, 0.1), 0.0)
        i_dis_max = float(min(i_max_cell_a, i_volt_dis, i_soc_dis))
        v_dis_end = max(v_min, ocv_now - a1 * v1 - a2 * v2 - i_dis_max * r_eff)
        sop_dis_w = float(max(0.0, v_dis_end * i_dis_max))

        # Charge peak current (regenerative/fast-charge) limited by v_max and soc_max
        v_headroom_chg = v_max - (ocv_now - a1 * v1 - a2 * v2)
        i_volt_chg = max(v_headroom_chg / max(r_eff, 1e-4), 0.0)
        i_soc_chg = max(3600.0 * q_eff_ah * max(soc_max - soc, 0.0) / max(pulse_duration_s, 0.1), 0.0)
        i_chg_max = float(min(i_max_cell_a, i_volt_chg, i_soc_chg))
        v_chg_end = min(v_max, ocv_now - a1 * v1 - a2 * v2 + i_chg_max * r_eff)
        sop_chg_w = float(max(0.0, v_chg_end * i_chg_max))

        return {
            "sop_discharge_w": round(sop_dis_w, 3),
            "sop_charge_w": round(sop_chg_w, 3),
            "sop_max_discharge_a": round(i_dis_max, 3),
            "sop_max_charge_a": round(i_chg_max, 3),
            "r_eff_ohm": round(r_eff, 5),
        }


class EKFSoCEstimator:
    """3-State Extended Kalman Filter [SoC, V1, V2] with Coulomb Drift Cross-Check."""

    def __init__(
        self,
        ecm: TwoRCECM | None = None,
        q_eff_ah: float = 1.85,
        r_scale: float = 1.0,
        coulomb_eta: float = 0.998,
        process_noise_diag: tuple[float, float, float] = (2e-7, 4e-5, 2e-5),
        meas_noise_var: float = 2.5e-3,
    ) -> None:
        self.ecm = ecm or TwoRCECM.from_json()
        self.q_eff_ah = float(q_eff_ah)
        self.r_scale = float(r_scale)
        self.coulomb_eta = float(coulomb_eta)
        self.Q = np.diag(np.asarray(process_noise_diag, dtype=float))
        self.R = float(meas_noise_var)

        self.x = np.array([1.0, 0.0, 0.0], dtype=float)  # [soc, v1, v2]
        self.P = np.diag([4e-3, 1e-4, 1e-4]).astype(float)
        self.soc_coulomb = 1.0
        self._I3 = np.eye(3, dtype=float)
        self._F = np.eye(3, dtype=float)

    def reset(
        self,
        initial_voltage_v: float,
        temp_c: float,
        initial_i_dis_a: float = 0.0,
        initial_soc: float | None = None,
        coulomb_init_soc: float | None = None,
    ) -> None:
        p = self.ecm.interpolate_params(temp_c)
        if initial_soc is None:
            ocv_est = float(initial_voltage_v) + float(initial_i_dis_a) * p["R0_ohm"] * self.r_scale
            soc0 = self.ecm.invert_ocv(ocv_est, temp_c)
            if ocv_est >= 4.15:
                soc0 = max(soc0, 0.985)
        else:
            soc0 = float(np.clip(initial_soc, 0.0, 1.0))

        self.x = np.array([soc0, 0.0, 0.0], dtype=float)
        self.P = np.diag([2.5e-3, 1e-4, 1e-4]).astype(float)
        self.soc_coulomb = float(np.clip(coulomb_init_soc if coulomb_init_soc is not None else soc0, 0.0, 1.0))

    def step(
        self,
        voltage_v: float,
        i_dis_a: float,
        dt_s: float,
        temp_c: float,
        coulomb_drift_threshold_pct: float = 12.0,
        i_max_cell_a: float = 6.0,
    ) -> EKFStepResult:
        """Advance EKF and parallel Coulomb counter by dt_s seconds."""
        dt = max(float(dt_s), 1e-3)
        p = self.ecm.interpolate_params(temp_c)
        r0 = p["R0_ohm"] * self.r_scale
        r1 = p["R1_ohm"] * self.r_scale
        r2 = p["R2_ohm"] * self.r_scale
        a1 = float(np.exp(-dt / max(p["tau1_s"], 0.1)))
        a2 = float(np.exp(-dt / max(p["tau2_s"], 0.5)))

        # 1. Parallel open-loop Coulomb counting
        dsoc_cc = (self.coulomb_eta * float(i_dis_a) * dt) / (3600.0 * max(self.q_eff_ah, 0.2))
        self.soc_coulomb = float(np.clip(self.soc_coulomb - dsoc_cc, 0.0, 1.0))

        # 2. EKF Time Update (Predict)
        soc_prev, v1_prev, v2_prev = self.x
        soc_pred = float(np.clip(soc_prev - dsoc_cc, 0.0, 1.0))
        v1_pred = a1 * v1_prev + r1 * (1.0 - a1) * float(i_dis_a)
        v2_pred = a2 * v2_prev + r2 * (1.0 - a2) * float(i_dis_a)
        x_pred = np.array([soc_pred, v1_pred, v2_pred], dtype=float)

        F = self._F
        F[1, 1] = a1
        F[2, 2] = a2
        P_pred = F @ self.P @ F.T + self.Q

        # 3. EKF Measurement Update (Joseph stabilized form)
        v_model = self.ecm.ocv(soc_pred, temp_c) - float(i_dis_a) * r0 - v1_pred - v2_pred
        innov = float(voltage_v) - v_model
        docv = self.ecm.docv_dsoc(soc_pred, temp_c)
        H = np.array([[docv, -1.0, -1.0]], dtype=float)

        S = float((H @ P_pred @ H.T)[0, 0] + self.R)
        K = (P_pred @ H.T) / max(S, 1e-9)
        x_upd = x_pred + (K[:, 0] * innov)
        x_upd[0] = float(np.clip(x_upd[0], 0.0, 1.0))
        IKH = self._I3 - K @ H
        self.P = IKH @ P_pred @ IKH.T + (K @ K.T) * self.R
        self.x = x_upd

        soc_ekf_pct = float(self.x[0] * 100.0)
        soc_cc_pct = float(self.soc_coulomb * 100.0)
        drift_pct = soc_ekf_pct - soc_cc_pct
        drift_detected = bool(abs(drift_pct) >= float(coulomb_drift_threshold_pct))

        sop = self.ecm.estimate_sop(
            soc=float(self.x[0]),
            v1=float(self.x[1]),
            v2=float(self.x[2]),
            temp_c=temp_c,
            q_eff_ah=self.q_eff_ah,
            r_scale=self.r_scale,
            i_max_cell_a=i_max_cell_a,
        )

        return EKFStepResult(
            soc_ekf_pct=round(soc_ekf_pct, 3),
            soc_coulomb_pct=round(soc_cc_pct, 3),
            coulomb_drift_pct=round(drift_pct, 3),
            coulomb_drift_detected=drift_detected,
            innovation_v=round(innov, 4),
            v_pred_v=round(v_model, 4),
            sop_discharge_w=sop["sop_discharge_w"],
            sop_charge_w=sop["sop_charge_w"],
            sop_max_discharge_a=sop["sop_max_discharge_a"],
            v1_v=round(float(self.x[1]), 4),
            v2_v=round(float(self.x[2]), 4),
            ekf_soc_std_pct=round(float(np.sqrt(max(self.P[0, 0], 0.0)) * 100.0), 3),
        )

    def run_trajectory(
        self,
        t_s: np.ndarray,
        voltage_v: np.ndarray,
        current_a: np.ndarray,
        temp_c: np.ndarray | float,
        discharge_negative: bool = True,
        initial_soc: float | None = None,
        coulomb_init_soc: float | None = None,
        coulomb_drift_threshold_pct: float = 12.0,
    ) -> list[EKFStepResult]:
        """Run EKF + Coulomb drift cross-check across an entire discharge trajectory."""
        n = len(t_s)
        temps = np.full(n, float(temp_c), dtype=float) if np.isscalar(temp_c) else np.asarray(temp_c, dtype=float)
        i_raw = np.asarray(current_a, dtype=float)
        i_dis = -i_raw if discharge_negative else i_raw

        self.reset(
            initial_voltage_v=float(voltage_v[0]),
            temp_c=float(temps[0]),
            initial_i_dis_a=float(i_dis[0]),
            initial_soc=initial_soc,
            coulomb_init_soc=coulomb_init_soc,
        )

        results: list[EKFStepResult] = []
        for k in range(n):
            dt = float(t_s[k] - t_s[k - 1]) if k > 0 else 1.0
            results.append(
                self.step(
                    voltage_v=float(voltage_v[k]),
                    i_dis_a=float(i_dis[k]),
                    dt_s=dt,
                    temp_c=float(temps[k]),
                    coulomb_drift_threshold_pct=coulomb_drift_threshold_pct,
                )
            )
        return results
