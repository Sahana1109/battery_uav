"""2-Layer Physics & Engineering Rule Anomaly Detector for UAV IVHM.

Combines:
  1. Section 5 engineering rule thresholds (Electrical, Impedance, Thermal, Balancing, DAQ)
  2. 2RC-ECM voltage innovation residual checks
"""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_battery_ivhm.daq_reader import DAQFrame, decode_fault_reg
from uav_battery_ivhm.feature_extractor import ExtractedFeatures


class AnomalyXAIProcessor:
    """2-layer physics & rule fault detector for real-time UAV IVHM."""

    def __init__(
        self,
        cfg: dict[str, Any],
    ) -> None:
        self.cfg = cfg
        self.pack_cfg = cfg.get("pack", {})
        self.thresholds = cfg.get("thresholds", {})
        self.models_cfg = cfg.get("models", {})
        self._overcurrent_duration_s: float = 0.0

    def reset(self) -> None:
        self._overcurrent_duration_s = 0.0

    def evaluate(
        self,
        frame: DAQFrame,
        feats: ExtractedFeatures,
        ekf_out: dict[str, Any],
        soh_out: dict[str, Any],
        rul_out: dict[str, Any],
    ) -> dict[str, Any]:
        thr = self.thresholds
        reasons_red: list[str] = []
        reasons_amber: list[str] = []
        flags: list[str] = []

        # --- Layer 1: Section 5 Rule Thresholds ---
        # 5.1 Cell Voltage & Imbalance
        if feats.v_max_v >= float(thr.get("cell_v_red_high_v", 4.22)):
            flags.append("COV_RED")
            reasons_red.append(f"Cell overvoltage Vmax={feats.v_max_v:.3f} V (>= {thr.get('cell_v_red_high_v', 4.22)} V)")
        elif feats.v_max_v >= float(thr.get("cell_v_amber_high_v", 4.18)):
            flags.append("COV_AMBER")
            reasons_amber.append(f"Cell high voltage Vmax={feats.v_max_v:.3f} V")

        if feats.v_min_v <= float(thr.get("cell_v_red_low_v", 2.85)):
            flags.append("CUV_RED")
            reasons_red.append(f"{feats.weakest_cell_id} undervoltage Vmin={feats.v_min_v:.3f} V (<= {thr.get('cell_v_red_low_v', 2.85)} V)")
        elif feats.v_min_v <= float(thr.get("cell_v_amber_low_v", 3.10)):
            flags.append("CUV_AMBER")
            reasons_amber.append(f"{feats.weakest_cell_id} low voltage sag Vmin={feats.v_min_v:.3f} V")

        dv_amber_lim = float(
            thr.get("imbalance_rest_amber_mv", 50.0)
            if feats.is_resting
            else thr.get("imbalance_load_amber_mv", 120.0)
        )
        if feats.dv_imbalance_mv >= float(thr.get("imbalance_red_mv", 200.0)):
            flags.append("DV_RED")
            reasons_red.append(f"Critical cell imbalance dV={feats.dv_imbalance_mv:.1f} mV (weakest {feats.weakest_cell_id})")
        elif feats.dv_imbalance_mv >= dv_amber_lim:
            flags.append("DV_AMBER")
            reasons_amber.append(f"Cell imbalance dV={feats.dv_imbalance_mv:.1f} mV ({'rest' if feats.is_resting else 'load'} limit {dv_amber_lim:.0f} mV)")
        elif feats.dv_jump_mv >= float(thr.get("imbalance_jump_amber_mv", 20.0)):
            flags.append("DV_JUMP_AMBER")
            reasons_amber.append(f"Sudden imbalance jump +{feats.dv_jump_mv:.1f} mV")

        if feats.vpack_vload_diff_v >= float(thr.get("vpack_vload_red_v", 0.80)):
            flags.append("VLOAD_DROP_RED")
            reasons_red.append(f"|Vpack - Vload|={feats.vpack_vload_diff_v:.2f} V (harness/FET fault)")
        elif feats.vpack_vload_diff_v >= float(thr.get("vpack_vload_amber_v", 0.25)):
            flags.append("VLOAD_DROP_AMBER")
            reasons_amber.append(f"|Vpack - Vload|={feats.vpack_vload_diff_v:.2f} V contact drop")

        # 5.2 Current & Derived DCIR
        i_cont = float(self.pack_cfg.get("continuous_current_a", 10.0))
        i_pct = (abs(frame.pack_current_a) / max(i_cont, 1e-3)) * 100.0
        if i_pct >= float(thr.get("current_amber_pct_of_continuous", 85.0)):
            self._overcurrent_duration_s += frame.dt_s
        else:
            self._overcurrent_duration_s = 0.0

        if i_pct >= float(thr.get("current_red_pct_of_continuous", 100.0)):
            flags.append("OCD_RED")
            reasons_red.append(f"Overcurrent Ipack={frame.pack_current_a:.1f} A ({i_pct:.0f}% of rating)")
        elif self._overcurrent_duration_s >= float(thr.get("current_amber_duration_s", 10.0)):
            flags.append("OCD_AMBER")
            reasons_amber.append(f"Sustained high current {frame.pack_current_a:.1f} A for {self._overcurrent_duration_s:.1f} s")

        if feats.rdc_max_growth_pct >= float(thr.get("dcir_growth_red_pct", 60.0)):
            flags.append("DCIR_RED")
            max_r_idx = int(np.argmax(feats.rdc_growth_pct_per_cell)) + 1
            reasons_red.append(f"Cell C{max_r_idx} DCIR +{feats.rdc_max_growth_pct:.1f}% above baseline")
        elif feats.rdc_max_growth_pct >= float(thr.get("dcir_growth_amber_pct", 25.0)):
            flags.append("DCIR_AMBER")
            max_r_idx = int(np.argmax(feats.rdc_growth_pct_per_cell)) + 1
            reasons_amber.append(f"Cell C{max_r_idx} Rdc +{feats.rdc_max_growth_pct:.1f}% above baseline")

        # 5.2 Coulomb Drift Cross-Check
        drift_abs = float(ekf_out.get("max_abs_coulomb_drift_pct", 0.0))
        if drift_abs >= float(self.models_cfg.get("ekf_coulomb_drift_red_pct", 15.0)):
            flags.append("COULOMB_DRIFT_RED")
            reasons_red.append(f"Coulomb vs EKF SoC divergence {drift_abs:.1f}% (current sensor drift)")
        elif drift_abs >= float(self.models_cfg.get("ekf_coulomb_drift_amber_pct", 12.0)):
            flags.append("COULOMB_DRIFT_AMBER")
            reasons_amber.append(f"Coulomb vs EKF SoC drift {drift_abs:.1f}%")

        # 5.3 Thermal Thresholds
        if feats.is_charging:
            t_hi_amb = float(thr.get("temp_charge_amber_high_c", 45.0))
            t_hi_red = float(thr.get("temp_charge_red_high_c", 50.0))
            t_lo_amb = float(thr.get("temp_charge_amber_low_c", 5.0))
            t_lo_red = float(thr.get("temp_charge_red_low_c", 0.0))
        else:
            t_hi_amb = float(thr.get("temp_discharge_amber_high_c", 50.0))
            t_hi_red = float(thr.get("temp_discharge_red_high_c", 60.0))
            t_lo_amb = float(thr.get("temp_discharge_amber_low_c", 0.0))
            t_lo_red = float(thr.get("temp_discharge_red_low_c", -10.0))

        if feats.t_max_c >= t_hi_red:
            flags.append("OTD_RED")
            reasons_red.append(f"Cell overtemperature Tmax={feats.t_max_c:.1f} °C")
        elif feats.t_max_c >= t_hi_amb:
            flags.append("OTD_AMBER")
            reasons_amber.append(f"Elevated cell temp Tmax={feats.t_max_c:.1f} °C")

        if feats.t_min_c <= t_lo_red:
            flags.append("UTD_RED")
            reasons_red.append(f"Critical low temp Tmin={feats.t_min_c:.1f} °C")
        elif feats.t_min_c <= t_lo_amb:
            flags.append("UTD_AMBER")
            reasons_amber.append(f"Low cell temp Tmin={feats.t_min_c:.1f} °C")

        if feats.dt_pack_c >= float(thr.get("dt_pack_red_c", 12.0)) or feats.max_dt_dt_c_per_min >= float(thr.get("dt_rate_red_c_per_min", 2.5)):
            flags.append("DT_RED")
            reasons_red.append(f"Thermal gradient dT={feats.dt_pack_c:.1f} °C (dT/dt={feats.max_dt_dt_c_per_min:.2f} °C/min)")
        elif feats.dt_pack_c >= float(thr.get("dt_pack_amber_c", 5.0)):
            flags.append("DT_AMBER")
            reasons_amber.append(f"Pack thermal spread dT={feats.dt_pack_c:.1f} °C (localized hotspot)")

        if feats.tfet_c >= float(thr.get("tfet_red_c", 85.0)):
            flags.append("TFET_RED")
            reasons_red.append(f"MOSFET/PCB thermal overload Tfet={feats.tfet_c:.1f} °C")
        elif feats.tfet_c >= float(thr.get("tfet_amber_c", 65.0)) or feats.tfet_above_cell_c >= float(thr.get("tfet_above_cell_amber_c", 15.0)):
            flags.append("TFET_AMBER")
            reasons_amber.append(f"Elevated FET temp Tfet={feats.tfet_c:.1f} °C (+{feats.tfet_above_cell_c:.1f} °C over cells)")

        # 5.4 SoC, SoH, RUL, Balancing, FAULT_REG, DAQ Staleness
        pack_soc = float(ekf_out.get("pack_soc_ekf_pct", 100.0))
        if pack_soc <= float(thr.get("soc_red_pct", 15.0)):
            flags.append("SOC_RED")
            reasons_red.append(f"Critical low SoC={pack_soc:.1f}% (landing reserve)")
        elif pack_soc <= float(thr.get("soc_amber_pct", 25.0)):
            flags.append("SOC_AMBER")
            reasons_amber.append(f"Low SoC={pack_soc:.1f}% (RTH margin)")

        soh_val = float(soh_out.get("soh_combined_pct", 100.0))
        if soh_val <= float(thr.get("soh_red_pct", 70.0)):
            flags.append("SOH_RED")
            reasons_red.append(f"Pack SoH={soh_val:.1f}% below retirement floor")
        elif soh_val <= float(thr.get("soh_amber_pct", 80.0)):
            flags.append("SOH_AMBER")
            reasons_amber.append(f"Pack SoH={soh_val:.1f}% approaching EoL")

        rul_med = float(rul_out.get("rul_median_cycles", 100.0))
        if rul_med <= float(thr.get("rul_red_cycles", 15.0)):
            flags.append("RUL_RED")
            reasons_red.append(f"Critical low RUL={rul_med:.1f} cycles remaining")
        elif rul_med <= float(thr.get("rul_amber_cycles", 30.0)):
            flags.append("RUL_AMBER")
            reasons_amber.append(f"Low RUL={rul_med:.1f} cycles remaining")

        max_bal_excess = max(feats.bal_excess_pct) if feats.bal_excess_pct else 0.0
        if max_bal_excess >= float(thr.get("bal_duty_excess_amber_pct", 30.0)):
            bal_cell = f"C{int(np.argmax(feats.bal_excess_pct)) + 1}"
            flags.append("BAL_CHRONIC_AMBER")
            reasons_amber.append(f"Chronic balancing on {bal_cell} (+{max_bal_excess:.1f}% duty vs pack avg)")

        hw_faults = decode_fault_reg(frame.fault_reg_mask)
        for hf in hw_faults:
            flags.append(f"HW_{hf}")
            reasons_red.append(f"Hardware protection fault flag active: {hf}")

        if "DAQ_TIMEOUT" in frame.qc_flags:
            flags.append("DAQ_TIMEOUT_RED")
            reasons_red.append(f"DAQ stream timeout ({frame.stale_age_s:.2f} s)")
        elif frame.stale or "DAQ_STALE" in frame.qc_flags:
            flags.append("DAQ_STALE_AMBER")
            reasons_amber.append(f"Stale DAQ frame ({frame.stale_age_s:.2f} s)")

        # --- Layer 2: ECM Voltage Innovation Residual ---
        max_innov = float(ekf_out.get("max_abs_innovation_v", 0.0))
        if max_innov >= float(self.models_cfg.get("ekf_innovation_red_v", 0.25)):
            flags.append("ECM_RESIDUAL_RED")
            reasons_red.append(f"ECM voltage residual {max_innov:.3f} V exceeds hard bound")
        elif max_innov >= float(self.models_cfg.get("ekf_innovation_amber_v", 0.12)):
            flags.append("ECM_RESIDUAL_AMBER")
            reasons_amber.append(f"Elevated ECM voltage residual {max_innov:.3f} V")

        # Final Go/No-Go Severity
        if reasons_red:
            status = "red"
            go_nogo = "NO-GO"
            primary_reason = reasons_red[0]
        elif reasons_amber:
            status = "amber"
            go_nogo = "ADVISORY"
            primary_reason = reasons_amber[0]
        else:
            status = "green"
            go_nogo = "GO"
            primary_reason = "All electrical, thermal, impedance, and physics checks nominal."

        xai_summary = f"{go_nogo}: {primary_reason}"
        if len(reasons_red) + len(reasons_amber) > 1:
            extra = (reasons_red + reasons_amber)[1:3]
            xai_summary += " | Also: " + "; ".join(extra)

        return {
            "status": status,
            "go_nogo": go_nogo,
            "fault_flags": flags,
            "reasons_red": reasons_red,
            "reasons_amber": reasons_amber,
            "xai_summary": xai_summary,
        }
