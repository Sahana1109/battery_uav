"""Comprehensive pytest suite for 2RC-ECM, EKF SoC/SoP, Coulomb drift, Hybrid SoH NN,
SHAP Explainability & Additivity, Particle Filter RUL, 4 synthetic faults, and API endpoints.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from backend.main import app
from src.evaluation.explainability import (
    explain_hybrid_soh_nn,
    explain_isolation_forest_anomaly,
    explain_single_prediction,
)
from src.models.anomaly_model import detect_anomalies
from src.models.model_registry import ModelRegistry
from src.models.pack_twin import PackDigitalTwin
from src.models.particle_filter_rul import ParticleFilterRUL
from src.models.soh_hybrid_nn import HYBRID_HI_FEATURES, predict_hybrid_soh_sequence
from src.physics.ekf_estimator import EKFSoCEstimator, TwoRCECM
from src.utils.config import load_config, resolve_path
from tests.fault_injector import (
    SYNTHETIC_FAULTS,
    inject_coulomb_drift,
    inject_fault_into_pack,
)


def test_ecm_params_artifact_and_temperature_physics() -> None:
    cfg = load_config()
    ecm_path = resolve_path(cfg["paths"]["ecm_params_path"])
    assert ecm_path.exists(), f"Missing {ecm_path}"

    with open(ecm_path, "r", encoding="utf-8") as fh:
        ecm_json = json.load(fh)

    tables = ecm_json["temperature_tables"]
    for temp_key in ("0", "25", "45"):
        assert temp_key in tables
        tb = tables[temp_key]
        for param in ("R0_ohm", "R1_ohm", "C1_F", "R2_ohm", "C2_F"):
            assert tb[param] > 0.0
        ocv = np.asarray(tb["ocv_voltage_V"], dtype=float)
        assert len(ocv) == 21
        assert np.all(np.diff(ocv) >= 0.0)
        assert 3.0 <= ocv[0] <= 3.55
        assert 4.0 <= ocv[-1] <= 4.25

    # Physical temperature scaling: internal ohmic resistance increases at cold temperatures
    assert tables["0"]["R0_ohm"] > tables["25"]["R0_ohm"] > tables["45"]["R0_ohm"]
    val = ecm_json["held_out_test_validation"]
    assert val["25"]["test_voltage_rmse_mV"] < 150.0
    assert val["45"]["test_voltage_rmse_mV"] < 150.0


def test_ekf_soc_sop_and_coulomb_drift() -> None:
    cfg = load_config()
    ts = pd.read_parquet(resolve_path(cfg["paths"]["processed_dir"]) / "nasa_discharge_timeseries.parquet")
    sub = ts[(ts["battery_id"] == "B0028") & (ts["cycle_idx"] == 2)].sort_values("Time").reset_index(drop=True)

    ecm = TwoRCECM.from_json()
    ekf = EKFSoCEstimator(ecm=ecm, q_eff_ah=float(sub["cycle_capacity_Ah"].iloc[0]))
    steps = ekf.run_trajectory(
        t_s=sub["Time"].to_numpy(dtype=float),
        voltage_v=sub["Voltage_measured"].to_numpy(dtype=float),
        current_a=sub["Current_measured"].to_numpy(dtype=float),
        temp_c=sub["Temperature_measured"].to_numpy(dtype=float),
        discharge_negative=True,
        initial_soc=1.0,
    )
    mean_innov_mv = float(np.mean([abs(s.innovation_v) for s in steps]) * 1000.0)
    assert mean_innov_mv < 60.0
    assert steps[len(steps) // 2].sop_discharge_w > 5.0
    assert steps[-1].soc_ekf_pct < 25.0

    # Inject current bias -> Coulomb drift must trigger
    drifted_df = inject_coulomb_drift(sub, bias_a=0.65, start_frac=0.10)
    ekf_fault = EKFSoCEstimator(ecm=ecm, q_eff_ah=float(sub["cycle_capacity_Ah"].iloc[0]))
    fault_steps = ekf_fault.run_trajectory(
        t_s=drifted_df["Time"].to_numpy(dtype=float),
        voltage_v=drifted_df["Voltage_measured"].to_numpy(dtype=float),
        current_a=drifted_df["Current_measured"].to_numpy(dtype=float),
        temp_c=drifted_df["Temperature_measured"].to_numpy(dtype=float),
        discharge_negative=True,
        initial_soc=1.0,
        coulomb_drift_threshold_pct=3.5,
    )
    assert any(s.coulomb_drift_detected for s in fault_steps)
    assert max(abs(s.coulomb_drift_pct) for s in fault_steps) >= 3.5


def test_hybrid_soh_nn_checkpoint_and_loco_cv() -> None:
    cfg = load_config()
    pt_path = resolve_path(cfg["paths"]["soh_hybrid_nn_path"])
    assert pt_path.exists(), f"Missing {pt_path}"

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    for req_hi in ("rdc_ohm", "cc_charge_duration_s", "voltage_drop_slope_V_per_s", "temp_rise_degC"):
        assert req_hi in ckpt["feature_cols"]
    assert ckpt["loco_cv_metrics"]["n_dev_cells"] >= 18
    assert ckpt["held_out_test_metrics"]["test_mae_pct"] < 6.5
    assert ckpt["held_out_test_metrics"]["test_r2"] > 0.55

    hi_df = pd.read_parquet(resolve_path(cfg["paths"]["processed_dir"]) / "nasa_hybrid_hi_dataset.parquet")
    b0007_seq = hi_df[(hi_df["battery_id"] == "B0007") & (hi_df["cycle_idx"] <= 20)].sort_values("cycle_idx")
    pred_soh = predict_hybrid_soh_sequence(b0007_seq[HYBRID_HI_FEATURES], checkpoint_path=pt_path)
    true_soh = float(b0007_seq.iloc[-1]["soh_initial_pct"])
    assert abs(pred_soh - true_soh) < 10.0


def test_shap_additivity_and_anomaly_preservation() -> None:
    cfg = load_config()
    proc = resolve_path(cfg["paths"]["processed_dir"])
    cycles = pd.read_parquet(proc / "nasa_cycle_features.parquet")
    ts_feat = pd.read_parquet(proc / "nasa_ts_forecast_features.parquet")
    hi_df = pd.read_parquet(proc / "nasa_hybrid_hi_dataset.parquet")

    cyc_row = cycles[(cycles["battery_id"] == "B0007") & cycles["is_clean_cycle"]].iloc[-1].to_dict()
    cyc_row["horizon_cycles"] = 10
    ts_row = ts_feat[ts_feat["battery_id"] == "B0007"].iloc[100].to_dict()

    reg = ModelRegistry()
    for key, row_in in [
        ("soh", cyc_row),
        ("capacity", cyc_row),
        ("rul", cyc_row),
        ("voltage", ts_row),
        ("current", ts_row),
        ("power", ts_row),
        ("energy", ts_row),
        ("temperature", ts_row),
    ]:
        art = reg.load(key)
        res = explain_single_prediction(art, row_in, top_k=6)
        assert res["additivity_diff"] < 1e-3, f"Additivity failed for {key}: {res}"
        assert len(res["all_factors"]) == len(art["feature_cols"])

    # IsolationForest anomaly preservation + SHAP KernelExplainer additivity
    anom_art = reg.load("anomaly")
    anom_out = detect_anomalies(cyc_row, anom_art)
    assert "statistical_anomaly_score" in anom_out
    anom_shap = explain_isolation_forest_anomaly(anom_art, cyc_row, top_k=8)
    assert anom_shap["additivity_diff"] < 1e-4

    # Verify deterministic thermal fault still triggers non-autoencoder anomaly pipeline
    hot_row = dict(cyc_row, max_temp_degC=62.0)
    hot_out = detect_anomalies(hot_row, anom_art)
    assert hot_out["overall_category"] == "Confirmed Engineering Fault"

    # HybridSoHTCN GradientExplainer SHAP
    b0007_seq = hi_df[(hi_df["battery_id"] == "B0007") & (hi_df["cycle_idx"] <= 20)].sort_values("cycle_idx")
    nn_shap = explain_hybrid_soh_nn(b0007_seq[HYBRID_HI_FEATURES])
    assert len(nn_shap["top_factors"]) > 0
    assert nn_shap["additivity_diff"] < 2.0


def test_particle_filter_rul_800_particles() -> None:
    cfg = load_config()
    pf_path = resolve_path(cfg["paths"]["particle_filter_path"])
    assert pf_path.exists(), f"Missing {pf_path}"

    cycles = pd.read_parquet(resolve_path(cfg["paths"]["processed_dir"]) / "nasa_cycle_features.parquet")
    b0018 = cycles[(cycles["battery_id"] == "B0018") & cycles["is_clean_cycle"] & (cycles["soh_initial_pct"] > 80.0)].sort_values("cycle_idx")

    pf = ParticleFilterRUL.from_json(regime="room", n_particles=800, seed=42, path=pf_path)
    first_re = float(b0018["last_Re_Ohm"].dropna().iloc[0])
    for row in b0018.iloc[:35].itertuples(index=False):
        r_ratio = float(row.last_Re_Ohm) / first_re if pd.notna(row.last_Re_Ohm) else None
        pf.update(int(row.cycle_idx), float(row.soh_initial_pct), observed_resistance_ratio=r_ratio)

    proj = pf.predict_rul(eol_soh_pct=80.0)
    assert 500 <= proj["n_particles"] <= 1000
    assert proj["eol_threshold_pct"] == 80.0
    assert proj["rul_lower_p05_cycles"] <= proj["rul_median_cycles"] <= proj["rul_upper_p95_cycles"]
    assert proj["rul_median_cycles"] > 0.0


def test_fault_injector_all_4_synthetic_faults() -> None:
    assert len(SYNTHETIC_FAULTS) == 4
    cfg = load_config()
    proc = resolve_path(cfg["paths"]["processed_dir"])
    cycles = pd.read_parquet(proc / "nasa_cycle_features.parquet")
    ts = pd.read_parquet(proc / "nasa_discharge_timeseries.parquet")

    pack_map = {"C1": "B0005", "C2": "B0006", "C3": "B0007", "C4": "B0018"}
    ts_map = {}
    cyc_map = {}
    for cid, bid in pack_map.items():
        cyc_map[cid] = cycles[(cycles["battery_id"] == bid) & cycles["is_clean_cycle"] & (cycles["cycle_idx"] <= 20)].sort_values("cycle_idx")
        ts_map[cid] = ts[(ts["battery_id"] == bid) & (ts["cycle_idx"] == 10)].sort_values("Time")

    twin = PackDigitalTwin()
    nominal = twin.evaluate_pack(ts_map, cyc_map, n_particles=600)
    assert nominal["pack_shap_attribution"]["available"] is True
    assert nominal["coulomb_drift_cells"] == []

    # Fault 1: Coulomb drift
    ts_f1, cyc_f1, _ = inject_fault_into_pack(ts_map, cyc_map, "coulomb_drift", target_cell="C4")
    res_f1 = twin.evaluate_pack(ts_f1, cyc_f1, n_particles=600)
    assert res_f1["coulomb_drift_cells"] == ["C4"]
    assert res_f1["cells"]["C4"]["ecm_ekf"]["max_abs_coulomb_drift_pct"] >= 12.0

    # Fault 2: Resistance surge / voltage sag
    ts_f2, cyc_f2, _ = inject_fault_into_pack(ts_map, cyc_map, "resistance_surge", target_cell="C4")
    res_f2 = twin.evaluate_pack(ts_f2, cyc_f2, n_particles=600)
    assert res_f2["cells"]["C4"]["ecm_ekf"]["mean_abs_innovation_mV"] > nominal["cells"]["C4"]["ecm_ekf"]["mean_abs_innovation_mV"]
    assert res_f2["pack_voltage_imbalance_mv"] >= 200.0
    assert any(a["code"] == "PACK_IMBALANCE_RED" for a in res_f2["pack_alerts"])

    # Fault 3: Thermal excursion
    ts_f3, cyc_f3, _ = inject_fault_into_pack(ts_map, cyc_map, "thermal_excursion", target_cell="C4")
    res_f3 = twin.evaluate_pack(ts_f3, cyc_f3, n_particles=600)
    assert res_f3["pack_thermal_gradient_c"] >= 12.0
    assert any(a["code"] == "PACK_THERMAL_GRADIENT_RED" for a in res_f3["pack_alerts"])

    # Fault 4: Accelerated capacity fade
    ts_f4, cyc_f4, _ = inject_fault_into_pack(ts_map, cyc_map, "accelerated_fade", target_cell="C4")
    res_f4 = twin.evaluate_pack(ts_f4, cyc_f4, n_particles=600)
    assert res_f4["cells"]["C4"]["particle_filter_rul"]["rul_median_cycles"] < nominal["cells"]["C4"]["particle_filter_rul"]["rul_median_cycles"]
    assert any(a["code"] == "PACK_RUL_CRITICAL" for a in res_f4["pack_alerts"])
    assert res_f4["pack_shap_attribution"]["focus_cell_id"] == "C4"


def test_pack_and_physics_api_endpoints() -> None:
    with TestClient(app) as client:
        r_phys = client.get("/api/battery/B0007/physics")
        assert r_phys.status_code == 200
        phys = r_phys.json()
        assert phys["available"] is True
        assert "ecm_ekf" in phys
        assert "hybrid_soh_nn_pct" in phys
        assert "hybrid_soh_shap" in phys
        assert "autoencoder_xai" not in phys
        assert "particle_filter_rul" in phys

        r_nom = client.post("/api/pack/evaluate", json={"fault_type": "nominal", "target_cell": "C4", "n_particles": 600, "battery_id": "B0007", "cycle_idx": 50})
        assert r_nom.status_code == 200
        nom = r_nom.json()
        assert nom["pack_cells_count"] == 4
        assert "autoencoder_pack_xai" not in nom
        assert nom["pack_shap_attribution"]["available"] is True
        assert nom["quarantine_notice"] is None
        assert nom["pack_telemetry_frames"][-1]["status"] != "red"

        r_crash = client.post("/api/pack/evaluate", json={"fault_type": "nominal", "target_cell": "C4", "n_particles": 600, "battery_id": "B0050"})
        assert r_crash.status_code == 200
        assert r_crash.json()["quarantine_notice"] is not None

        r_fault = client.post("/api/pack/evaluate", json={"fault_type": "thermal_excursion", "target_cell": "C4", "n_particles": 600, "battery_id": "B0007", "cycle_idx": 50})
        assert r_fault.status_code == 200
        flt = r_fault.json()
        assert flt["pack_thermal_gradient_c"] >= 12.0
        assert any(a["code"] == "PACK_THERMAL_GRADIENT_RED" for a in flt["pack_alerts"])
