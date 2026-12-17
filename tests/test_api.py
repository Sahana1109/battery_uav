"""End-to-end FastAPI endpoint tests for the NASA-only Battery Intelligence backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


def test_nasa_api_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. Health
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert "NASA" in h["dataset"]

        # 2. Battery inventory & comparison (34 NASA cells only)
        r_bat = client.get("/api/batteries")
        assert r_bat.status_code == 200
        bats = r_bat.json()["batteries"]
        assert len(bats) == 34
        assert all(b["dataset_source"] == "nasa_pcoe" for b in bats)

        r_cmp = client.get("/api/batteries/compare")
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["batteries"]) == 34

        # 3. Overview & History for a held-out test battery (B0007)
        r_ov = client.get("/api/battery/B0007/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["battery_id"] == "B0007"
        assert ov["split"] == "test"
        assert ov["direct_measurements"]["nominal_rated_cap_Ah"] == 2.0

        r_hist = client.get("/api/battery/B0007/history")
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert len(hist["cycle_history"]) >= 160
        assert len(hist["cycle_timeseries"]) > 0

        # 4. Full Prediction + SHAP + Anomaly + Maintenance + Validated NLP Brief
        r_pred = client.post("/api/battery/predict", json={
            "battery_id": "B0007",
            "horizon_cycles": 10,
        })
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["dataset_source"] == "nasa_pcoe"
        assert pred["soh_forecast"]["available"] is True
        assert pred["capacity_forecast"]["available"] is True
        assert pred["operational_forecast"]["available"] is True
        assert len(pred["soh_forecast"]["shap_explanation"]["all_factors"]) > 0
        assert len(pred["operational_forecast"]["current"]["shap"]["all_factors"]) > 0
        assert len(pred["operational_forecast"]["energy"]["shap"]["all_factors"]) > 0
        assert len(pred["anomaly"]["shap_explanation"]["all_factors"]) > 0
        assert len(pred["operational_trajectory"]) > 0
        assert all(sec["validation"]["valid"] for sec in pred["intelligence_brief"]["sections"].values())

        # 5. Standalone NLP validation endpoint
        r_nlp = client.post("/api/explanations/generate", json={
            "category": "battery_health",
            "payload": {
                "current_soh": 85.0,
                "predicted_soh": 82.0,
                "lower_bound": 75.0,
                "upper_bound": 89.0,
                "prediction_horizon": 10,
                "horizon_unit": "cycles",
                "main_factor": "soh_initial_pct",
            },
        })
        assert r_nlp.status_code == 200
        assert r_nlp.json()["validation"]["valid"] is True

        # 6. Model Performance & Predictions History
        r_perf = client.get("/api/models/performance")
        assert r_perf.status_code == 200
        perf = r_perf.json()
        assert perf["dataset_source"] == "nasa_pcoe"
        assert len(perf["comparison_table"]) >= 20

        r_log = client.get("/api/predictions/history", params={"battery_id": "B0007", "limit": 5})
        assert r_log.status_code == 200
        assert len(r_log.json()["history"]) >= 1

        # 7. Crashed-cohort (B0050) & censored (B0028) cells must handle gracefully without 500
        for extra_id in ("B0050", "B0028"):
            r_ex = client.post("/api/battery/predict", json={"battery_id": extra_id, "horizon_cycles": 10})
            assert r_ex.status_code == 200
            assert all(sec["validation"]["valid"] for sec in r_ex.json()["intelligence_brief"]["sections"].values())

        # 8. Real-Time & Replay DAQ Endpoints + Exportable Fault Log
        r_dq0 = client.get("/api/daq/state")
        assert r_dq0.status_code == 200
        assert r_dq0.json()["source_mode"] == "disconnected"
        assert r_dq0.json()["is_live_hardware"] is False

        # Ingest live telemetry packets (including an undervoltage fault to trigger fault log)
        r_ing1 = client.post("/api/daq/ingest", json={
            "timestamp_s": 0.1, "Ipack": 3.0,
            "Vc1": 3.85, "Vc2": 3.84, "Vc3": 3.85, "Vc4": 3.86,
            "Tc1": 26.0, "Tc2": 26.1, "Tfet": 31.0,
        })
        assert r_ing1.status_code == 200
        assert r_ing1.json()["is_live_hardware"] is True
        assert r_ing1.json()["health_state"]["go_nogo"] == "GO"

        r_ing2 = client.post("/api/daq/ingest", json={
            "timestamp_s": 0.2, "Ipack": 4.0,
            "Vc1": 2.75, "Vc2": 3.84, "Vc3": 3.85, "Vc4": 3.86,
            "Tc1": 26.5, "Tc2": 26.1, "Tfet": 32.0,
        })
        assert r_ing2.status_code == 200
        st2 = r_ing2.json()
        assert st2["health_state"]["status"] == "red"
        assert st2["health_state"]["go_nogo"] == "NO-GO"
        assert len(st2["fault_log"]) >= 1

        r_exp_csv = client.get("/api/daq/fault-log/export", params={"format": "csv"})
        assert r_exp_csv.status_code == 200
        assert "NO-GO" in r_exp_csv.text

        r_exp_json = client.get("/api/daq/fault-log/export", params={"format": "json"})
        assert r_exp_json.status_code == 200
        assert len(r_exp_json.json()["events"]) >= 1

        # Honest error when requesting unavailable serial hardware port
        r_bad_hw = client.post("/api/daq/start", json={"mode": "live", "transport": "serial", "port": "COM999"})
        assert r_bad_hw.status_code == 400

        # Start replay demo and stop cleanly
        r_rep = client.post("/api/daq/start", json={"mode": "replay", "replay_speed": 10.0})
        assert r_rep.status_code == 200
        assert r_rep.json()["source_mode"] == "replay_demo"
        assert r_rep.json()["is_live_hardware"] is False
        assert client.post("/api/daq/stop").status_code == 200

        # 9. Error handling (unknown battery -> 404, invalid horizon -> 422)
        assert client.get("/api/battery/UNKNOWN99/overview").status_code == 404
        assert client.post("/api/battery/predict", json={"battery_id": "B0007", "horizon_cycles": 999}).status_code == 422
