"""Tests for the dedicated Physics & DAQ service and PHYSICS_SERVICE_URL proxying."""

from __future__ import annotations

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.main import app as main_app
from backend.physics_main import app as physics_app
from backend.services import physics_proxy
from src.utils.memory import release_unused_memory


def test_physics_service_standalone() -> None:
    with TestClient(physics_app) as p_client:
        r_h = p_client.get("/api/health")
        assert r_h.status_code == 200
        assert r_h.json()["service"] == "physics-daq"

        r_phys = p_client.get("/api/battery/B0007/physics", params={"n_particles": 600})
        assert r_phys.status_code == 200
        body = r_phys.json()
        assert body["available"] is True
        assert body["battery_id"] == "B0007"
        assert body["hybrid_soh_nn_pct"] is not None
        assert len(body["hybrid_soh_shap"]["all_factors"]) > 0

        r_crash = p_client.get("/api/battery/B0050/physics")
        assert r_crash.status_code == 200
        assert r_crash.json()["available"] is False

        assert p_client.get("/api/battery/UNKNOWN99/physics").status_code == 404

        r_dq0 = p_client.get("/api/daq/state")
        assert r_dq0.status_code == 200
        assert r_dq0.json()["source_mode"] == "disconnected"

        r_ing = p_client.post(
            "/api/daq/ingest",
            json={
                "timestamp_s": 0.1,
                "Ipack": 3.0,
                "Vc1": 3.85,
                "Vc2": 3.84,
                "Vc3": 3.85,
                "Vc4": 3.86,
                "Tc1": 26.0,
                "Tc2": 26.1,
                "Tfet": 31.0,
            },
        )
        assert r_ing.status_code == 200
        assert r_ing.json()["is_live_hardware"] is True
        assert p_client.post("/api/daq/stop").status_code == 200


def test_main_api_proxies_to_physics_service_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PHYSICS_SERVICE_URL", "http://physics.internal")
    transport = httpx.ASGITransport(app=physics_app)
    monkeypatch.setattr(
        physics_proxy,
        "_create_async_client",
        lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs),
    )

    with TestClient(physics_app) as p_client, TestClient(main_app) as m_client:
        r_direct = p_client.get("/api/battery/B0007/physics", params={"n_particles": 600})
        r_proxied = m_client.get("/api/battery/B0007/physics", params={"n_particles": 600})
        assert r_proxied.status_code == 200
        assert r_proxied.json()["ecm_ekf"] == r_direct.json()["ecm_ekf"]
        assert r_proxied.json()["hybrid_soh_nn_pct"] == r_direct.json()["hybrid_soh_nn_pct"]

        assert m_client.get("/api/battery/UNKNOWN99/physics").status_code == 404

        r_ing = m_client.post(
            "/api/daq/ingest",
            json={
                "timestamp_s": 0.2,
                "Ipack": 4.0,
                "Vc1": 2.75,
                "Vc2": 3.84,
                "Vc3": 3.85,
                "Vc4": 3.86,
                "Tc1": 26.5,
                "Tc2": 26.1,
                "Tfet": 32.0,
            },
        )
        assert r_ing.status_code == 200
        assert r_ing.json()["health_state"]["go_nogo"] == "NO-GO"

        r_csv = m_client.get("/api/daq/fault-log/export", params={"format": "csv"})
        assert r_csv.status_code == 200
        assert "NO-GO" in r_csv.text
        assert m_client.post("/api/daq/stop").status_code == 200

    # Graceful 503 on unreachable upstream
    class _UnavailTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        physics_proxy,
        "_create_async_client",
        lambda **kwargs: httpx.AsyncClient(transport=_UnavailTransport(), **kwargs),
    )
    with TestClient(main_app) as m_client:
        r_503 = m_client.get("/api/battery/B0007/physics")
        assert r_503.status_code == 503
        assert "unavailable" in r_503.json()["detail"].lower()

    # Graceful 504 on upstream timeout
    class _TimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

    monkeypatch.setattr(
        physics_proxy,
        "_create_async_client",
        lambda **kwargs: httpx.AsyncClient(transport=_TimeoutTransport(), **kwargs),
    )
    with TestClient(main_app) as m_client:
        r_504 = m_client.get("/api/battery/B0007/physics")
        assert r_504.status_code == 504
        assert "timed out" in r_504.json()["detail"].lower()

    release_unused_memory()
