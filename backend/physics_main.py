"""Dedicated FastAPI Application for PyTorch Physics Diagnostics & Real-Time DAQ."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.daq_routes import create_daq_router
from backend.services.daq_service import LiveDAQManager
from backend.services.physics_service import PhysicsBatteryService


physics_service = PhysicsBatteryService()
daq_manager = LiveDAQManager()

router = APIRouter(prefix="/api")


@router.get("/health")
def physics_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "physics-daq",
        "dataset": "NASA PCoE Li-ion Battery Aging Dataset",
    }


@router.get("/battery/{battery_id}/physics")
def battery_physics(
    battery_id: str,
    cycle_idx: int | None = Query(default=None, ge=1),
    n_particles: int = Query(default=800, ge=500, le=1000),
) -> dict[str, Any]:
    try:
        return physics_service.get_battery_physics(
            battery_id,
            cycle_idx=cycle_idx,
            n_particles=n_particles,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


router.include_router(create_daq_router(daq_manager))


@asynccontextmanager
async def lifespan(_: FastAPI):
    physics_service._ensure_indexed()
    try:
        yield
    finally:
        daq_manager.stop()


def _cors_origins() -> list[str]:
    origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    extra = os.getenv("CORS_ALLOW_ORIGINS", "")
    for item in extra.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins


app = FastAPI(
    title="NASA Battery Physics & DAQ API",
    version="2.0.0",
    description="Dedicated service for 2RC-ECM/EKF, Hybrid SoH NN + GradientExplainer SHAP, Particle Filter RUL, and Live/Replay DAQ.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
