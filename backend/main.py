
"""FastAPI Application Entrypoint for NASA Battery Predictive Intelligence Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.db.database import SessionLocal, init_db
from backend.routes.api import daq_manager, router, service
from backend.services.physics_proxy import (
    close_proxy_client,
    get_physics_service_url,
    init_proxy_client,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    cloud_mode = (
        os.getenv("DEPLOYMENT_MODE", "local").strip().lower() == "cloud"
    )

    init_db()
    db = SessionLocal()
    try:
        service.seed_database(
            db,
            include_model_metadata=not cloud_mode,
        )
    finally:
        db.close()

    stop_warmup = threading.Event()
    warmup_thread = None

    if not cloud_mode:

        def _bg_warmup() -> None:
            if stop_warmup.is_set():
                return
            try:
                service.warm_up(SessionLocal, stop_event=stop_warmup)
            except Exception:
                pass

        warmup_thread = threading.Thread(
            target=_bg_warmup,
            daemon=True,
            name="ivhm-warmup",
        )
        warmup_thread.start()

    if get_physics_service_url():
        await init_proxy_client()

    try:
        yield
    finally:
        stop_warmup.set()
        daq_manager.stop()
        await close_proxy_client()

        if warmup_thread is not None:
            warmup_thread.join(timeout=0.5)


app = FastAPI(
    title="NASA Battery Predictive Intelligence API",
    version="2.0.0",
    description="NASA PCoE Battery Intelligence: SoH, Capacity, RUL, Voltage, Current, Power, Energy, Temperature, EIS Impedance, Efficiency, Conformal UQ, SHAP & NLP.",
    lifespan=lifespan,
)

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


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
