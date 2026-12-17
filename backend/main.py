"""FastAPI Application Entrypoint for NASA Battery Predictive Intelligence Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.db.database import SessionLocal, init_db
from backend.routes.api import daq_manager, router, service


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        service.seed_database(db)
    finally:
        db.close()

    stop_warmup = threading.Event()

    def _bg_warmup() -> None:
        if stop_warmup.is_set():
            return
        try:
            service.warm_up(SessionLocal, stop_event=stop_warmup)
        except Exception:
            pass

    warmup_thread = threading.Thread(target=_bg_warmup, daemon=True, name="ivhm-warmup")
    warmup_thread.start()
    try:
        yield
    finally:
        stop_warmup.set()
        daq_manager.stop()
        warmup_thread.join(timeout=0.5)


app = FastAPI(
    title="NASA Battery Predictive Intelligence API",
    version="2.0.0",
    description="NASA PCoE Battery Intelligence: SoH, Capacity, RUL, Voltage, Current, Power, Energy, Temperature, EIS Impedance, Efficiency, Conformal UQ, SHAP & NLP.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
