"""Generate exact, read-only default-cycle JSON snapshots for all 34 NASA batteries.

Outputs compact JSON files under frontend/public/snapshots/ so Vercel's CDN serves
default dashboard views, one-click cell drawers, and nominal pack replays instantly
while custom cycles, fault injections, and live DAQ seamlessly call the live FastAPI API.

Does NOT modify any dataset, trained model, release ZIP, backup, or SQLite database.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.db.database import Base
from backend.db import models  # noqa: F401
from backend.services.nasa_service import NasaBatteryService
from backend.services.physics_service import PhysicsBatteryService


OUT_DIR = ROOT / "frontend" / "public" / "snapshots"


def _sanitize_json(obj: object) -> object:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload: object) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def main() -> None:
    os.environ["DEPLOYMENT_MODE"] = "local"

    mem_engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=mem_engine)
    MemSession = sessionmaker(bind=mem_engine, autoflush=False, autocommit=False, expire_on_commit=False)

    svc = NasaBatteryService()
    svc._ensure_indexed()
    phys_svc = PhysicsBatteryService()
    phys_svc._ensure_indexed()

    total_bytes = 0
    batteries = svc.list_batteries()
    total_bytes += _write_json(OUT_DIR / "batteries.json", batteries)
    total_bytes += _write_json(OUT_DIR / "models_performance.json", svc.get_model_performance())

    db = MemSession()
    try:
        for b in batteries:
            bid = str(b["battery_id"])
            total_bytes += _write_json(OUT_DIR / "overview" / f"{bid}.json", svc.get_battery_overview(bid))
            total_bytes += _write_json(OUT_DIR / "history" / f"{bid}.json", svc.get_battery_history(bid))
            total_bytes += _write_json(
                OUT_DIR / "predict" / f"{bid}.json",
                svc.predict_all(db, bid, horizon_cycles=10),
            )
            try:
                phys_payload = phys_svc.get_battery_physics(bid, n_particles=800)
                total_bytes += _write_json(OUT_DIR / "physics" / f"{bid}.json", phys_payload)
            except KeyError:
                pass
            pack_payload = svc.evaluate_pack_diagnostics(
                fault_type="nominal",
                target_cell="C4",
                n_particles=600,
                battery_id=bid,
            )
            total_bytes += _write_json(OUT_DIR / "pack" / f"{bid}.json", pack_payload)
    finally:
        db.close()

    print(f"[Snapshots] Generated {len(batteries)} batteries under {OUT_DIR}")
    print(f"[Snapshots] Total raw size: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
