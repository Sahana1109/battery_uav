"""FastAPI REST API routes for the NASA-Only Battery Predictive Intelligence Platform."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session

from backend.db.database import get_db
from backend.db.models import PredictionHistory
from backend.schemas.api_schemas import (
    DaqIngestRequest,
    DaqStartRequest,
    ExplanationRequest,
    PackEvaluateRequest,
    PredictCycleRequest,
)
from backend.services.daq_service import LiveDAQManager
from backend.services.nasa_service import NasaBatteryService
from src.nlp.explanation_engine import generate_explanation


router = APIRouter(prefix="/api")
service = NasaBatteryService()
daq_manager = LiveDAQManager()


@router.get("/health")
def api_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "dataset": "NASA PCoE Li-ion Battery Aging Dataset",
        "models": service.registry.status_summary(),
    }


@router.get("/batteries")
def list_batteries() -> dict[str, Any]:
    return {"dataset": "nasa_pcoe", "batteries": service.list_batteries()}


@router.get("/batteries/compare")
def compare_batteries() -> dict[str, Any]:
    return {"dataset": "nasa_pcoe", "batteries": service.list_batteries()}


@router.get("/battery/{battery_id}/overview")
def battery_overview(
    battery_id: str,
    cycle_idx: int | None = Query(default=None, ge=1),
    step_index: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    try:
        return service.get_battery_overview(battery_id, cycle_idx=cycle_idx, step_index=step_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/battery/{battery_id}/history")
def battery_history(
    battery_id: str,
    cycle_idx: int | None = Query(default=None, ge=1),
) -> dict[str, Any]:
    try:
        return service.get_battery_history(battery_id, cycle_idx=cycle_idx)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/battery/predict")
def predict_battery_all(req: PredictCycleRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return service.predict_all(
            db,
            req.battery_id,
            horizon_cycles=req.horizon_cycles,
            cycle_idx=req.cycle_idx,
            step_index=req.step_index,
            required_energy_wh=req.required_energy_wh,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/explanations/generate")
def explanations_generate(req: ExplanationRequest) -> dict[str, Any]:
    try:
        return generate_explanation(req.category, req.payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/models/performance")
def models_performance() -> dict[str, Any]:
    return service.get_model_performance()


@router.get("/battery/{battery_id}/physics")
def battery_physics(
    battery_id: str,
    cycle_idx: int | None = Query(default=None, ge=1),
    n_particles: int = Query(default=800, ge=500, le=1000),
) -> dict[str, Any]:
    try:
        return service.get_battery_physics(battery_id, cycle_idx=cycle_idx, n_particles=n_particles)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/pack/evaluate")
def pack_evaluate(req: PackEvaluateRequest) -> dict[str, Any]:
    try:
        return service.evaluate_pack_diagnostics(
            fault_type=req.fault_type,
            target_cell=req.target_cell,
            n_particles=req.n_particles,
            battery_id=req.battery_id,
            cycle_idx=req.cycle_idx,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/predictions/history")
def predictions_history(
    battery_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    q = db.query(PredictionHistory).order_by(PredictionHistory.id.desc())
    if battery_id:
        q = q.filter(PredictionHistory.battery_id == battery_id)
    rows = q.limit(limit).all()
    return {
        "history": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "battery_id": r.battery_id,
                "prediction_type": r.prediction_type,
                "model_name": r.model_name,
                "model_version": r.model_version,
                "horizon_value": r.horizon_value,
                "horizon_unit": r.horizon_unit,
                "predicted_value": r.predicted_value,
                "lower_bound": r.lower_bound,
                "upper_bound": r.upper_bound,
                "actual_value": r.actual_value,
                "explanation_text": r.explanation_text,
            }
            for r in rows
        ]
    }


@router.get("/daq/state")
def daq_state() -> dict[str, Any]:
    return daq_manager.get_state()


@router.post("/daq/start")
def daq_start(req: DaqStartRequest) -> dict[str, Any]:
    try:
        return daq_manager.start(
            mode=req.mode,
            transport=req.transport,
            host=req.host,
            udp_port=req.udp_port,
            port=req.port,
            baudrate=req.baudrate,
            can_channel=req.can_channel,
            file_path=req.file_path,
            replay_speed=req.replay_speed,
        )
    except (ValueError, FileNotFoundError, ImportError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/daq/stop")
def daq_stop() -> dict[str, Any]:
    return daq_manager.stop()


@router.post("/daq/ingest")
def daq_ingest(req: DaqIngestRequest) -> dict[str, Any]:
    try:
        return daq_manager.push_live_packet(req.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/daq/stream")
async def daq_stream() -> StreamingResponse:
    return StreamingResponse(daq_manager.sse_events(), media_type="text/event-stream")


@router.get("/daq/fault-log/export")
def daq_fault_log_export(format: str = Query(default="json", pattern="^(json|csv)$")) -> Response:
    payload, media_type = daq_manager.export_fault_log(fmt=format)
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename=uav_ivhm_fault_log.{format}"},
    )
