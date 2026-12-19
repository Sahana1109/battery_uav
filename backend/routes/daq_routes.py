"""Shared DAQ API router supporting in-process execution or PHYSICS_SERVICE_URL proxying."""

from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse

from backend.schemas.api_schemas import DaqIngestRequest, DaqStartRequest
from backend.services.daq_service import LiveDAQManager


def create_daq_router(
    daq_manager: LiveDAQManager,
    *,
    proxy_url_getter: Callable[[], str] | None = None,
) -> APIRouter:
    """Create /api/daq/* routes backed locally by daq_manager or proxied when configured."""
    daq_router = APIRouter()
    if proxy_url_getter is not None:
        from backend.services.physics_proxy import proxy_json_or_bytes, proxy_sse_stream

    def _use_proxy() -> bool:
        return bool(proxy_url_getter and proxy_url_getter())

    @daq_router.get("/daq/state")
    async def daq_state() -> Any:
        if _use_proxy():
            return await proxy_json_or_bytes("GET", "/api/daq/state")
        return daq_manager.get_state()

    @daq_router.post("/daq/start")
    async def daq_start(req: DaqStartRequest) -> Any:
        if _use_proxy():
            return await proxy_json_or_bytes("POST", "/api/daq/start", json_body=req.model_dump())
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

    @daq_router.post("/daq/stop")
    async def daq_stop() -> Any:
        if _use_proxy():
            return await proxy_json_or_bytes("POST", "/api/daq/stop")
        return daq_manager.stop()

    @daq_router.post("/daq/ingest")
    async def daq_ingest(req: DaqIngestRequest) -> Any:
        if _use_proxy():
            return await proxy_json_or_bytes(
                "POST",
                "/api/daq/ingest",
                json_body=req.model_dump(exclude_none=True),
            )
        try:
            return daq_manager.push_live_packet(req.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @daq_router.get("/daq/stream")
    async def daq_stream() -> StreamingResponse:
        if _use_proxy():
            return await proxy_sse_stream("/api/daq/stream")
        return StreamingResponse(daq_manager.sse_events(), media_type="text/event-stream")

    @daq_router.get("/daq/fault-log/export")
    async def daq_fault_log_export(format: str = Query(default="json", pattern="^(json|csv)$")) -> Response:
        if _use_proxy():
            return await proxy_json_or_bytes(
                "GET",
                "/api/daq/fault-log/export",
                params={"format": format},
            )
        payload, media_type = daq_manager.export_fault_log(fmt=format)
        return Response(
            content=payload,
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename=uav_ivhm_fault_log.{format}"},
        )

    return daq_router
