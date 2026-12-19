"""HTTP proxy helpers for forwarding Physics & DAQ requests to a dedicated service."""

from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse
import httpx


def get_physics_service_url() -> str:
    """Return configured PHYSICS_SERVICE_URL (empty when running single-process locally)."""
    return os.getenv("PHYSICS_SERVICE_URL", "").strip().rstrip("/")


def _get_timeout() -> httpx.Timeout:
    read_s = float(os.getenv("PHYSICS_SERVICE_TIMEOUT_S", "45.0"))
    return httpx.Timeout(read_s, connect=5.0, write=10.0, pool=5.0)


def _create_async_client(**kwargs: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(**kwargs)


async def proxy_json_or_bytes(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> Response:
    """Forward an API request to PHYSICS_SERVICE_URL and preserve status, headers, and body."""
    base_url = get_physics_service_url()
    if not base_url:
        raise RuntimeError("PHYSICS_SERVICE_URL is not configured.")
    clean_params = {k: v for k, v in (params or {}).items() if v is not None}
    url = f"{base_url}{path}"

    try:
        async with _create_async_client(timeout=_get_timeout()) as client:
            upstream = await client.request(method, url, params=clean_params, json=json_body)
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Physics/DAQ service timed out on {path}.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Physics/DAQ service unavailable on {path}: {exc}",
        ) from exc

    headers: dict[str, str] = {}
    if "content-disposition" in upstream.headers:
        headers["Content-Disposition"] = upstream.headers["content-disposition"]

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
        headers=headers,
    )


async def proxy_sse_stream(path: str) -> StreamingResponse:
    """Stream SSE events from PHYSICS_SERVICE_URL with graceful unavailability handling."""
    base_url = get_physics_service_url()
    if not base_url:
        raise RuntimeError("PHYSICS_SERVICE_URL is not configured.")
    url = f"{base_url}{path}"
    stream_timeout = httpx.Timeout(None, connect=5.0, write=10.0, pool=5.0)

    async def _gen() -> AsyncIterator[bytes]:
        try:
            async with _create_async_client(timeout=stream_timeout) as client:
                async with client.stream("GET", url) as upstream:
                    if upstream.status_code >= 400:
                        msg = json.dumps({"detail": f"Physics/DAQ SSE returned HTTP {upstream.status_code}"})
                        yield f"event: error\ndata: {msg}\n\n".encode("utf-8")
                        return
                    async for chunk in upstream.aiter_raw():
                        if chunk:
                            yield chunk
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            msg = json.dumps({"detail": f"Physics/DAQ SSE stream unavailable: {exc}"})
            yield f"event: error\ndata: {msg}\n\n".encode("utf-8")

    return StreamingResponse(_gen(), media_type="text/event-stream")
