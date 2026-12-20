"""HTTP proxy helpers for forwarding Physics & DAQ requests to a dedicated service."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, AsyncIterator

from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse
import httpx


_proxy_client: httpx.AsyncClient | None = None
_proxy_client_factory_id: int | None = None
_proxy_lock = asyncio.Lock()


def get_physics_service_url() -> str:
    """Return configured PHYSICS_SERVICE_URL (empty when running single-process locally)."""
    return os.getenv("PHYSICS_SERVICE_URL", "").strip().rstrip("/")


def _get_timeout() -> httpx.Timeout:
    read_s = float(os.getenv("PHYSICS_SERVICE_TIMEOUT_S", "45.0"))
    return httpx.Timeout(read_s, connect=5.0, write=10.0, pool=5.0)


def _get_limits() -> httpx.Limits:
    return httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=30.0)


def _create_async_client(**kwargs: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(**kwargs)


async def init_proxy_client() -> httpx.AsyncClient:
    """Initialize (or replace if factory changed) the reusable pooled httpx.AsyncClient."""
    global _proxy_client, _proxy_client_factory_id
    async with _proxy_lock:
        factory_id = id(_create_async_client)
        if _proxy_client is not None and not _proxy_client.is_closed and _proxy_client_factory_id == factory_id:
            return _proxy_client
        if _proxy_client is not None and not _proxy_client.is_closed:
            await _proxy_client.aclose()
        _proxy_client = _create_async_client(timeout=_get_timeout(), limits=_get_limits())
        _proxy_client_factory_id = factory_id
        return _proxy_client


async def get_proxy_client() -> httpx.AsyncClient:
    """Return the lifecycle-managed reusable client, initializing lazily if needed."""
    factory_id = id(_create_async_client)
    client = _proxy_client
    if client is not None and not client.is_closed and _proxy_client_factory_id == factory_id:
        return client
    return await init_proxy_client()


async def close_proxy_client() -> None:
    """Cleanly close the shared httpx.AsyncClient on application shutdown."""
    global _proxy_client, _proxy_client_factory_id
    async with _proxy_lock:
        client = _proxy_client
        _proxy_client = None
        _proxy_client_factory_id = None
    if client is not None and not client.is_closed:
        await client.aclose()


async def proxy_json_or_bytes(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> Response:
    """Forward an API request to PHYSICS_SERVICE_URL using the pooled client."""
    base_url = get_physics_service_url()
    if not base_url:
        raise RuntimeError("PHYSICS_SERVICE_URL is not configured.")
    clean_params = {k: v for k, v in (params or {}).items() if v is not None}
    url = f"{base_url}{path}"

    try:
        client = await get_proxy_client()
        upstream = await client.request(
            method,
            url,
            params=clean_params,
            json=json_body,
            timeout=_get_timeout(),
        )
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
