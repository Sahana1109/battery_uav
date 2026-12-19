"""Real-Time & Replay DAQ Streaming Service wrapping uav_battery_ivhm DAQReader & IVHMEngine."""

from __future__ import annotations

import asyncio
import csv
import io
import itertools
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator

if TYPE_CHECKING:
    from uav_battery_ivhm.daq_reader import DAQReader
    from uav_battery_ivhm.engine import IVHMEngine


class LiveDAQManager:
    """Manages a single background DAQ + IVHMEngine session for live hardware or replay streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._reader: DAQReader | None = None
        self._engine: IVHMEngine | None = None

        self.source_mode: str = "disconnected"  # "disconnected" | "live_hardware" | "replay_demo"
        self.transport: str = "none"
        self.source_label: str = "No DAQ stream started"
        self.replay_speed: float = 1.0
        self.error_message: str | None = None

        self._latest_state: dict[str, Any] | None = None
        self._last_wall_rx: float | None = None
        self._last_update_iso: str | None = None
        self._seq_id: int = 0
        self._fault_log: deque[dict[str, Any]] = deque(maxlen=500)
        self._last_logged_sig: str | None = None

    def _get_engine(self) -> IVHMEngine:
        if self._engine is None:
            from uav_battery_ivhm.engine import IVHMEngine

            self._engine = IVHMEngine()
        return self._engine

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        reader = self._reader
        if reader is not None:
            reader.close()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)
        with self._lock:
            self._thread = None
            self._reader = None
            self.source_mode = "disconnected"
            self.transport = "none"
            self.source_label = "DAQ stream stopped"
            self.error_message = None
        return self.get_state()

    def start(
        self,
        *,
        mode: str = "replay",
        transport: str = "udp",
        host: str = "127.0.0.1",
        udp_port: int = 14550,
        port: str | None = None,
        baudrate: int = 115200,
        can_channel: str = "can0",
        file_path: str | None = None,
        replay_speed: float = 1.0,
    ) -> dict[str, Any]:
        """Start Live Hardware DAQ (udp/serial/can/nidaqmx/queue) or Post-Flight Replay (.csv/.parquet/.tdms/demo)."""
        from uav_battery_ivhm.daq_reader import DAQReader
        from uav_battery_ivhm.profiler import generate_synthetic_flight_df

        self.stop()
        self._stop_event.clear()

        engine = self._get_engine()
        engine.reset()

        mode_clean = mode.lower().strip()
        if mode_clean == "live":
            reader = DAQReader(
                mode="live",
                transport=transport,
                host=host,
                udp_port=udp_port,
                port=port,
                baudrate=baudrate,
                can_channel=can_channel,
                ring_buffer_seconds=10.0,
                staleness_timeout_s=0.75,
                hard_timeout_s=1.5,
            )
            try:
                reader._init_live_transport()
            except Exception as exc:
                reader.close()
                with self._lock:
                    self.source_mode = "disconnected"
                    self.transport = transport
                    self.source_label = f"Hardware DAQ unavailable ({exc})"
                    self.error_message = str(exc)
                raise RuntimeError(f"Hardware DAQ unavailable ({transport}): {exc}") from exc

            src_mode = "live_hardware"
            src_label = (
                f"Live {transport.upper()} ({port})"
                if transport == "serial" and port
                else f"Live {transport.upper()} ({host}:{udp_port})"
                if transport == "udp"
                else f"Live {transport.upper()}"
            )
        elif mode_clean == "replay":
            if file_path:
                src: Any = Path(file_path)
                src_label = f"Replay File: {Path(file_path).name}"
                t_name = "file_replay"
            else:
                src = generate_synthetic_flight_df(n_steps=240, n_cells=6, n_temps=4, dt_s=0.25)
                src_label = "Replay / Demo Telemetry (6S Synthetic Flight)"
                t_name = "demo_replay"
            reader = DAQReader(
                mode="replay",
                source=src,
                replay_speed=float(replay_speed),
                pace=True,
                ring_buffer_seconds=10.0,
                staleness_timeout_s=0.75,
                hard_timeout_s=1.5,
            )
            src_mode = "replay_demo"
            transport = t_name
        else:
            raise ValueError(f"Unsupported DAQ mode '{mode}'. Expected 'live' or 'replay'.")

        with self._lock:
            self._reader = reader
            self.source_mode = src_mode
            self.transport = transport
            self.source_label = src_label
            self.replay_speed = float(replay_speed)
            self.error_message = None
            self._latest_state = None
            self._last_wall_rx = None
            self._last_update_iso = None
            self._last_logged_sig = None

        th = threading.Thread(target=self._run_loop, args=(reader, engine, src_mode), daemon=True)
        self._thread = th
        th.start()
        return self.get_state()

    def push_live_packet(self, record: dict[str, Any]) -> dict[str, Any]:
        """Ingest a single live telemetry packet through DAQReader + IVHMEngine immediately."""
        from uav_battery_ivhm.daq_reader import DAQReader

        engine = self._get_engine()
        with self._lock:
            if self._reader is None or self.source_mode != "live_hardware":
                self._reader = DAQReader(
                    mode="live",
                    transport="queue",
                    ring_buffer_seconds=10.0,
                    staleness_timeout_s=0.75,
                    hard_timeout_s=1.5,
                )
                engine.reset()
                self.source_mode = "live_hardware"
                self.transport = "queue"
                self.source_label = "Live Stream Ingest (API Queue)"
                self.error_message = None
            reader = self._reader

        frame = reader.normalize_record(record)
        if frame is None:
            raise ValueError("Packet rejected by DAQ quality gate (non-monotonic or invalid payload).")
        state = engine.step(frame)
        self._record_step(state, reader, engine)
        return self.get_state()

    def _run_loop(self, reader: DAQReader, engine: IVHMEngine, src_mode: str) -> None:
        try:
            for frame in reader.stream():
                if self._stop_event.is_set():
                    break
                state = engine.step(frame)
                self._record_step(state, reader, engine)
        except Exception as exc:
            with self._lock:
                self.error_message = str(exc)
        finally:
            reader.close()
            if src_mode == "replay_demo" and not self._stop_event.is_set():
                # Replay finished cleanly; keep last snapshot visible with replay_completed flag
                with self._lock:
                    if self._latest_state is not None:
                        self._latest_state["replay_completed"] = True

    def _record_step(self, state: dict[str, Any], reader: DAQReader, engine: IVHMEngine) -> None:
        now_wall = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._latest_state = state
            self._last_wall_rx = now_wall
            self._last_update_iso = now_iso
            self._seq_id += 1

            flags = state.get("fault_flags", [])
            if state.get("status") in ("amber", "red") or flags:
                sig = f"{state.get('status')}|{'|'.join(sorted(flags))}"
                if sig != self._last_logged_sig:
                    self._last_logged_sig = sig
                    self._fault_log.appendleft({
                        "seq": self._seq_id,
                        "timestamp_utc": now_iso,
                        "elapsed_s": state.get("timestamp_s"),
                        "source_mode": self.source_mode,
                        "status": state.get("status"),
                        "go_nogo": state.get("go_nogo"),
                        "weakest_cell_id": state.get("pack", {}).get("weakest_cell_id"),
                        "fault_flags": flags,
                        "summary": state.get("xai_summary"),
                    })

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            stale = False
            stale_age_s = 0.0
            if self._latest_state is not None:
                frame_stale = bool(self._latest_state.get("pack", {}).get("stale", False))
                frame_age = float(self._latest_state.get("pack", {}).get("stale_age_s", 0.0))
                wall_age = (time.time() - self._last_wall_rx) if self._last_wall_rx is not None else 0.0
                if self.source_mode == "live_hardware" and self._last_wall_rx is not None and wall_age > 1.5:
                    stale = True
                    stale_age_s = round(wall_age, 2)
                else:
                    stale = frame_stale
                    stale_age_s = round(frame_age, 2)

            return {
                "seq_id": self._seq_id,
                "source_mode": self.source_mode,
                "is_live_hardware": self.source_mode == "live_hardware",
                "transport": self.transport,
                "source_label": self.source_label,
                "replay_speed": self.replay_speed,
                "last_update_iso": self._last_update_iso,
                "stale": stale,
                "stale_age_s": stale_age_s,
                "error": self.error_message,
                "ring_buffer_frames": self._reader.ring_buffer_len() if self._reader else 0,
                "qc_stats": dict(self._reader.qc_stats) if self._reader else {},
                "latency_stats": self._engine.get_latency_stats() if self._engine else {},
                "health_state": self._latest_state,
                "fault_log": list(itertools.islice(self._fault_log, 50)),
            }

    def export_fault_log(self, fmt: str = "json") -> tuple[str, str]:
        with self._lock:
            rows = list(self._fault_log)
        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["seq", "timestamp_utc", "elapsed_s", "source_mode", "status", "go_nogo", "weakest_cell_id", "fault_flags", "summary"])
            for r in rows:
                writer.writerow([
                    r["seq"],
                    r["timestamp_utc"],
                    r["elapsed_s"],
                    r["source_mode"],
                    r["status"],
                    r["go_nogo"],
                    r["weakest_cell_id"],
                    ";".join(r["fault_flags"]),
                    r["summary"],
                ])
            return buf.getvalue(), "text/csv; charset=utf-8"
        return json.dumps({"exported_at": datetime.now(timezone.utc).isoformat(), "events": rows}, indent=2), "application/json"

    async def sse_events(self) -> AsyncIterator[str]:
        """Yield Server-Sent Events cleanly with ~30 ms streaming latency."""
        last_seq = -1
        while True:
            state = self.get_state()
            if state["seq_id"] != last_seq or state["stale"]:
                last_seq = state["seq_id"]
                yield f"data: {json.dumps(state)}\n\n"
            await asyncio.sleep(0.03 if state["source_mode"] != "disconnected" else 0.2)
