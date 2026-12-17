"""Dual-mode DAQ Reader & Data Quality Gate for UAV Li-Ion Battery IVHM.

Supports:
  - Mode A (Live): Serial, UDP, CAN, NI-DAQmx, or thread-safe Queue/Iterator with
    a configurable 5-10 s ring buffer and watchdog staleness emission.
  - Mode B (Replay): .csv, .parquet, .tdms, DataFrame, or record iterable with
    1x/5x/10x speed control.
  - Data Quality Gate: unit normalization (mV->V, mA->A), monotonic timestamp
    enforcement, multi-rate channel hold & staleness detection, and low-pass filtering.
"""

from __future__ import annotations

import json
import math
import queue
import re
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd


FAULT_BIT_NAMES: dict[int, str] = {
    0: "COV",      # Cell Overvoltage
    1: "CUV",      # Cell Undervoltage
    2: "OCD",      # Overcurrent Discharge
    3: "OCC",      # Overcurrent Charge
    4: "OTD",      # Overtemperature Discharge
    5: "UTD",      # Undertemperature Discharge
    6: "SCD",      # Short Circuit Discharge
    7: "AFE_ERR",  # Analog Front-End / CRC error
}

_VC_PATTERN = re.compile(r"^(?:vc|v_cell|cell_v)_?(\d+)$", re.IGNORECASE)
_TC_PATTERN = re.compile(r"^(?:tc|t_cell|cell_t)_?(\d+)$", re.IGNORECASE)


def decode_fault_reg(mask: int) -> list[str]:
    """Decode protection fault register bitmask into symbolic flag names."""
    if mask <= 0:
        return []
    return [name for bit, name in FAULT_BIT_NAMES.items() if mask & (1 << bit)]


@dataclass
class DAQFrame:
    """Normalized multi-rate DAQ frame consumed by IVHMEngine.step()."""

    timestamp_s: float
    cell_voltages_v: list[float]
    pack_voltage_v: float
    pack_current_a: float
    cell_temps_c: list[float]
    fet_temp_c: float
    ambient_temp_c: float = 25.0
    load_voltage_v: float | None = None
    bal_stat_mask: int = 0
    fault_reg_mask: int = 0
    cycle_idx: int = 1
    bms_soc_pct: float | None = None
    bms_soh_pct: float | None = None
    raw_cell_voltages_v: list[float] = field(default_factory=list)
    raw_pack_current_a: float = 0.0
    dt_s: float = 0.1
    stale: bool = False
    stale_age_s: float = 0.0
    qc_flags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": self.timestamp_s,
            "cell_voltages_v": list(self.cell_voltages_v),
            "pack_voltage_v": self.pack_voltage_v,
            "load_voltage_v": self.load_voltage_v,
            "pack_current_a": self.pack_current_a,
            "cell_temps_c": list(self.cell_temps_c),
            "fet_temp_c": self.fet_temp_c,
            "ambient_temp_c": self.ambient_temp_c,
            "bal_stat_mask": self.bal_stat_mask,
            "fault_reg_mask": self.fault_reg_mask,
            "cycle_idx": self.cycle_idx,
            "bms_soc_pct": self.bms_soc_pct,
            "bms_soh_pct": self.bms_soh_pct,
            "raw_cell_voltages_v": list(self.raw_cell_voltages_v or self.cell_voltages_v),
            "raw_pack_current_a": self.raw_pack_current_a if self.raw_cell_voltages_v else self.pack_current_a,
            "dt_s": self.dt_s,
            "stale": self.stale,
            "stale_age_s": self.stale_age_s,
            "qc_flags": list(self.qc_flags),
            "metadata": dict(self.metadata),
        }


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return default if (math.isnan(f) or math.isinf(f)) else f


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        if s.lower().startswith("0x"):
            return int(s, 16)
        if s.lower().startswith("0b"):
            return int(s, 2)
    try:
        f = float(val)
        return default if math.isnan(f) else int(f)
    except (TypeError, ValueError):
        return default


class DAQReader:
    """Unified dual-mode DAQ ingestion adapter (Live stream or Post-flight Replay)."""

    def __init__(
        self,
        mode: str = "replay",
        source: str | Path | pd.DataFrame | Iterable[dict[str, Any]] | None = None,
        *,
        port: str | None = None,
        transport: str = "udp",
        baudrate: int = 115200,
        host: str = "127.0.0.1",
        udp_port: int = 14550,
        can_channel: str = "can0",
        nidaq_channels: list[str] | None = None,
        replay_speed: float = 1.0,
        pace: bool = False,
        ring_buffer_seconds: float = 10.0,
        staleness_timeout_s: float = 0.75,
        hard_timeout_s: float = 1.5,
        lowpass_alpha: float = 0.35,
        discharge_positive: bool = True,
        on_non_monotonic: str = "flag",
        cell_count: int | None = None,
        temp_count: int | None = None,
        live_iterator: Iterator[dict[str, Any]] | None = None,
        max_frames: int | None = None,
        emit_stale_on_timeout: bool = True,
    ) -> None:
        self.mode = mode.lower().strip()
        if self.mode not in ("replay", "live"):
            raise ValueError(f"Unsupported DAQ mode '{mode}'. Expected 'replay' or 'live'.")

        self.source = source
        self.port = port
        self.transport = "serial" if (port is not None and transport == "udp") else transport.lower().strip()
        self.baudrate = int(baudrate)
        self.host = host
        self.udp_port = int(udp_port)
        self.can_channel = can_channel
        self.nidaq_channels = nidaq_channels or []
        self.replay_speed = float(replay_speed)
        self.pace = bool(pace)
        self.ring_buffer_seconds = float(np.clip(ring_buffer_seconds, 1.0, 60.0))
        self.staleness_timeout_s = float(staleness_timeout_s)
        self.hard_timeout_s = float(hard_timeout_s)
        self.lowpass_alpha = float(np.clip(lowpass_alpha, 0.01, 1.0))
        self.discharge_positive = bool(discharge_positive)
        self.on_non_monotonic = on_non_monotonic
        self.cell_count = cell_count
        self.temp_count = temp_count
        self.live_iterator = live_iterator
        self.max_frames = max_frames
        self.emit_stale_on_timeout = bool(emit_stale_on_timeout)

        self._ring_buffer: deque[DAQFrame] = deque()
        self._live_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop_requested = False

        # QC / filter state
        self._prev_ts: float | None = None
        self._last_valid_temps: list[float] | None = None
        self._last_temp_ts: float | None = None
        self._last_fet_temp: float | None = None
        self._last_bal_mask: int = 0
        self._lp_vc: np.ndarray | None = None
        self._lp_i: float | None = None
        self._lp_tc: np.ndarray | None = None
        self._lp_tfet: float | None = None
        self._default_dt_s: float = 0.1

        self.qc_stats: dict[str, int] = {
            "frames_in": 0,
            "frames_out": 0,
            "dropped_non_monotonic": 0,
            "flagged_non_monotonic": 0,
            "stale_frames": 0,
        }

        self._udp_sock: socket.socket | None = None
        self._serial_conn: Any = None
        self._can_bus: Any = None
        self._nidaq_task: Any = None

    def __enter__(self) -> "DAQReader":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close any active live transport handles."""
        self._stop_requested = True
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None
        if self._serial_conn is not None:
            try:
                self._serial_conn.close()
            except Exception:
                pass
            self._serial_conn = None
        if self._can_bus is not None:
            try:
                self._can_bus.shutdown()
            except Exception:
                pass
            self._can_bus = None
        if self._nidaq_task is not None:
            try:
                self._nidaq_task.close()
            except Exception:
                pass
            self._nidaq_task = None

    def push_frame(self, raw_record: dict[str, Any]) -> None:
        """Push a raw telemetry packet into the thread-safe live queue."""
        self._live_queue.put(dict(raw_record))

    def get_ring_buffer(self) -> list[DAQFrame]:
        """Return frames currently retained in the 5-10 s ring buffer."""
        return list(self._ring_buffer)

    def ring_buffer_len(self) -> int:
        """Return count of frames in the ring buffer without copying the deque."""
        return len(self._ring_buffer)

    def _append_ring_buffer(self, frame: DAQFrame) -> None:
        self._ring_buffer.append(frame)
        cutoff = frame.timestamp_s - self.ring_buffer_seconds
        while len(self._ring_buffer) > 1 and self._ring_buffer[0].timestamp_s < cutoff:
            self._ring_buffer.popleft()

    def _load_replay_records(self) -> Iterator[dict[str, Any]]:
        src = self.source
        if src is None:
            raise ValueError("DAQReader(mode='replay') requires a 'source' file or DataFrame.")

        if isinstance(src, pd.DataFrame):
            for rec in src.to_dict(orient="records"):
                yield rec
            return

        if not isinstance(src, (str, Path)) and isinstance(src, Iterable):
            for rec in src:
                yield dict(rec)
            return

        path = Path(src)
        if not path.exists():
            raise FileNotFoundError(f"DAQ replay source not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
            for rec in df.to_dict(orient="records"):
                yield rec
        elif suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path)
            for rec in df.to_dict(orient="records"):
                yield rec
        elif suffix == ".tdms":
            try:
                from nptdms import TdmsFile  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "Reading .tdms files requires optional dependency 'nptdms'. "
                    "Install with `pip install uav_battery_ivhm[tdms]`."
                ) from exc
            tdms = TdmsFile.read(str(path))
            cols: dict[str, np.ndarray] = {}
            for group in tdms.groups():
                for ch in group.channels():
                    cols[ch.name] = ch[:]
            df = pd.DataFrame(cols)
            for rec in df.to_dict(orient="records"):
                yield rec
        else:
            raise ValueError(f"Unsupported replay file format '{suffix}'. Expected .csv, .parquet, or .tdms.")

    def _parse_packet_payload(self, payload: bytes | str) -> dict[str, Any] | None:
        text = payload.decode("utf-8", errors="ignore").strip() if isinstance(payload, (bytes, bytearray)) else payload.strip()
        if not text:
            return None
        if text.startswith("{"):
            return json.loads(text)
        # Comma-separated key=value pairs: timestamp_s=0.1,Vc1=3.85,Ipack=4.2
        rec: dict[str, Any] = {}
        for part in text.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                k = k.strip()
                v = v.strip()
                try:
                    rec[k] = float(v)
                except ValueError:
                    rec[k] = v
        return rec if rec else None

    def _init_live_transport(self) -> None:
        if self.live_iterator is not None or self.transport == "queue":
            return
        if self.transport == "udp":
            if self._udp_sock is None:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self.udp_port))
                sock.settimeout(self.staleness_timeout_s)
                self._udp_sock = sock
        elif self.transport == "serial":
            if self._serial_conn is None:
                try:
                    import serial  # type: ignore
                except ImportError as exc:
                    raise ImportError(
                        "Live serial transport requires 'pyserial'. Install with `pip install uav_battery_ivhm[serial]`."
                    ) from exc
                if not self.port:
                    raise ValueError("Live serial transport requires 'port' (e.g. 'COM4' or '/dev/ttyUSB0').")
                self._serial_conn = serial.Serial(self.port, self.baudrate, timeout=self.staleness_timeout_s)
        elif self.transport == "can":
            if self._can_bus is None:
                try:
                    import can  # type: ignore
                except ImportError as exc:
                    raise ImportError(
                        "Live CAN transport requires 'python-can'. Install with `pip install uav_battery_ivhm[can]`."
                    ) from exc
                self._can_bus = can.interface.Bus(channel=self.can_channel)
        elif self.transport == "nidaqmx":
            try:
                import nidaqmx  # type: ignore
            except ImportError as exc:
                raise ImportError("Live NI-DAQmx transport requires 'nidaqmx'.") from exc
            task = nidaqmx.Task()
            for ch in self.nidaq_channels:
                task.ai_channels.add_ai_voltage_chan(ch)
            self._nidaq_task = task
        else:
            raise ValueError(f"Unsupported live transport '{self.transport}'.")

    def _read_live_raw(self) -> dict[str, Any] | None:
        """Read next raw packet from live transport, or return None on staleness timeout."""
        if self.live_iterator is not None:
            try:
                return next(self.live_iterator)
            except StopIteration:
                self._stop_requested = True
                return None

        if self.transport == "queue":
            try:
                return self._live_queue.get(timeout=self.staleness_timeout_s)
            except queue.Empty:
                return None

        if self.transport == "udp":
            assert self._udp_sock is not None
            try:
                data, _ = self._udp_sock.recvfrom(65535)
                return self._parse_packet_payload(data)
            except socket.timeout:
                return None

        if self.transport == "serial":
            assert self._serial_conn is not None
            line = self._serial_conn.readline()
            if not line:
                return None
            return self._parse_packet_payload(line)

        if self.transport == "can":
            assert self._can_bus is not None
            msg = self._can_bus.recv(timeout=self.staleness_timeout_s)
            if msg is None:
                return None
            return {"timestamp_s": msg.timestamp, "can_id": msg.arbitration_id, "data": list(msg.data)}

        if self.transport == "nidaqmx":
            assert self._nidaq_task is not None
            vals = self._nidaq_task.read()
            if not isinstance(vals, list):
                vals = [vals]
            rec: dict[str, Any] = {"timestamp_s": time.monotonic()}
            for idx, v in enumerate(vals, start=1):
                rec[f"Vc{idx}"] = float(v)
            return rec

        return None

    def _extract_indexed_channels(
        self,
        raw: dict[str, Any],
        pattern: re.Pattern[str],
        list_keys: tuple[str, ...],
    ) -> list[float]:
        for lk in list_keys:
            if lk in raw and raw[lk] is not None:
                seq = raw[lk]
                if isinstance(seq, str):
                    seq = json.loads(seq)
                vals = [_safe_float(x) for x in seq]
                clean = [v for v in vals if v is not None]
                if clean:
                    return clean

        indexed: list[tuple[int, float]] = []
        for k, v in raw.items():
            m = pattern.match(str(k))
            if m:
                fv = _safe_float(v)
                if fv is not None:
                    indexed.append((int(m.group(1)), fv))
        if indexed:
            indexed.sort(key=lambda pair: pair[0])
            return [v for _, v in indexed]
        return []

    def normalize_record(self, raw: dict[str, Any], wall_arrival_ts: float | None = None) -> DAQFrame | None:
        """Apply Data Quality Gate (units, monotonic ts, staleness, multi-rate hold, low-pass)."""
        self.qc_stats["frames_in"] += 1
        qc_flags: list[str] = []

        # 1. Timestamp parsing & monotonic check
        ts = None
        for tk in ("timestamp_s", "t_s", "Time", "time", "timestamp"):
            if tk in raw:
                ts = _safe_float(raw[tk])
                if ts is not None:
                    break
        if ts is None:
            ts = wall_arrival_ts if wall_arrival_ts is not None else (
                0.0 if self._prev_ts is None else self._prev_ts + self._default_dt_s
            )

        dt_s = self._default_dt_s
        stale = False
        stale_age_s = 0.0

        if self._prev_ts is not None:
            raw_dt = ts - self._prev_ts
            if raw_dt <= 0.0:
                if self.on_non_monotonic == "drop":
                    self.qc_stats["dropped_non_monotonic"] += 1
                    return None
                self.qc_stats["flagged_non_monotonic"] += 1
                qc_flags.append("NON_MONOTONIC_TS")
                ts = self._prev_ts + 1e-4
                dt_s = 1e-4
            else:
                dt_s = raw_dt
                if dt_s > self.staleness_timeout_s:
                    stale = True
                    stale_age_s = dt_s
                    qc_flags.append("DAQ_STALE")
                    if dt_s > self.hard_timeout_s:
                        qc_flags.append("DAQ_TIMEOUT")
        self._prev_ts = ts

        # 2. Cell voltages (Vc1..VcN) and unit normalization (mV -> V)
        vc_raw = self._extract_indexed_channels(
            raw, _VC_PATTERN, ("cell_voltages_v", "cell_voltages_mv", "Vc")
        )
        if not vc_raw:
            v_single = _safe_float(raw.get("Voltage_measured") or raw.get("Vcell"))
            if v_single is not None:
                n_cells = self.cell_count or 1
                vc_raw = [v_single] * n_cells
        if not vc_raw:
            vpack_fb = _safe_float(raw.get("Vpack") or raw.get("pack_voltage_v"))
            if vpack_fb is not None:
                vpack_v_tmp = vpack_fb / 1000.0 if vpack_fb > 100.0 else vpack_fb
                n_cells = self.cell_count or max(1, round(vpack_v_tmp / 3.7))
                vc_raw = [vpack_v_tmp / n_cells] * n_cells
        if not vc_raw:
            raise ValueError("DAQ record contains no cell or pack voltage channels.")

        # Convert mV -> V if values > 10 V
        vc_norm = [v / 1000.0 if v > 10.0 else v for v in vc_raw]

        # 3. Pack & Load Voltage
        vpack_raw = _safe_float(raw.get("Vpack") or raw.get("pack_voltage_v") or raw.get("pack_voltage_mv"))
        if vpack_raw is None:
            vpack_v = float(sum(vc_norm))
        else:
            vpack_v = vpack_raw / 1000.0 if (vpack_raw > 100.0 or "mv" in str(raw.keys()).lower() and vpack_raw > 60.0) else vpack_raw

        vload_raw = _safe_float(raw.get("Vload") or raw.get("load_voltage_v"))
        vload_v = (vload_raw / 1000.0 if (vload_raw is not None and vload_raw > 100.0) else vload_raw)

        # 4. Pack Current (A / mA) -> discharge positive convention
        i_raw = None
        for ik in ("Ipack", "pack_current_a", "Current_measured", "current_a", "I"):
            if ik in raw:
                i_raw = _safe_float(raw[ik])
                if i_raw is not None:
                    break
        if i_raw is None:
            i_raw = 0.0
        if "pack_current_ma" in raw or abs(i_raw) > 500.0:
            i_raw = i_raw / 1000.0
        # NASA PCoE files use negative discharge current; if explicitly negative-discharge, caller sets discharge_positive=False
        i_dis_a = float(i_raw) if self.discharge_positive else float(-i_raw)

        # 5. Multi-rate Cell Temperatures (Tc1..TcK) & FET Temp (Tfet)
        tc_raw = self._extract_indexed_channels(
            raw, _TC_PATTERN, ("cell_temps_c", "Tc")
        )
        if not tc_raw:
            t_single = _safe_float(raw.get("Temperature_measured") or raw.get("Tcell"))
            if t_single is not None:
                n_t = self.temp_count or 1
                tc_raw = [t_single] * n_t

        if tc_raw:
            self._last_valid_temps = tc_raw
            self._last_temp_ts = ts
        elif self._last_valid_temps is not None:
            tc_raw = list(self._last_valid_temps)
            if self._last_temp_ts is not None and (ts - self._last_temp_ts) > max(2.5, self.staleness_timeout_s * 2):
                qc_flags.append("TEMP_CHANNEL_STALE")
        else:
            tc_raw = [25.0] * (self.temp_count or 1)

        tfet_raw = _safe_float(raw.get("Tfet") or raw.get("fet_temp_c") or raw.get("Tpcb"))
        if tfet_raw is not None:
            self._last_fet_temp = tfet_raw
        elif self._last_fet_temp is not None:
            tfet_raw = self._last_fet_temp
        else:
            tfet_raw = float(max(tc_raw) + 5.0)

        tamb = _safe_float(raw.get("Tamb") or raw.get("ambient_temp_c") or raw.get("ambient_temperature"), 25.0) or 25.0

        # 6. Bitmasks (BAL_STAT, FAULT_REG)
        if "BAL_STAT" in raw or "bal_stat_mask" in raw:
            bal_mask = _safe_int(raw.get("BAL_STAT", raw.get("bal_stat_mask")), 0)
            self._last_bal_mask = bal_mask
        else:
            bal_mask = self._last_bal_mask

        fault_mask = _safe_int(raw.get("FAULT_REG", raw.get("fault_reg_mask")), 0)
        cycle_idx = max(1, _safe_int(raw.get("cycle_idx"), 1))
        bms_soc = _safe_float(raw.get("BMS_SoC") or raw.get("bms_soc_pct"))
        bms_soh = _safe_float(raw.get("BMS_SoH") or raw.get("bms_soh_pct"))

        # 7. Low-pass EMA signal filtering (preserving raw V/I for step DCIR)
        vc_arr = np.asarray(vc_norm, dtype=float)
        tc_arr = np.asarray(tc_raw, dtype=float)
        alpha = self.lowpass_alpha

        if self._lp_vc is None or len(self._lp_vc) != len(vc_arr) or alpha >= 1.0:
            self._lp_vc = vc_arr.copy()
        else:
            self._lp_vc = alpha * vc_arr + (1.0 - alpha) * self._lp_vc

        if self._lp_i is None or alpha >= 1.0:
            self._lp_i = i_dis_a
        else:
            self._lp_i = alpha * i_dis_a + (1.0 - alpha) * self._lp_i

        if self._lp_tc is None or len(self._lp_tc) != len(tc_arr) or alpha >= 1.0:
            self._lp_tc = tc_arr.copy()
        else:
            self._lp_tc = alpha * tc_arr + (1.0 - alpha) * self._lp_tc

        if self._lp_tfet is None or alpha >= 1.0:
            self._lp_tfet = tfet_raw
        else:
            self._lp_tfet = alpha * tfet_raw + (1.0 - alpha) * self._lp_tfet

        if stale:
            self.qc_stats["stale_frames"] += 1
        self.qc_stats["frames_out"] += 1

        frame = DAQFrame(
            timestamp_s=round(float(ts), 6),
            cell_voltages_v=[float(x) for x in self._lp_vc],
            pack_voltage_v=float(vpack_v),
            load_voltage_v=float(vload_v) if vload_v is not None else None,
            pack_current_a=float(self._lp_i),
            cell_temps_c=[float(x) for x in self._lp_tc],
            fet_temp_c=float(self._lp_tfet),
            ambient_temp_c=float(tamb),
            bal_stat_mask=int(bal_mask),
            fault_reg_mask=int(fault_mask),
            cycle_idx=int(cycle_idx),
            bms_soc_pct=bms_soc,
            bms_soh_pct=bms_soh,
            raw_cell_voltages_v=[float(x) for x in vc_norm],
            raw_pack_current_a=float(i_dis_a),
            dt_s=float(dt_s),
            stale=stale,
            stale_age_s=float(stale_age_s),
            qc_flags=qc_flags,
        )
        self._append_ring_buffer(frame)
        return frame

    def _build_stale_watchdog_frame(self, elapsed_s: float) -> DAQFrame | None:
        if not self._ring_buffer:
            return None
        last = self._ring_buffer[-1]
        new_ts = last.timestamp_s + elapsed_s
        self._prev_ts = new_ts
        qc = ["DAQ_STALE"]
        if elapsed_s > self.hard_timeout_s:
            qc.append("DAQ_TIMEOUT")
        self.qc_stats["stale_frames"] += 1
        self.qc_stats["frames_out"] += 1
        frame = DAQFrame(
            timestamp_s=round(new_ts, 6),
            cell_voltages_v=list(last.cell_voltages_v),
            pack_voltage_v=last.pack_voltage_v,
            load_voltage_v=last.load_voltage_v,
            pack_current_a=last.pack_current_a,
            cell_temps_c=list(last.cell_temps_c),
            fet_temp_c=last.fet_temp_c,
            ambient_temp_c=last.ambient_temp_c,
            bal_stat_mask=last.bal_stat_mask,
            fault_reg_mask=last.fault_reg_mask,
            cycle_idx=last.cycle_idx,
            bms_soc_pct=last.bms_soc_pct,
            bms_soh_pct=last.bms_soh_pct,
            raw_cell_voltages_v=list(last.raw_cell_voltages_v),
            raw_pack_current_a=last.raw_pack_current_a,
            dt_s=elapsed_s,
            stale=True,
            stale_age_s=elapsed_s,
            qc_flags=qc,
        )
        self._append_ring_buffer(frame)
        return frame

    def stream(self, pace: bool | None = None, max_frames: int | None = None) -> Iterator[DAQFrame]:
        """Yield normalized DAQFrame objects in either 'replay' or 'live' mode."""
        use_pace = self.pace if pace is None else bool(pace)
        limit = self.max_frames if max_frames is None else max_frames
        yielded = 0
        self._stop_requested = False

        if self.mode == "replay":
            prev_frame_ts: float | None = None
            for raw in self._load_replay_records():
                if self._stop_requested:
                    break
                frame = self.normalize_record(raw)
                if frame is None:
                    continue
                if use_pace and self.replay_speed > 0.0 and prev_frame_ts is not None:
                    sleep_s = (frame.timestamp_s - prev_frame_ts) / self.replay_speed
                    if sleep_s > 0.0:
                        time.sleep(min(sleep_s, 2.0))
                prev_frame_ts = frame.timestamp_s
                yield frame
                yielded += 1
                if limit is not None and yielded >= limit:
                    break
            return

        # Live mode
        self._init_live_transport()
        last_rx_wall = time.monotonic()
        t0_wall = last_rx_wall
        try:
            while not self._stop_requested:
                raw = self._read_live_raw()
                now = time.monotonic()
                if raw is None:
                    if self._stop_requested:
                        break
                    gap_s = now - last_rx_wall
                    if self.emit_stale_on_timeout and gap_s >= self.staleness_timeout_s:
                        stale_frame = self._build_stale_watchdog_frame(gap_s)
                        if stale_frame is not None:
                            yield stale_frame
                            yielded += 1
                            if limit is not None and yielded >= limit:
                                break
                    continue

                last_rx_wall = now
                frame = self.normalize_record(raw, wall_arrival_ts=now - t0_wall)
                if frame is None:
                    continue
                yield frame
                yielded += 1
                if limit is not None and yielded >= limit:
                    break
        finally:
            self.close()
