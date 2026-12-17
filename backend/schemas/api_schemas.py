"""Pydantic request schemas for NASA Battery Intelligence FastAPI routes."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictCycleRequest(BaseModel):
    battery_id: str = Field(..., min_length=1, description="NASA battery ID (e.g. B0005)")
    horizon_cycles: int = Field(default=10, ge=5, le=30, description="Forecast horizon in cycles (5, 10, 20, or 30)")
    cycle_idx: int | None = Field(default=None, ge=1, description="Specific cycle index (defaults to latest)")
    step_index: int | None = Field(default=None, ge=0, description="Sample index within discharge cycle")
    required_energy_wh: float | None = Field(default=None, ge=0.0, description="Optional mission energy requirement (Wh)")


class PredictOperationalRequest(BaseModel):
    battery_id: str = Field(..., min_length=1)
    cycle_idx: int | None = Field(default=None, ge=1)
    step_index: int | None = Field(default=None, ge=0)
    override_features: dict[str, float] | None = Field(default=None)


class ExplanationRequest(BaseModel):
    category: str = Field(..., min_length=1)
    payload: dict


class PackEvaluateRequest(BaseModel):
    fault_type: str = Field(default="nominal", description="nominal | coulomb_drift | resistance_surge | thermal_excursion | accelerated_fade")
    target_cell: str = Field(default="C4", description="Target cell ID (C1..C4) for synthetic fault injection")
    n_particles: int = Field(default=800, ge=500, le=1000)
    battery_id: str | None = Field(default=None, description="Optional selected NASA battery ID mapped to C4")
    cycle_idx: int | None = Field(default=None, ge=1, description="Optional cycle index for selected battery C4")


class DaqStartRequest(BaseModel):
    mode: str = Field(default="replay", description="live | replay")
    transport: str = Field(default="udp", description="udp | serial | can | nidaqmx | queue")
    host: str = Field(default="127.0.0.1")
    udp_port: int = Field(default=14550, ge=1, le=65535)
    port: str | None = Field(default=None, description="Serial port e.g. COM4")
    baudrate: int = Field(default=115200, ge=1200)
    can_channel: str = Field(default="can0")
    file_path: str | None = Field(default=None, description="Optional .csv, .parquet, or .tdms file path for replay")
    replay_speed: float = Field(default=1.0, ge=0.5, le=20.0)


class DaqIngestRequest(BaseModel):
    timestamp_s: float
    Ipack: float
    Vc1: float
    Vc2: float
    Vc3: float
    Vc4: float
    Vc5: float | None = None
    Vc6: float | None = None
    Vpack: float | None = None
    Tc1: float = 25.0
    Tc2: float | None = None
    Tc3: float | None = None
    Tc4: float | None = None
    Tfet: float | None = None
    Tamb: float | None = 25.0
    BAL_STAT: int = 0
    FAULT_REG: int = 0
    cycle_idx: int = 1
