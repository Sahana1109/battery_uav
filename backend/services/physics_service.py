"""Standalone physics & hybrid-NN diagnostic service (2RC-ECM/EKF, Hybrid SoH NN + SHAP, Particle Filter RUL)."""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import threading
from typing import Any, Callable

import pandas as pd

from src.utils.config import load_config, resolve_path
from src.utils.memory import maybe_release_unused_memory, release_unused_memory


TS_PHYSICS_COLS = (
    "Time",
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "cycle_capacity_Ah",
    "soc_cycle_pct",
)


def read_available_ts_cycles(proc_dir: Path, battery_id: str) -> list[int]:
    """Read sorted available cycle indices from a battery's time-series Parquet shard."""
    path = proc_dir / "nasa_ts_by_battery" / f"{battery_id}.parquet"
    if not path.exists():
        return []
    df_idx = pd.read_parquet(path, columns=["cycle_idx"])
    if df_idx.empty:
        return []
    return sorted(int(c) for c in df_idx["cycle_idx"].unique())


def read_ts_cycle_slice(
    proc_dir: Path,
    battery_id: str,
    cycle_idx: int,
    columns: tuple[str, ...] | list[str],
) -> pd.DataFrame:
    """Read a single discharge cycle slice via Parquet predicate pushdown and column projection."""
    path = proc_dir / "nasa_ts_by_battery" / f"{battery_id}.parquet"
    if not path.exists():
        return pd.DataFrame()
    req_cols = list(dict.fromkeys(columns))
    df = pd.read_parquet(
        path,
        columns=req_cols,
        filters=[("cycle_idx", "=", int(cycle_idx))],
    )
    if not df.empty and "Time" in df.columns:
        df = df.sort_values("Time").reset_index(drop=True)
    return df


def evaluate_battery_physics_payload(
    *,
    battery_id: str,
    cycs: pd.DataFrame,
    hi_bat: pd.DataFrame | None,
    avail_cyc: list[int],
    ts_loader: Callable[[int], pd.DataFrame],
    pack_twin: Any,
    config: dict[str, Any],
    cycle_idx: int | None = None,
    n_particles: int = 800,
) -> dict[str, Any]:
    """Compute 2RC-ECM + EKF, Hybrid SoH NN + SHAP, and Particle Filter RUL payload."""
    if bool(cycs.iloc[-1].get("is_crashed_cohort", False)):
        return {
            "battery_id": battery_id,
            "available": False,
            "reason": "Battery belongs to B0049-B0052 software-crash cohort.",
        }

    clean_cycs = cycs[cycs["is_clean_cycle"]].sort_values("cycle_idx")
    if cycle_idx is not None:
        clean_cycs = clean_cycs[clean_cycs["cycle_idx"] <= cycle_idx]
    if clean_cycs.empty:
        raise KeyError(f"No clean cycles available for {battery_id}.")

    if not avail_cyc:
        raise KeyError(f"No clean discharge waveform available for {battery_id}.")
    target_cyc = int(clean_cycs.iloc[-1]["cycle_idx"])
    if target_cyc not in avail_cyc:
        target_cyc = (
            max(c for c in avail_cyc if c <= target_cyc)
            if any(c <= target_cyc for c in avail_cyc)
            else avail_cyc[-1]
        )

    ts_cyc = ts_loader(target_cyc)
    hi_sub = (
        hi_bat[hi_bat["cycle_idx"] <= target_cyc]
        if hi_bat is not None and not hi_bat.empty
        else pd.DataFrame()
    )
    res = pack_twin.evaluate_cell_physics(
        ts_cycle=ts_cyc,
        cycles_history=clean_cycs,
        hi_history=hi_sub,
        n_particles=n_particles,
        coulomb_drift_threshold_pct=float(
            config["modeling"].get("ekf_coulomb_drift_threshold_pct", 12.0)
        ),
    )
    return {
        "battery_id": battery_id,
        "cycle_idx": target_cyc,
        "available": True,
        **res,
    }


class PhysicsBatteryService:
    """Memory-isolated service for /api/battery/{id}/physics without tabular ML or DB dependencies."""

    def __init__(self) -> None:
        self.config = load_config()
        self._cloud_mode = os.getenv("DEPLOYMENT_MODE", "local").strip().lower() == "cloud"
        # Lightweight physics JSON payloads (~5 KB each) safely fit all 34 batteries in memory.
        self._cache_maxsize = 64 if self._cloud_mode else 256
        # Raw waveform DataFrame cache stays tightly bounded in cloud mode.
        self._ts_cache_maxsize = 8 if self._cloud_mode else 256
        self.proc_dir = resolve_path(self.config["paths"]["processed_dir"])
        self._lock = threading.RLock()
        self._indexed = False
        self._cycles_by_id: dict[str, pd.DataFrame] = {}
        self._hi_by_id: dict[str, pd.DataFrame] = {}
        self._ts_cycles_by_id: dict[str, list[int]] = {}
        self._ts_by_id_cyc: OrderedDict[tuple[str, int], pd.DataFrame] = OrderedDict()
        self._physics_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._pack_twin: Any = None

    @property
    def pack_twin(self) -> Any:
        if self._pack_twin is None:
            from src.models.pack_twin import PackDigitalTwin

            self._pack_twin = PackDigitalTwin()
        return self._pack_twin

    def _ensure_indexed(self) -> None:
        if self._indexed:
            return
        with self._lock:
            if self._indexed:
                return
            cycs = pd.read_parquet(self.proc_dir / "nasa_cycle_features.parquet")
            for bid, grp in cycs.groupby("battery_id", sort=False):
                self._cycles_by_id[str(bid)] = grp.sort_values("cycle_idx").reset_index(drop=True)
            del cycs

            hi_path = self.proc_dir / "nasa_hybrid_hi_dataset.parquet"
            if hi_path.exists():
                hi = pd.read_parquet(hi_path)
                for bid, grp in hi.groupby("battery_id", sort=False):
                    self._hi_by_id[str(bid)] = grp.sort_values("cycle_idx").reset_index(drop=True)
                del hi

            if self._cloud_mode:
                import pyarrow as pa

                pa.default_memory_pool().release_unused()
                release_unused_memory()
            self._indexed = True

    def _get_available_ts_cycles(self, battery_id: str) -> list[int]:
        self._ensure_indexed()
        bid = str(battery_id)
        with self._lock:
            cached = self._ts_cycles_by_id.get(bid)
            if cached is not None:
                return cached
        avail = read_available_ts_cycles(self.proc_dir, bid)
        with self._lock:
            self._ts_cycles_by_id[bid] = avail
        return avail

    def _get_ts_cycle(self, battery_id: str, cycle_idx: int) -> pd.DataFrame:
        bid = str(battery_id)
        cyc_i = int(cycle_idx)
        key = (bid, cyc_i)
        with self._lock:
            cached = self._ts_by_id_cyc.get(key)
            if cached is not None:
                self._ts_by_id_cyc.move_to_end(key)
                return cached
        df = read_ts_cycle_slice(self.proc_dir, bid, cyc_i, TS_PHYSICS_COLS)
        evicted = False
        with self._lock:
            self._ts_by_id_cyc[key] = df
            self._ts_by_id_cyc.move_to_end(key)
            while len(self._ts_by_id_cyc) > self._ts_cache_maxsize:
                self._ts_by_id_cyc.popitem(last=False)
                evicted = True
        if self._cloud_mode and evicted:
            import pyarrow as pa

            pa.default_memory_pool().release_unused()
        return df

    def get_battery_physics(
        self,
        battery_id: str,
        cycle_idx: int | None = None,
        n_particles: int = 800,
    ) -> dict[str, Any]:
        """Run 2RC-ECM + EKF SoC/SoP + Coulomb drift + Hybrid SoH NN (with SHAP) + Particle Filter RUL."""
        cache_key = (battery_id, cycle_idx, int(n_particles))
        with self._lock:
            cached = self._physics_cache.get(cache_key)
            if cached is not None:
                self._physics_cache.move_to_end(cache_key)
                return cached

        self._ensure_indexed()
        cycs = self._cycles_by_id.get(battery_id)
        if cycs is None or cycs.empty:
            raise KeyError(f"NASA battery '{battery_id}' not found.")

        out = evaluate_battery_physics_payload(
            battery_id=battery_id,
            cycs=cycs,
            hi_bat=self._hi_by_id.get(battery_id),
            avail_cyc=self._get_available_ts_cycles(battery_id),
            ts_loader=lambda cyc: self._get_ts_cycle(battery_id, cyc),
            pack_twin=self.pack_twin,
            config=self.config,
            cycle_idx=cycle_idx,
            n_particles=n_particles,
        )
        if self._cloud_mode:
            maybe_release_unused_memory()

        with self._lock:
            self._physics_cache[cache_key] = out
            self._physics_cache.move_to_end(cache_key)
            while len(self._physics_cache) > self._cache_maxsize:
                self._physics_cache.popitem(last=False)
        return out
