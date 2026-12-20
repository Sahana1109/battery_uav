"""Backend service layer connecting FastAPI endpoints to NASA-only ML models, SHAP, NLP, and DB."""
from __future__ import annotations

from collections import OrderedDict
import gc
import os
import threading
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.db.models import (
    AnomalyRecord,
    BatteryInfo,
    MaintenanceRecord,
    ModelVersionRecord,
    PredictionHistory,
)
from backend.services.physics_service import (
    TS_PHYSICS_COLS,
    evaluate_battery_physics_payload,
    read_available_ts_cycles,
    read_ts_cycle_slice,
)
from src.models.model_registry import ModelRegistry
from src.utils.config import load_config, resolve_path
from src.utils.memory import get_process_rss_mb, maybe_release_unused_memory, release_unused_memory


_TS_OVERVIEW_COLS = (
    "Time",
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "soc_cycle_pct",
    "power_discharge_W",
)
_TS_HISTORY_COLS = (
    "Time",
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "power_discharge_W",
    "cum_energy_Wh",
    "soc_cycle_pct",
)
_TS_PHYSICS_COLS = TS_PHYSICS_COLS
_TS_CORE_COLS = tuple(dict.fromkeys([*_TS_OVERVIEW_COLS, *_TS_HISTORY_COLS, *_TS_PHYSICS_COLS]))
_TS_PREDICT_DISPLAY_COLS = (
    "Time",
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "power_discharge_W",
    "cum_energy_Wh",
    "horizon_time_s",
    "target_future_voltage_V",
    "target_future_current_A",
    "target_future_power_W",
    "target_remaining_energy_Wh",
    "target_future_temp_degC",
)


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if np.isnan(f) or np.isinf(f) else round(f, digits)


class NasaBatteryService:
    """Singleton NASA PCoE data, inference, SHAP, and NLP intelligence service."""

    def __init__(self) -> None:
        self.config = load_config()
        self._cloud_mode = os.getenv("DEPLOYMENT_MODE", "local").strip().lower() == "cloud"
        # Lightweight JSON response caches hold all 34 NASA batteries safely (<10 MB total).
        self._response_cache_maxsize = 64 if self._cloud_mode else 256
        # Raw waveform DataFrame cache remains tightly bounded in cloud mode.
        self._ts_cycle_cache_maxsize = 8 if self._cloud_mode else 256
        self._memory_trim_threshold_mb = float(os.getenv("MEMORY_TRIM_THRESHOLD_MB", "420"))
        # Retaining capacity + current + both TreeExplainers in cloud mode raised peak RSS
        # from 402.9 MB to 458.3 MB (too tight for Render Free 512 MB Linux containers).
        # Default to evicting those two heavy ensembles in cloud mode; opt in via env var on larger plans.
        self._keep_heavy_models_cloud = os.getenv("KEEP_HEAVY_MODELS_IN_CLOUD", "0").strip() == "1"
        self.proc_dir = resolve_path(self.config["paths"]["processed_dir"])
        self.reports_dir = resolve_path(self.config["paths"]["reports_dir"])
        self.registry = ModelRegistry()
        self._cycles: pd.DataFrame | None = None
        self._ts_feat: pd.DataFrame | None = None
        self._audit: pd.DataFrame | None = None
        self._hi_df: pd.DataFrame | None = None
        self._pack_twin: Any = None
        self._cache_lock = threading.RLock()
        self._indexed = False
        self._cycles_by_id: dict[str, pd.DataFrame] = {}
        self._ts_cycles_by_id: dict[str, list[int]] = {}
        self._ts_by_id_cyc: OrderedDict[tuple[str, int], pd.DataFrame] = OrderedDict()
        self._hi_by_id: dict[str, pd.DataFrame] = {}
        self._audit_by_id: dict[str, dict[str, Any]] = {}
        self._batteries_cache: list[dict[str, Any]] | None = None
        self._perf_cache: dict[str, Any] | None = None
        self._overview_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._history_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._predict_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._physics_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._pack_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def _lru_get(self, cache: OrderedDict[tuple[Any, ...], dict[str, Any]], key: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._cache_lock:
            val = cache.get(key)
            if val is not None:
                cache.move_to_end(key)
            return val

    def _lru_set(
        self,
        cache: OrderedDict[tuple[Any, ...], dict[str, Any]],
        key: tuple[Any, ...],
        val: dict[str, Any],
        maxsize: int | None = None,
    ) -> dict[str, Any]:
        limit = self._response_cache_maxsize if maxsize is None else maxsize
        with self._cache_lock:
            cache[key] = val
            cache.move_to_end(key)
            while len(cache) > limit:
                cache.popitem(last=False)
            return val

   
    def _ensure_indexed(self) -> None:
        """Load lightweight battery summaries and indexes only."""
        if self._indexed:
            return

        with self._cache_lock:
            if self._indexed:
                return

            cycs = self.cycles
            hi = self.hi_df
            aud = self.audit

            for bid, grp in cycs.groupby("battery_id", sort=False):
                self._cycles_by_id[str(bid)] = (
                    grp.sort_values("cycle_idx").reset_index(drop=True)
                )

            if not hi.empty:
                for bid, grp in hi.groupby("battery_id", sort=False):
                    self._hi_by_id[str(bid)] = (
                        grp.sort_values("cycle_idx").reset_index(drop=True)
                    )

            if not aud.empty:
                for r in aud.to_dict(orient="records"):
                    self._audit_by_id[str(r["battery_id"])] = r

            self._cycles = None
            self._hi_df = None
            self._audit = None
            if self._cloud_mode:
                release_unused_memory()
            self._indexed = True


    def _ts_shard_path(self, battery_id: str):
        return self.proc_dir / "nasa_ts_by_battery" / f"{battery_id}.parquet"

    def _get_available_ts_cycles(self, battery_id: str) -> list[int]:
        """Return sorted cycle indices available in a battery's time-series shard without loading waveforms."""
        self._ensure_indexed()
        bid = str(battery_id)
        with self._cache_lock:
            cached = self._ts_cycles_by_id.get(bid)
            if cached is not None:
                return cached

        available = read_available_ts_cycles(self.proc_dir, bid)
        with self._cache_lock:
            self._ts_cycles_by_id[bid] = available
        return available

    def _get_ts_cycle(
        self,
        battery_id: str,
        cycle_idx: int,
        columns: tuple[str, ...] | list[str],
    ) -> pd.DataFrame:
        """Load a single cycle slice via Parquet predicate pushdown and bounded LRU caching."""
        bid = str(battery_id)
        cyc_i = int(cycle_idx)
        req_cols = list(dict.fromkeys(columns))
        key = (bid, cyc_i)

        existing_cols: list[str] = []
        with self._cache_lock:
            cached = self._ts_by_id_cyc.get(key)
            if cached is not None:
                if all(c in cached.columns for c in req_cols):
                    self._ts_by_id_cyc.move_to_end(key)
                    return cached
                existing_cols = list(cached.columns)

        # Fetch the union of core runtime columns, previously cached columns, and requested columns
        # so overview/history/physics/pack share a single Parquet read per (battery_id, cycle_idx).
        union_cols = list(dict.fromkeys([*_TS_CORE_COLS, *existing_cols, *req_cols]))
        df = read_ts_cycle_slice(self.proc_dir, bid, cyc_i, union_cols)
        if df.empty and not self._ts_shard_path(bid).exists():
            return pd.DataFrame()

        evicted = False
        with self._cache_lock:
            self._ts_by_id_cyc[key] = df
            self._ts_by_id_cyc.move_to_end(key)
            while len(self._ts_by_id_cyc) > self._ts_cycle_cache_maxsize:
                self._ts_by_id_cyc.popitem(last=False)
                evicted = True
        if self._cloud_mode and evicted:
            import pyarrow as pa

            pa.default_memory_pool().release_unused()
        return df

    def _ensure_timeseries_indexed(self, battery_ids: list[str]) -> None:
        """Populate available cycle indices for the requested batteries without loading waveforms."""
        self._ensure_indexed()
        for battery_id in dict.fromkeys(str(bid) for bid in battery_ids):
            self._get_available_ts_cycles(battery_id)


    def warm_up(self, db_factory: Any = None, stop_event: threading.Event | None = None) -> None:
        """Pre-load parquet indexes, ML models, SHAP explainers, and default B0007 caches."""
        if stop_event and stop_event.is_set():
            return
        self._ensure_indexed()
        _ = self.registry.status_summary()
        _ = self.list_batteries()
        _ = self.get_model_performance()
        _ = self.pack_twin
        if stop_event and stop_event.is_set():
            return
        default_bid = "B0007" if "B0007" in self._cycles_by_id else (next(iter(self._cycles_by_id), None))
        if default_bid:
            self.get_battery_overview(default_bid)
            self.get_battery_history(default_bid)
            if stop_event and stop_event.is_set():
                return
            if db_factory is not None:
                db = db_factory()
                try:
                    self.predict_all(db, default_bid, horizon_cycles=10)
                finally:
                    db.close()
            if stop_event and stop_event.is_set():
                return
            self.get_battery_physics(default_bid)
            if stop_event and stop_event.is_set():
                return
            self.evaluate_pack_diagnostics(battery_id=default_bid, n_particles=600)

    @property
    def pack_twin(self):
        if self._pack_twin is None:
            from src.models.pack_twin import PackDigitalTwin

            self._pack_twin = PackDigitalTwin(registry=self.registry)
        return self._pack_twin

    @property
    def hi_df(self) -> pd.DataFrame:
        if self._hi_df is None:
            p = self.proc_dir / "nasa_hybrid_hi_dataset.parquet"
            self._hi_df = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        return self._hi_df

    @property
    def cycles(self) -> pd.DataFrame:
        if self._cycles is None:
            self._cycles = pd.read_parquet(self.proc_dir / "nasa_cycle_features.parquet")
        return self._cycles

    @property
    def ts_feat(self) -> pd.DataFrame:
        if self._ts_feat is None:
            self._ts_feat = pd.read_parquet(self.proc_dir / "nasa_ts_forecast_features.parquet")
        return self._ts_feat

    @property
    def audit(self) -> pd.DataFrame:
        if self._audit is None:
            p = self.proc_dir / "nasa_battery_audit.parquet"
            self._audit = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        return self._audit

    def seed_database(
    self,
    db: Session,
    include_model_metadata: bool = True,
) -> None:

    
        if db.query(BatteryInfo).count() == 0:
            self._ensure_indexed()
            for bid in sorted(self._cycles_by_id):
                row = next(self._cycles_by_id[bid].iloc[-1:].itertuples(index=False))
                db.add(BatteryInfo(
                    battery_id=str(row.battery_id),
                    dataset_source="nasa_pcoe",
                    split=str(row.split),
                    chemistry="Li-ion 18650 (2.0 Ah nominal)",
                    nominal_capacity_ah=2.0,
                    initial_capacity_ah=float(row.initial_cap_Ah),
                    latest_soh_nominal_pct=float(row.soh_nominal_pct),
                    latest_soh_initial_pct=float(row.soh_initial_pct),
                    is_censored=bool(row.is_censored),
                    is_crashed_cohort=bool(row.is_crashed_cohort),
                    ambient_temp_c=float(row.ambient_temperature),
                ))
            db.commit()

        if include_model_metadata and db.query(ModelVersionRecord).count() == 0:
            status = self.registry.status_summary()
            for key, info in status.items():
                if info.get("available"):
                    m = info.get("metrics", {})
                    db.add(ModelVersionRecord(
                        model_key=key,
                        model_name=str(info.get("model_name")),
                        model_version=str(info.get("model_version")),
                        trained_at=str(info.get("trained_at")),
                        test_mae=m.get("test_mae"),
                        test_rmse=m.get("test_rmse"),
                        test_r2=m.get("test_r2"),
                        conformal_coverage=m.get("conformal_coverage"),
                    ))
            db.commit()

    def _get_battery_cycles(self, battery_id: str) -> pd.DataFrame:
        self._ensure_indexed()
        sub = self._cycles_by_id.get(battery_id)
        if sub is None or sub.empty:
            raise KeyError(f"NASA battery '{battery_id}' not found.")
        return sub

    def list_batteries(self) -> list[dict[str, Any]]:
        if self._batteries_cache is not None:
            return self._batteries_cache
        self._ensure_indexed()
        out = []
        for bid in sorted(self._cycles_by_id):
            r = next(self._cycles_by_id[bid].iloc[-1:].itertuples(index=False))
            aud = self._audit_by_id.get(str(r.battery_id), {})
            out.append({
                "battery_id": r.battery_id,
                "dataset_source": "nasa_pcoe",
                "split": str(r.split),
                "ambient_temperature": float(r.ambient_temperature),
                "initial_cap_Ah": _clean_float(r.initial_cap_Ah, 4),
                "latest_cap_Ah": _clean_float(r.capacity_Ah, 4),
                "latest_soh_nominal_pct": _clean_float(r.soh_nominal_pct, 2),
                "latest_soh_initial_pct": _clean_float(r.soh_initial_pct, 2),
                "valid_cycles": int(r.cycle_idx),
                "clean_cycles": int(aud.get("clean_cycles", r.cycle_idx)),
                "aborted_cycles": int(aud.get("aborted_discharges", 0)),
                "early_voltage_cutoffs": int(aud.get("early_voltage_cutoffs", 0)),
                "partial_test_stops": int(aud.get("partial_test_stops", 0)),
                "invalid_eis_fits": int(aud.get("invalid_eis_fits", 0)),
                "is_censored": bool(r.is_censored),
                "is_crashed_cohort": bool(r.is_crashed_cohort),
                "eol_cycle_idx": int(r.eol_cycle_idx) if int(r.eol_cycle_idx) > 0 else None,
                "latest_re_mOhm": _clean_float(r.last_Re_mOhm, 2),
                "latest_rct_mOhm": _clean_float(r.last_Rct_mOhm, 2),
                "imp_ambient_temp_c": _clean_float(r.imp_ambient_temp_c, 1),
                "latest_ce_pct": _clean_float(r.coulombic_efficiency_pct, 2),
                "latest_ee_pct": _clean_float(r.energy_efficiency_pct, 2),
            })
        self._batteries_cache = out
        return out

    def get_battery_overview(self, battery_id: str, cycle_idx: int | None = None, step_index: int | None = None) -> dict[str, Any]:
        cache_key = (battery_id, cycle_idx, step_index)
        cached = self._lru_get(self._overview_cache, cache_key)
        if cached is not None:
            return cached
        cycs = self._get_battery_cycles(battery_id)
        avail = self._get_available_ts_cycles(battery_id)
        if cycle_idx is not None:
            match = cycs[cycs["cycle_idx"] == cycle_idx]
            if match.empty:
                raise KeyError(f"Cycle {cycle_idx} not found for {battery_id}.")
            row = match.iloc[0]
        else:
            row = cycs.iloc[-1]

        sel_cyc = int(row["cycle_idx"])
        ts_cyc = self._get_ts_cycle(battery_id, sel_cyc, _TS_OVERVIEW_COLS) if sel_cyc in avail else pd.DataFrame()
        if ts_cyc.empty and avail:
            ts_cyc = self._get_ts_cycle(battery_id, avail[-1], _TS_OVERVIEW_COLS)

        ts_sample = None
        if not ts_cyc.empty:
            idx = step_index if step_index is not None else len(ts_cyc) // 2
            idx = max(0, min(idx, len(ts_cyc) - 1))
            ts_sample = ts_cyc.iloc[idx]

        aud = self._audit_by_id.get(battery_id, {})
        eff_valid = bool(row["efficiency_valid"])
        eff_note = None if eff_valid else "No matched full charge->discharge pair within valid Coulombic/Energy efficiency bounds for this cycle."

        res = {
            "battery_id": battery_id,
            "dataset_source": "nasa_pcoe",
            "split": str(row["split"]),
            "chemistry": "Li-ion 18650 (2.0 Ah rated)",
            "selected_cycle_idx": sel_cyc,
            "direct_measurements": {
                "capacity_Ah": _clean_float(row["capacity_Ah"], 4),
                "initial_validated_cap_Ah": _clean_float(row["initial_cap_Ah"], 4),
                "nominal_rated_cap_Ah": 2.0,
                "voltage_V": _clean_float(ts_sample["Voltage_measured"], 4) if ts_sample is not None else _clean_float(row["start_voltage_V"], 4),
                "current_A": _clean_float(ts_sample["Current_measured"], 4) if ts_sample is not None else _clean_float(row["mean_current_A"], 4),
                "temperature_degC": _clean_float(ts_sample["Temperature_measured"], 2) if ts_sample is not None else _clean_float(row["mean_temp_degC"], 2),
                "max_cycle_temp_degC": _clean_float(row["max_temp_degC"], 2),
                "ambient_temperature_degC": _clean_float(row["ambient_temperature"], 1),
                "re_mOhm": _clean_float(row["last_Re_mOhm"], 2),
                "rct_mOhm": _clean_float(row["last_Rct_mOhm"], 2),
                "imp_ambient_temp_c": _clean_float(row["imp_ambient_temp_c"], 1),
                "cycle_idx": sel_cyc,
                "total_valid_cycles": int(cycs["cycle_idx"].max()),
                "elapsed_days": _clean_float(row["elapsed_days"], 2),
            },
            "calculated_kpis": {
                "soc_cycle_pct": _clean_float(ts_sample["soc_cycle_pct"], 1) if ts_sample is not None else None,
                "soc_note": "Within-cycle Coulomb-counted SoC relative to cycle discharge capacity." if ts_sample is not None else "Continuous waveform unavailable for this cycle.",
                "soh_initial_pct": _clean_float(row["soh_initial_pct"], 2),
                "soh_nominal_pct": _clean_float(row["soh_nominal_pct"], 2),
                "capacity_retention_pct": _clean_float(row["soh_initial_pct"], 2),
                "capacity_fade_initial_Ah": _clean_float(row["capacity_fade_initial_Ah"], 4),
                "capacity_fade_rate_pct_per_cycle": _clean_float(row["capacity_fade_rate_per_cycle"], 4),
                "actual_power_W": _clean_float(ts_sample["power_discharge_W"], 3) if ts_sample is not None else _clean_float(row["mean_power_W"], 3),
                "mean_cycle_power_W": _clean_float(row["mean_power_W"], 3),
                "total_discharge_energy_Wh": _clean_float(row["total_energy_Wh"], 3),
                "prior_charge_energy_Wh": _clean_float(row["prior_charge_Wh"], 3),
                "coulombic_efficiency_pct": _clean_float(row["coulombic_efficiency_pct"], 2) if eff_valid else None,
                "energy_efficiency_pct": _clean_float(row["energy_efficiency_pct"], 2) if eff_valid else None,
                "efficiency_note": eff_note,
                "re_growth_pct": _clean_float(row["re_growth_pct"], 2),
                "rct_growth_pct": _clean_float(row["rct_growth_pct"], 2),
            },
            "quality_and_censoring": {
                "is_clean_cycle": bool(row["is_clean_cycle"]),
                "is_crashed_cohort": bool(row["is_crashed_cohort"]),
                "is_censored": bool(row["is_censored"]),
                "eol_cycle_idx": int(row["eol_cycle_idx"]) if int(row["eol_cycle_idx"]) > 0 else None,
                "documented_eol_Ah": _clean_float(row["documented_eol_Ah"], 2),
                "documented_eol_cycle_idx": int(row["documented_eol_cycle_idx"]) if int(row["documented_eol_cycle_idx"]) > 0 else None,
                "aborted_discharges": int(aud.get("aborted_discharges", 0)),
                "early_voltage_cutoffs": int(aud.get("early_voltage_cutoffs", 0)),
                "partial_test_stops": int(aud.get("partial_test_stops", 0)),
                "invalid_eis_fits": int(aud.get("invalid_eis_fits", 0)),
                "imp_condition_warning": (
                    f"EIS measured at {row['imp_ambient_temp_c']:.0f} degC (different from standard 24 degC cohort)"
                    if pd.notna(row["imp_ambient_temp_c"]) and float(row["imp_ambient_temp_c"]) != 24.0
                    else None
                ),
            },
        }
        return self._lru_set(self._overview_cache, cache_key, res)

    def get_battery_history(self, battery_id: str, cycle_idx: int | None = None) -> dict[str, Any]:
        cache_key = (battery_id, cycle_idx)
        cached = self._lru_get(self._history_cache, cache_key)
        if cached is not None:
            return cached
        cycs = self._get_battery_cycles(battery_id)
        avail_cycles = self._get_available_ts_cycles(battery_id)

        target_cyc = cycle_idx if (cycle_idx is not None and cycle_idx in avail_cycles) else (avail_cycles[-1] if avail_cycles else None)
        ts_sub = self._get_ts_cycle(battery_id, target_cyc, _TS_HISTORY_COLS) if target_cyc is not None else pd.DataFrame()

        res = {
            "battery_id": battery_id,
            "dataset_source": "nasa_pcoe",
            "available_ts_cycles": avail_cycles,
            "selected_ts_cycle": target_cyc,
            "cycle_history": [
                {
                    "cycle_idx": int(r.cycle_idx),
                    "elapsed_days": _clean_float(r.elapsed_days, 2),
                    "capacity_Ah": _clean_float(r.capacity_Ah, 4),
                    "soh_initial_pct": _clean_float(r.soh_initial_pct, 2),
                    "soh_nominal_pct": _clean_float(r.soh_nominal_pct, 2),
                    "re_mOhm": _clean_float(r.last_Re_mOhm, 2),
                    "rct_mOhm": _clean_float(r.last_Rct_mOhm, 2),
                    "re_growth_pct": _clean_float(r.re_growth_pct, 2),
                    "rct_growth_pct": _clean_float(r.rct_growth_pct, 2),
                    "imp_ambient_temp_c": _clean_float(r.imp_ambient_temp_c, 1),
                    "mean_power_W": _clean_float(r.mean_power_W, 3),
                    "total_energy_Wh": _clean_float(r.total_energy_Wh, 3),
                    "max_temp_degC": _clean_float(r.max_temp_degC, 2),
                    "coulombic_efficiency_pct": _clean_float(r.coulombic_efficiency_pct, 2) if r.efficiency_valid else None,
                    "energy_efficiency_pct": _clean_float(r.energy_efficiency_pct, 2) if r.efficiency_valid else None,
                    "is_clean_cycle": bool(r.is_clean_cycle),
                }
                for r in cycs.itertuples(index=False)
            ],
            "cycle_timeseries": [
                {
                    "time_s": _clean_float(r.Time, 2),
                    "voltage_V": _clean_float(r.Voltage_measured, 4),
                    "current_A": _clean_float(r.Current_measured, 4),
                    "temp_degC": _clean_float(r.Temperature_measured, 2),
                    "power_W": _clean_float(r.power_discharge_W, 3),
                    "cum_energy_Wh": _clean_float(r.cum_energy_Wh, 4),
                    "soc_pct": _clean_float(r.soc_cycle_pct, 2),
                }
                for r in ts_sub.itertuples(index=False)
            ],
        }
        return self._lru_set(self._history_cache, cache_key, res)

    def predict_all(
        self,
        db: Session,
        battery_id: str,
        horizon_cycles: int = 10,
        cycle_idx: int | None = None,
        step_index: int | None = None,
        required_energy_wh: float | None = None,
    ) -> dict[str, Any]:
        req_key = round(float(required_energy_wh), 4) if required_energy_wh is not None else None
        cache_key = (battery_id, cycle_idx, int(horizon_cycles), step_index, req_key)
        cached = self._lru_get(self._predict_cache, cache_key)
        if cached is not None:
            return cached
        cycs = self._get_battery_cycles(battery_id)
        if cycle_idx is not None:
            match = cycs[cycs["cycle_idx"] == cycle_idx]
            if match.empty:
                raise KeyError(f"Cycle {cycle_idx} not found for {battery_id}.")
            row = match.iloc[0].to_dict()
        else:
            row = cycs.iloc[-1].to_dict()

        is_crashed = bool(row.get("is_crashed_cohort", False))
        rss_now = get_process_rss_mb() if (self._cloud_mode and self._keep_heavy_models_cloud) else None
        keep_heavy_models = (not self._cloud_mode) or (
            self._keep_heavy_models_cloud and (rss_now is None or rss_now < self._memory_trim_threshold_mb)
        )
        # 1. Cycle-level Health & Capacity Predictions
        cyc_feats = dict(row)
        cyc_feats["horizon_cycles"] = int(horizon_cycles)

        if is_crashed:
            soh_pred = {"available": False, "reason": "Battery belongs to B0049-B0052 software-crash cohort with corrupted records."}
            cap_pred = {"available": False, "reason": "Battery belongs to B0049-B0052 software-crash cohort with corrupted records."}
            rul_pred = {"available": False, "reason": "RUL cannot be determined reliably for the B0049-B0052 software-crash cohort."}
        else:
            from src.evaluation.explainability import predict_interval_with_shap

            soh_res, soh_shap = predict_interval_with_shap(self.registry.load("soh"), cyc_feats, top_k=6)
            soh_pred = {
                "available": True,
                "current_soh_pct": _clean_float(row["soh_initial_pct"], 2),
                "predicted_soh_pct": soh_res["prediction"],
                "lower_bound": soh_res["lower_bound"],
                "upper_bound": soh_res["upper_bound"],
                "horizon_cycles": int(horizon_cycles),
                "model_name": soh_res["model_name"],
                "model_version": soh_res["model_version"],
                "shap_explanation": soh_shap,
            }

            cap_art = self.registry.load("capacity")
            cap_res, cap_shap = predict_interval_with_shap(
                cap_art, cyc_feats, top_k=6, cache_explainer=keep_heavy_models
            )
            if not keep_heavy_models:
                del cap_art
                self.registry.evict("capacity")
                maybe_release_unused_memory(self._memory_trim_threshold_mb)
            cap_pred = {
                "available": True,
                "current_capacity_Ah": _clean_float(row["capacity_Ah"], 4),
                "initial_capacity_Ah": _clean_float(row["initial_cap_Ah"], 4),
                "predicted_capacity_Ah": cap_res["prediction"],
                "lower_bound": cap_res["lower_bound"],
                "upper_bound": cap_res["upper_bound"],
                "horizon_cycles": int(horizon_cycles),
                "model_name": cap_res["model_name"],
                "model_version": cap_res["model_version"],
                "shap_explanation": cap_shap,
            }

            eol_thresh = float(self.config["modeling"]["eol_soh_initial_threshold_pct"])
            if float(row["soh_initial_pct"]) <= eol_thresh:
                rul_pred = {
                    "available": True,
                    "already_at_eol": True,
                    "predicted_rul_cycles": 0.0,
                    "lower_bound": 0.0,
                    "upper_bound": 0.0,
                    "is_censored": bool(row.get("is_censored", False)),
                    "eol_threshold_pct": eol_thresh,
                    "reason": f"Cell has already crossed {eol_thresh:.0f}% of initial validated capacity (current {float(row['soh_initial_pct']):.1f}%).",
                }
            else:
                rul_res, rul_shap = predict_interval_with_shap(self.registry.load("rul"), cyc_feats, top_k=6)
                rul_pred = {
                    "available": True,
                    "already_at_eol": False,
                    "predicted_rul_cycles": rul_res["prediction"],
                    "lower_bound": rul_res["lower_bound"],
                    "upper_bound": rul_res["upper_bound"],
                    "is_censored": bool(row.get("is_censored", False)),
                    "eol_threshold_pct": eol_thresh,
                    "model_name": rul_res["model_name"],
                    "model_version": rul_res["model_version"],
                    "shap_explanation": rul_shap,
                }

        # 2. Operational Waveform Predictions (Voltage, Current, Power, Energy, Temperature)
        avail_op = self._get_available_ts_cycles(battery_id)
        row_cyc = int(row["cycle_idx"])
        op_cycle = row_cyc if row_cyc in avail_op else (avail_op[-1] if avail_op else None)

        op_forecast: dict[str, Any] = {"available": False, "reason": "No clean operational discharge waveform available for forecasting."}
        op_trajectory: list[dict[str, Any]] = []

        if op_cycle is not None:
            v_art = self.registry.load("voltage")
            i_art = self.registry.load("current")
            p_art = self.registry.load("power")
            e_art = self.registry.load("energy")
            t_art = self.registry.load("temperature")
            pred_cols = list(dict.fromkeys([
                *_TS_PREDICT_DISPLAY_COLS,
                *v_art["feature_cols"],
                *i_art["feature_cols"],
                *p_art["feature_cols"],
                *e_art["feature_cols"],
                *t_art["feature_cols"],
            ]))
            cyc_ts = self._get_ts_cycle(battery_id, op_cycle, pred_cols)
            idx = step_index if step_index is not None else len(cyc_ts) // 2
            idx = max(0, min(idx, len(cyc_ts) - 1))
            ts_row = cyc_ts.iloc[idx].to_dict()
            h_sec = float(ts_row.get("horizon_time_s", 115.0))

            v_res, v_shap = predict_interval_with_shap(v_art, ts_row, top_k=5)
            i_res, i_shap = predict_interval_with_shap(
                i_art, ts_row, top_k=5, cache_explainer=keep_heavy_models
            )
            p_res, p_shap = predict_interval_with_shap(p_art, ts_row, top_k=5)
            e_res, e_shap = predict_interval_with_shap(e_art, ts_row, top_k=5)
            t_res, t_shap = predict_interval_with_shap(t_art, ts_row, top_k=5)

            op_forecast = {
                "available": True,
                "cycle_idx": op_cycle,
                "step_index": idx,
                "total_steps": int(len(cyc_ts)),
                "time_s": _clean_float(ts_row["Time"], 2),
                "horizon_seconds": round(h_sec, 1),
                "voltage": {
                    "actual_now_V": _clean_float(ts_row["Voltage_measured"], 4),
                    "actual_future_V": _clean_float(ts_row["target_future_voltage_V"], 4),
                    "predicted_V": v_res["prediction"],
                    "lower_bound": v_res["lower_bound"],
                    "upper_bound": v_res["upper_bound"],
                    "model_name": v_res["model_name"],
                    "shap": v_shap,
                },
                "current": {
                    "actual_now_A": _clean_float(ts_row["Current_measured"], 4),
                    "actual_future_A": _clean_float(ts_row["target_future_current_A"], 4),
                    "predicted_A": i_res["prediction"],
                    "lower_bound": i_res["lower_bound"],
                    "upper_bound": i_res["upper_bound"],
                    "model_name": i_res["model_name"],
                    "shap": i_shap,
                },
                "power": {
                    "actual_now_W": _clean_float(ts_row["power_discharge_W"], 3),
                    "actual_future_W": _clean_float(ts_row["target_future_power_W"], 3),
                    "predicted_W": p_res["prediction"],
                    "lower_bound": p_res["lower_bound"],
                    "upper_bound": p_res["upper_bound"],
                    "model_name": p_res["model_name"],
                    "shap": p_shap,
                },
                "energy": {
                    "cumulative_delivered_Wh": _clean_float(ts_row["cum_energy_Wh"], 3),
                    "actual_remaining_Wh": _clean_float(ts_row["target_remaining_energy_Wh"], 3),
                    "predicted_remaining_Wh": e_res["prediction"],
                    "lower_bound": e_res["lower_bound"],
                    "upper_bound": e_res["upper_bound"],
                    "model_name": e_res["model_name"],
                    "shap": e_shap,
                },
                "temperature": {
                    "actual_now_degC": _clean_float(ts_row["Temperature_measured"], 2),
                    "actual_future_degC": _clean_float(ts_row["target_future_temp_degC"], 2),
                    "predicted_degC": t_res["prediction"],
                    "lower_bound": t_res["lower_bound"],
                    "upper_bound": t_res["upper_bound"],
                    "model_name": t_res["model_name"],
                    "shap": t_shap,
                },
            }

            # Sampled actual vs predicted waveform overlay across the cycle (up to 60 points)
            sample_idx = np.linspace(0, len(cyc_ts) - 1, min(60, len(cyc_ts)), dtype=int)
            sub_df = cyc_ts.iloc[sample_idx].copy()

            X_sub = sub_df[v_art["feature_cols"]]
            pv = v_art["pipeline"].predict(X_sub)
            pi = i_art["pipeline"].predict(X_sub)
            pp = np.maximum(p_art["pipeline"].predict(X_sub), 0.0)
            pe = np.maximum(e_art["pipeline"].predict(X_sub), 0.0)
            pt = t_art["pipeline"].predict(X_sub)
            if not keep_heavy_models:
                del i_art
                self.registry.evict("current")

            for k, r_ts in enumerate(sub_df.itertuples(index=False)):
                op_trajectory.append({
                    "time_s": _clean_float(r_ts.Time, 1),
                    "actual_future_voltage_V": _clean_float(r_ts.target_future_voltage_V, 4),
                    "pred_voltage_V": round(float(pv[k]), 4),
                    "actual_future_current_A": _clean_float(r_ts.target_future_current_A, 4),
                    "pred_current_A": round(float(pi[k]), 4),
                    "actual_future_power_W": _clean_float(r_ts.target_future_power_W, 3),
                    "pred_power_W": round(float(pp[k]), 3),
                    "actual_rem_energy_Wh": _clean_float(r_ts.target_remaining_energy_Wh, 3),
                    "pred_rem_energy_Wh": round(float(pe[k]), 3),
                    "actual_future_temp_degC": _clean_float(r_ts.target_future_temp_degC, 2),
                    "pred_temp_degC": round(float(pt[k]), 2),
                })

        # 3. Hybrid Anomaly Detection, SHAP Attribution, Predictive Maintenance, Readiness & NLP
        anom_art = self.registry.load("anomaly") if self.registry.is_available("anomaly") else None
        from src.models.anomaly_model import detect_anomalies
        from src.evaluation.explainability import explain_isolation_forest_anomaly
        from src.models.maintenance_engine import (
            evaluate_maintenance_status,
            evaluate_mission_readiness,
        )

        anom = detect_anomalies(row, anom_art)
        if anom_art is not None:
            anom["shap_explanation"] = explain_isolation_forest_anomaly(anom_art, row, top_k=8)
        maint = evaluate_maintenance_status(
            row,
            anom,
            predicted_soh=soh_pred.get("predicted_soh_pct") if soh_pred.get("available") else None,
        )
        readiness = evaluate_mission_readiness(
            row,
            maint,
            required_energy_wh=required_energy_wh,
            available_energy_wh=_clean_float(row.get("total_energy_Wh"), 3),
        )

        health_payload = {
            "current_soh": soh_pred.get("current_soh_pct"),
            "predicted_soh": soh_pred.get("predicted_soh_pct"),
            "prediction_horizon": horizon_cycles,
            "horizon_unit": "cycles",
            "main_factor": soh_pred.get("shap_explanation", {}).get("main_factor") if soh_pred.get("available") else None,
            "lower_bound": soh_pred.get("lower_bound"),
            "upper_bound": soh_pred.get("upper_bound"),
        }
        rul_payload = {
            "rul_unavailable_reason": (
                rul_pred.get("reason")
                if (not rul_pred.get("available") or rul_pred.get("already_at_eol"))
                else None
            ),
            "predicted_rul_cycles": rul_pred.get("predicted_rul_cycles") if rul_pred.get("available") else None,
            "current_soh_pct": _clean_float(row["soh_initial_pct"], 2),
            "eol_threshold_pct": float(self.config["modeling"]["eol_soh_initial_threshold_pct"]),
            "is_censored": bool(row.get("is_censored", False)),
            "lower_bound": rul_pred.get("lower_bound"),
            "upper_bound": rul_pred.get("upper_bound"),
        }

        op_kwargs: dict[str, Any] = {}
        if op_forecast.get("available"):
            h_s = op_forecast["horizon_seconds"]
            op_kwargs["voltage_payload"] = {
                "current_voltage_v": op_forecast["voltage"]["actual_now_V"],
                "predicted_voltage_v": op_forecast["voltage"]["predicted_V"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["voltage"]["lower_bound"],
                "upper_bound": op_forecast["voltage"]["upper_bound"],
                "main_factor": op_forecast["voltage"]["shap"]["main_factor"],
            }
            op_kwargs["current_payload"] = {
                "current_current_a": op_forecast["current"]["actual_now_A"],
                "predicted_current_a": op_forecast["current"]["predicted_A"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["current"]["lower_bound"],
                "upper_bound": op_forecast["current"]["upper_bound"],
                "main_factor": op_forecast["current"]["shap"]["main_factor"],
            }
            op_kwargs["power_payload"] = {
                "current_power_w": op_forecast["power"]["actual_now_W"],
                "predicted_power_w": op_forecast["power"]["predicted_W"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["power"]["lower_bound"],
                "upper_bound": op_forecast["power"]["upper_bound"],
                "main_factor": op_forecast["power"]["shap"]["main_factor"],
            }
            op_kwargs["energy_payload"] = {
                "cumulative_energy_wh": op_forecast["energy"]["cumulative_delivered_Wh"],
                "remaining_energy_wh": op_forecast["energy"]["predicted_remaining_Wh"],
                "lower_bound": op_forecast["energy"]["lower_bound"],
                "upper_bound": op_forecast["energy"]["upper_bound"],
            }
            op_kwargs["temperature_payload"] = {
                "current_temp_c": op_forecast["temperature"]["actual_now_degC"],
                "predicted_temp_c": op_forecast["temperature"]["predicted_degC"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["temperature"]["lower_bound"],
                "upper_bound": op_forecast["temperature"]["upper_bound"],
            }

        from src.nlp.explanation_engine import generate_battery_intelligence_brief

        brief = generate_battery_intelligence_brief(
            health_payload=health_payload,
            rul_payload=rul_payload,
            anomaly_result=anom,
            maintenance_result=maint,
            readiness_result=readiness,
            **op_kwargs,
        )

        # Log prediction & maintenance events into SQLite
        if soh_pred.get("available"):
            db.add(PredictionHistory(
                battery_id=battery_id,
                prediction_type="soh",
                model_name=str(soh_pred["model_name"]),
                model_version=str(soh_pred["model_version"]),
                horizon_value=float(horizon_cycles),
                horizon_unit="cycles",
                predicted_value=float(soh_pred["predicted_soh_pct"]),
                lower_bound=soh_pred["lower_bound"],
                upper_bound=soh_pred["upper_bound"],
                explanation_text=brief["sections"]["battery_health"]["text"],
            ))
        if op_forecast.get("available"):
            db.add(PredictionHistory(
                battery_id=battery_id,
                prediction_type="power",
                model_name=str(op_forecast["power"]["model_name"]),
                model_version="2.0.0",
                horizon_value=float(op_forecast["horizon_seconds"]),
                horizon_unit="seconds",
                predicted_value=float(op_forecast["power"]["predicted_W"]),
                lower_bound=op_forecast["power"]["lower_bound"],
                upper_bound=op_forecast["power"]["upper_bound"],
                actual_value=op_forecast["power"]["actual_future_W"],
                explanation_text=brief["sections"]["power_consumption"]["text"],
            ))
        for f in anom["findings"]:
            db.add(AnomalyRecord(
                battery_id=battery_id,
                category=f["category"],
                severity=f["severity"],
                code=f["code"],
                detail=f["detail"],
                statistical_score=anom.get("statistical_anomaly_score"),
            ))
        db.add(MaintenanceRecord(
            battery_id=battery_id,
            maintenance_status=maint["status"],
            readiness_status=readiness["readiness_status"],
            reason=maint["reason"],
            suggested_action=maint["action"],
        ))
        db.commit()

        res = {
            "battery_id": battery_id,
            "dataset_source": "nasa_pcoe",
            "soh_forecast": soh_pred,
            "capacity_forecast": cap_pred,
            "rul_forecast": rul_pred,
            "operational_forecast": op_forecast,
            "operational_trajectory": op_trajectory,
            "anomaly": anom,
            "maintenance": maint,
            "readiness": readiness,
            "intelligence_brief": brief,
        }
        if self._cloud_mode:
            maybe_release_unused_memory(self._memory_trim_threshold_mb)
        return self._lru_set(self._predict_cache, cache_key, res)

    def get_model_performance(self) -> dict[str, Any]:
        if self._perf_cache is not None:
            return self._perf_cache
        comp_path = self.reports_dir / "nasa_model_comparison.csv"
        comparison = pd.read_csv(comp_path).where(lambda d: d.notna(), None).to_dict(orient="records") if comp_path.exists() else []
        res = {
            "dataset_source": "nasa_pcoe",
            "models": self.registry.status_summary(),
            "comparison_table": comparison,
        }
        self._perf_cache = res
        return res

    def get_battery_physics(self, battery_id: str, cycle_idx: int | None = None, n_particles: int = 800) -> dict[str, Any]:
        """Run 2RC-ECM + EKF SoC/SoP + Coulomb drift + Hybrid SoH NN (with SHAP) + Particle Filter RUL."""
        cache_key = (battery_id, cycle_idx, int(n_particles))
        cached = self._lru_get(self._physics_cache, cache_key)
        if cached is not None:
            return cached
        cycs = self._get_battery_cycles(battery_id)
        out = evaluate_battery_physics_payload(
            battery_id=battery_id,
            cycs=cycs,
            hi_bat=self._hi_by_id.get(battery_id),
            avail_cyc=self._get_available_ts_cycles(battery_id),
            ts_loader=lambda cyc: self._get_ts_cycle(battery_id, cyc, _TS_PHYSICS_COLS),
            pack_twin=self.pack_twin,
            config=self.config,
            cycle_idx=cycle_idx,
            n_particles=n_particles,
        )
        if self._cloud_mode:
            maybe_release_unused_memory(self._memory_trim_threshold_mb)
        return self._lru_set(self._physics_cache, cache_key, out)

    def evaluate_pack_diagnostics(
        self,
        fault_type: str = "nominal",
        target_cell: str = "C4",
        n_particles: int = 800,
        battery_id: str | None = None,
        cycle_idx: int | None = None,
    ) -> dict[str, Any]:
        """Assemble a 4S UAV pack anchored on regime-matched NASA peers (C1-C3) + active battery/cycle (C4)."""
        cache_key = (fault_type, target_cell, int(n_particles), battery_id, cycle_idx)
        cached = self._lru_get(self._pack_cache, cache_key)
        if cached is not None:
            return cached

        requested_bid = battery_id
        c4_bid = battery_id if battery_id else "B0018"
        c4_cycs = self._get_battery_cycles(c4_bid)
        quarantine_notice: str | None = None
        if bool(c4_cycs.iloc[-1].get("is_crashed_cohort", False)) or not self._get_available_ts_cycles(c4_bid):
            c4_bid = "B0018"
            c4_cycs = self._get_battery_cycles(c4_bid)
            if requested_bid:
                quarantine_notice = (
                    f"Selected cell {requested_bid} belongs to NASA B0049-B0052 software-crash cohort "
                    f"(or lacks clean continuous waveforms); C4 substituted with {c4_bid}."
                )

        # Match C1-C3 peer cohort to C4's ambient temperature regime when clean sibling cells exist
        c4_amb = float(c4_cycs["ambient_temperature"].median())
        if c4_amb <= 10.0:
            cohort_pool = ("B0053", "B0054", "B0055", "B0056", "B0045", "B0047")
        elif c4_amb >= 35.0:
            cohort_pool = ("B0029", "B0030", "B0031", "B0032", "B0039")
        else:
            cohort_pool = ("B0005", "B0006", "B0007", "B0018")
        peers: list[str] = []
        for b in cohort_pool:
            if b != c4_bid and self._get_available_ts_cycles(b):
                peers.append(b)
                if len(peers) == 3:
                    break
        if len(peers) < 3:
            for b in ("B0005", "B0006", "B0007", "B0018"):
                if b != c4_bid and b not in peers and self._get_available_ts_cycles(b):
                    peers.append(b)
                    if len(peers) == 3:
                        break
        peers = peers[:3]

        pack_source_map = {"C1": peers[0], "C2": peers[1], "C3": peers[2], "C4": c4_bid}
        pack_cycle_map: dict[str, int] = {}
        ts_map: dict[str, pd.DataFrame] = {}
        cyc_map: dict[str, pd.DataFrame] = {}

        # Determine C4 target cycle & normalized life progress so C1-C3 stay in sync
        c4_clean_all = c4_cycs[c4_cycs["is_clean_cycle"]].sort_values("cycle_idx")
        c4_max_cyc = max(1, int(c4_clean_all.iloc[-1]["cycle_idx"]))
        if cycle_idx is not None:
            c4_sub = c4_clean_all[c4_clean_all["cycle_idx"] <= cycle_idx]
            c4_target_cyc = int(c4_sub.iloc[-1]["cycle_idx"]) if not c4_sub.empty else int(c4_clean_all.iloc[0]["cycle_idx"])
        elif battery_id:
            c4_target_cyc = c4_max_cyc
        else:
            c4_target_cyc = min(10, c4_max_cyc)
        c4_life_frac = min(1.0, max(0.05, c4_target_cyc / c4_max_cyc))

        for cell_id, bid in pack_source_map.items():
            cycs = self._get_battery_cycles(bid)
            avail_ts_cycles = self._get_available_ts_cycles(bid)
            clean_all = cycs[cycs["is_clean_cycle"]].sort_values("cycle_idx")
            max_bat_cyc = max(1, int(clean_all.iloc[-1]["cycle_idx"]))

            if cell_id == "C4":
                target_cyc = c4_target_cyc
            else:
                target_cyc = max(1, min(max_bat_cyc, int(round(c4_life_frac * max_bat_cyc))))

            if avail_ts_cycles and target_cyc not in avail_ts_cycles:
                le = [c for c in avail_ts_cycles if c <= target_cyc]
                target_cyc = le[-1] if le else avail_ts_cycles[0]

            clean_cycs = clean_all[clean_all["cycle_idx"] <= target_cyc]
            if clean_cycs.empty:
                clean_cycs = clean_all.head(1)

            ts_bat = self._get_ts_cycle(bid, target_cyc, _TS_PHYSICS_COLS).copy()
            # Trim trailing post-discharge relaxation rest & deep lab cutoff tail (< 2.95 V)
            if len(ts_bat) >= 40:
                act_idx = np.where(ts_bat["Current_measured"].abs() >= 0.15)[0]
                if len(act_idx) >= 30:
                    ts_bat = ts_bat.iloc[: int(act_idx[-1]) + 1].reset_index(drop=True)
                above = ts_bat[ts_bat["Voltage_measured"] >= 2.95]
                if len(above) >= max(30, int(0.80 * len(ts_bat))):
                    ts_bat = above.reset_index(drop=True)

            ts_map[cell_id] = ts_bat
            cyc_map[cell_id] = clean_cycs.reset_index(drop=True)
            pack_cycle_map[cell_id] = int(target_cyc)

        fault_meta: dict[str, Any] = {"fault_type": "nominal", "target_cell": None}
        if fault_type != "nominal":
            from tests.fault_injector import inject_fault_into_pack

            ts_map, cyc_map, fault_meta = inject_fault_into_pack(
                ts_map,
                cyc_map,
                fault_type=fault_type,
                target_cell=target_cell,
            )

        out = self.pack_twin.evaluate_pack(
            cell_timeseries_map=ts_map,
            cell_cycles_map=cyc_map,
            n_particles=n_particles,
            coulomb_drift_threshold_pct=float(self.config["modeling"].get("ekf_coulomb_drift_threshold_pct", 12.0)),
        )
        if out.get("pack_shap_attribution", {}).get("available"):
            fc = out["pack_shap_attribution"]["focus_cell_id"]
            out["pack_shap_attribution"]["focus_battery_id"] = pack_source_map.get(fc)
        pack_res = {
            "dataset_source": "nasa_pcoe",
            "pack_cell_mapping": pack_source_map,
            "pack_cycle_mapping": pack_cycle_map,
            "quarantine_notice": quarantine_notice,
            "fault_injection": fault_meta,
            **out,
        }
        return self._lru_set(self._pack_cache, cache_key, pack_res)
