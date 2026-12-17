"use client";

import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Radio,
  ShieldAlert,
} from "lucide-react";
import type {
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  DaqStatusResponse,
  PackEvaluateResponse,
  PredictionResponse,
} from "@/lib/types";
import { cx, fmt, resolveEffectiveSoh, type Tone } from "@/lib/ui";
import { Badge, Card } from "./primitives";

function OverviewTile({
  label,
  value,
  unit,
  onClick,
}: {
  label: string;
  value: string;
  unit?: string;
  onClick?: () => void;
}) {
  const inner = (
    <div className="flex h-full flex-col justify-between rounded-[9px] border border-line bg-surface p-3 text-left transition hover:border-ink/30">
      <div className="text-[14.5px] font-bold leading-snug text-ink">{label}</div>
      <div className="mt-2 flex items-baseline gap-1">
        <span className="num text-[21px] font-semibold leading-6 text-ink">{value}</span>
        {unit ? <span className="text-xs text-ink-mute">{unit}</span> : null}
      </div>
    </div>
  );

  if (onClick) {
    return (
      <button type="button" onClick={onClick} className="h-full w-full text-left">
        {inner}
      </button>
    );
  }
  return inner;
}

export function BatteryOverview({
  overview,
  pred,
  physics,
  pack,
  daq,
  onSelectWeakestCell,
}: {
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
  physics: BatteryPhysicsResponse | null;
  pack: PackEvaluateResponse | null;
  daq: DaqStatusResponse | null;
  onSelectWeakestCell?: (cellId: string) => void;
}) {

  const liveActive = Boolean(daq?.health_state && daq.source_mode !== "disconnected");
  const liveState = liveActive ? daq?.health_state ?? null : null;

  // Resolve overall Green / Amber / Red condition honestly
  let overallTone: Tone = "neutral";
  let conditionTitle = "LOADING TELEMETRY";
  let conditionSub = "";

  if (liveState) {
    overallTone = liveState.status === "red" ? "coral" : liveState.status === "amber" ? "amber" : "sage";
    conditionTitle =
      liveState.status === "red"
        ? "RED · CRITICAL CONDITION"
        : liveState.status === "amber"
          ? "AMBER · NEEDS ATTENTION"
          : "GREEN · HEALTHY / SAFE";
    conditionSub =
      liveState.status === "red"
        ? (liveState.reasons_red[0] ?? "Critical electrical, thermal, or health threshold breached — stop operation.")
        : liveState.status === "amber"
          ? (liveState.reasons_amber[0] ?? "Elevated stress or parameter drift detected — inspect flagged cell.")
          : "All pack cells operating within nominal safety limits.";
  } else if (overview && pred) {
    const { value: effSoh } = resolveEffectiveSoh(
      overview.calculated_kpis.soh_initial_pct,
      overview.calculated_kpis.soh_nominal_pct,
    );
    const hasCrit =
      overview.quality_and_censoring.is_crashed_cohort ||
      pred.maintenance.status === "Engineering Review Required" ||
      (effSoh !== null && effSoh < 75);
    const hasWarn =
      pred.anomaly.is_anomalous ||
      pred.maintenance.status !== "Normal" ||
      (effSoh !== null && effSoh < 85);

    if (hasCrit) {
      overallTone = "coral";
      conditionTitle = "RED · CRITICAL CONDITION";
      conditionSub =
        pred.maintenance.detected_issue ||
        (pred.anomaly.is_anomalous
          ? "Confirmed thermal, resistance, or rapid capacity-drop anomaly"
          : "Critical capacity fade or internal resistance threshold breached");
    } else if (hasWarn) {
      overallTone = "amber";
      conditionTitle = "AMBER · WARNING / NEEDS ATTENTION";
      conditionSub =
        pred.maintenance.detected_issue ||
        "Early degradation or parameter drift detected — monitor cell closely";
    } else {
      overallTone = "sage";
      conditionTitle = "GREEN · SAFE / HEALTHY";
      conditionSub = "Operating within nominal health, thermal, and resistance limits";
    }
  }

  // Extract values honoring Measured vs Derived vs Predicted distinction
  const m = overview?.direct_measurements;
  const k = overview?.calculated_kpis;
  const { value: cellSoh } = resolveEffectiveSoh(k?.soh_initial_pct ?? null, k?.soh_nominal_pct ?? null);

  const sohDisplay = liveState
    ? fmt(liveState.soh.soh_combined_pct, 1)
    : fmt(cellSoh, 1);

  const socDisplay = liveState
    ? fmt(liveState.pack.soc_ekf_pct, 1)
    : physics?.available && physics.ecm_ekf
      ? fmt(physics.ecm_ekf.soc_ekf_mid_pct, 1)
      : fmt(k?.soc_cycle_pct, 1);

  const resDisplay = liveState
    ? `${fmt(liveState.pack.rdc_mean_ohm * 1000, 1)}`
    : m?.re_mOhm !== null && m?.re_mOhm !== undefined
      ? `${fmt(m.re_mOhm, 1)} / ${fmt(m.rct_mOhm, 1)}`
      : "Unavailable";

  const tempDisplay = liveState
    ? fmt(Math.max(...liveState.cells.map((c) => c.temp_c)), 1)
    : fmt(m?.temperature_degC, 1);

  const weakestId = liveState
    ? liveState.pack.weakest_cell_id
    : pack?.weakest_rul_cell ?? overview?.battery_id ?? "—";

  const sopValue = liveState
    ? `${fmt(liveState.pack.sop_discharge_kw, 3)}`
    : pack
      ? `${fmt(pack.pack_sop_discharge_kw, 3)}`
      : physics?.available && physics.ecm_ekf
        ? `${fmt(physics.ecm_ekf.sop_discharge_mid_w / 1000, 3)}`
        : "Unavailable";

  const enduranceValue = liveState
    ? `${fmt(liveState.pack.estimated_endurance_min, 1)}`
    : pack?.pack_telemetry_frames?.length
      ? `${fmt(pack.pack_telemetry_frames[pack.pack_telemetry_frames.length - 1].estimated_endurance_min, 1)}`
      : "Unavailable";

  const overviewTiles: {
    key: string;
    label: string;
    tag: "Measured" | "Derived" | "Predicted";
    value: string;
    unit?: string;
    onClick?: () => void;
  }[] = [
    {
      key: "soh",
      label: "Battery Health",
      tag: liveState ? "Predicted" : "Derived",
      value: sohDisplay,
      unit: sohDisplay !== "Unavailable" ? "%" : undefined,
    },
    {
      key: "soc",
      label: "Remaining Charge",
      tag: "Derived",
      value: socDisplay,
      unit: socDisplay !== "Unavailable" ? "%" : undefined,
    },
    {
      key: "dcir",
      label: "Resistance",
      tag: liveState ? "Derived" : "Measured",
      value: resDisplay,
      unit: resDisplay !== "Unavailable" ? "mΩ" : undefined,
    },
    {
      key: "temp",
      label: "Surface Temperature",
      tag: "Measured",
      value: tempDisplay,
      unit: tempDisplay !== "Unavailable" ? "°C" : undefined,
    },
    {
      key: "weakest",
      label: "Weakest Cell",
      tag: "Derived",
      value: weakestId,
      onClick: onSelectWeakestCell && weakestId !== "—" ? () => onSelectWeakestCell(weakestId) : undefined,
    },
    {
      key: "sop",
      label: "Available Power",
      tag: "Derived",
      value: sopValue,
      unit: sopValue !== "Unavailable" ? "kW" : undefined,
    },
    {
      key: "endurance",
      label: "Est. Endurance",
      tag: "Predicted",
      value: enduranceValue,
      unit: enduranceValue !== "Unavailable" ? "min" : undefined,
    },
  ];
  const derivedTiles = overviewTiles.filter((t) => t.tag === "Derived");
  const measuredAndPredictedTiles = overviewTiles.filter((t) => t.tag !== "Derived");

  // Honest connection mode & error status (only show mode badge when live/replay stream is active)
  const isHardware = Boolean(daq?.is_live_hardware);
  const streamActive = Boolean(daq && daq.source_mode !== "disconnected");
  const modeLabel = isHardware
    ? "LIVE HARDWARE DAQ"
    : daq?.source_mode === "replay_demo"
      ? `REPLAY / DEMO STREAM · ${daq.replay_speed}×`
      : null;

  return (
    <Card>
      {/* Top Status Banner */}
      <div
        className={cx(
          "flex flex-wrap items-center justify-between gap-3 border-b px-4 py-3",
          overallTone === "coral"
            ? "border-coral-line bg-coral-bg text-coral-fg"
            : overallTone === "amber"
              ? "border-amber-line bg-amber-bg text-amber-fg"
              : overallTone === "sage"
                ? "border-sage-line bg-sage-bg text-sage-fg"
                : "border-line bg-canvas text-ink-2",
        )}
      >
        <div className="flex items-center gap-3">
          {overallTone === "coral" ? (
            <AlertOctagon size={26} className="shrink-0" aria-hidden />
          ) : overallTone === "amber" ? (
            <ShieldAlert size={26} className="shrink-0" aria-hidden />
          ) : (
            <CheckCircle2 size={26} className="shrink-0" aria-hidden />
          )}
          <div>
            <div className="text-[18px] font-extrabold leading-tight tracking-[0.06em] sm:text-[20px]">
              {conditionTitle}
            </div>
            {conditionSub ? <p className="mt-0.5 text-[14px] font-medium">{conditionSub}</p> : null}
          </div>
        </div>

        {streamActive ? (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {modeLabel ? (
              <Badge tone={isHardware ? "sage" : "amber"} className="gap-1.5">
                <Radio size={12} aria-hidden />
                {modeLabel}
              </Badge>
            ) : null}
            {daq?.stale ? (
              <Badge tone="coral" className="gap-1">
                <AlertTriangle size={12} aria-hidden />
                STALE DATA · {fmt(daq.stale_age_s, 1)} s
              </Badge>
            ) : daq?.last_update_iso ? (
              <Badge tone="neutral">
                Updated: {new Date(daq.last_update_iso).toLocaleTimeString()}
              </Badge>
            ) : null}
          </div>
        ) : null}
      </div>

      {/* Grouped Pack Overview: Derived vs. Measured & Predicted */}
      <div className="grid grid-cols-1 gap-3 p-3.5 lg:grid-cols-12">
        <div className="rounded-[10px] border border-sky-fg/30 bg-sky-bg/40 p-3 lg:col-span-7">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="inline-flex items-center rounded-[6px] border border-sky-fg/35 bg-sky-bg px-3 py-1 text-[13px] font-extrabold uppercase tracking-[0.06em] text-sky-fg shadow-xs">
              Derived
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            {derivedTiles.map((t) => (
              <OverviewTile key={t.key} label={t.label} value={t.value} unit={t.unit} onClick={t.onClick} />
            ))}
          </div>
        </div>

        <div className="rounded-[10px] border border-amber-line bg-amber-bg/35 p-3 lg:col-span-5">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="inline-flex items-center rounded-[6px] border border-amber-line bg-amber-bg px-3 py-1 text-[13px] font-extrabold uppercase tracking-[0.06em] text-amber-fg shadow-xs">
              Measured &amp; Predicted
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            {measuredAndPredictedTiles.map((t) => (
              <OverviewTile key={t.key} label={t.label} value={t.value} unit={t.unit} onClick={t.onClick} />
            ))}
          </div>
        </div>
      </div>
    </Card>
  );
}
