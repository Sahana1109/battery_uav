"use client";

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertOctagon,
  CheckCircle2,
  Flame,
  Pause,
  Play,
  Radio,
  RotateCcw,
  ShieldAlert,
  ShieldQuestion,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { evaluatePack } from "@/lib/api";
import { humanizeDiagnosticCode, humanizeFaultScenario } from "@/lib/labels";
import type {
  BatteryListItem,
  PackEvaluateResponse,
  PackTelemetryCellFrame,
  PackTelemetryFrame,
} from "@/lib/types";
import { cx, fmt } from "@/lib/ui";
import { Badge, Card, CardHeader, Dot } from "./primitives";

const FAULT_OPTIONS = [
  { id: "nominal", label: "Nominal", desc: "Baseline clean 4S NASA replay" },
  { id: "coulomb_drift", label: "Coulomb Drift", desc: "+0.55 A current-sensor offset" },
  { id: "resistance_surge", label: "Resistance Surge", desc: "+0.28 Ω tab/weld sag fault" },
  { id: "thermal_excursion", label: "Thermal Excursion", desc: "+22 °C duct blockage ramp" },
  { id: "accelerated_fade", label: "Accelerated Fade", desc: "Knee-point capacity fade" },
] as const;

const SPEED_OPTIONS = [1, 5, 10] as const;

export interface FaultLogEntry {
  id: string;
  timestamp: string;
  mode: "live" | "replay";
  t_s: number | null;
  fault_scenario: string;
  severity: "critical" | "warning";
  code: string;
  detail: string;
}

const ALERT_FLAGS: Record<string, { onset: string[]; covers: string }> = {
  PACK_IMBALANCE_AMBER: { onset: ["DV_AMBER", "DV_RED"], covers: "DV_AMBER" },
  PACK_IMBALANCE_RED: { onset: ["DV_RED"], covers: "DV_RED" },
  PACK_THERMAL_GRADIENT_AMBER: { onset: ["DT_AMBER", "DT_RED"], covers: "DT_AMBER" },
  PACK_THERMAL_GRADIENT_RED: { onset: ["DT_RED"], covers: "DT_RED" },
  COULOMB_DRIFT_FAULT: { onset: ["COULOMB_DRIFT"], covers: "COULOMB_DRIFT" },
  PACK_RUL_CRITICAL: { onset: ["RUL_LOW"], covers: "RUL_LOW" },
  PACK_RUL_AMBER: { onset: ["RUL_LOW"], covers: "RUL_LOW" },
};

const FLAG_DETAILS: Record<string, string> = {
  CUV_AMBER: "Cell voltage at or below 3.10 V.",
  CUV_RED: "Cell voltage at or below 2.85 V.",
  COV_AMBER: "Cell voltage at or above 4.18 V.",
  COV_RED: "Cell voltage at or above 4.22 V.",
  DV_AMBER: "Pack voltage imbalance at or above 120 mV.",
  DV_RED: "Pack voltage imbalance at or above 200 mV.",
  OTD_AMBER: "Cell temperature at or above 50 °C.",
  OTD_RED: "Cell temperature at or above 60 °C.",
  DT_AMBER: "Pack temperature spread at or above 5 °C.",
  DT_RED: "Pack temperature spread at or above 12 °C.",
  TFET_AMBER: "Estimated MOSFET temperature at or above 65 °C.",
  TFET_RED: "Estimated MOSFET temperature at or above 85 °C.",
  COULOMB_DRIFT: "EKF and Coulomb counting diverge.",
  RUL_LOW: "Weakest cell RUL is at or below 15 cycles.",
};

function buildFaultEntries(
  res: PackEvaluateResponse,
  faultType: string,
  targetCell: string,
  mode: "live" | "replay",
): FaultLogEntry[] {
  const frames = res.pack_telemetry_frames ?? [];
  const scenario =
    faultType === "nominal"
      ? "Nominal Baseline"
      : `${humanizeFaultScenario(faultType)} · ${targetCell}`;
  const anchor = `${res.pack_cell_mapping.C4} #${res.pack_cycle_mapping?.C4 ?? "?"}`;
  const timestamp = new Date().toLocaleTimeString();

  const firstSeen = new Map<string, number>();
  for (const frame of frames) {
    for (const flag of frame.fault_reg_flags) {
      if (!firstSeen.has(flag)) firstSeen.set(flag, frame.t_s);
    }
  }

  const entry = (
    code: string,
    severity: FaultLogEntry["severity"],
    detail: string,
    t_s: number | null,
  ): FaultLogEntry => ({
    id: `${anchor}|${scenario}|${code}`,
    timestamp,
    mode,
    t_s,
    fault_scenario: `${scenario} · ${anchor}`,
    severity,
    code,
    detail,
  });

  const covered = new Set<string>();
  const alertRows = res.pack_alerts.map((al) => {
    const match = ALERT_FLAGS[al.code];
    if (match) covered.add(match.covers);
    const times = (match?.onset ?? []).flatMap((f) => firstSeen.get(f) ?? []);
    return entry(
      al.code,
      al.severity === "critical" ? "critical" : "warning",
      al.detail,
      times.length > 0 ? Math.min(...times) : null,
    );
  });

  const flagRows = [...firstSeen]
    .filter(([flag]) => !covered.has(flag))
    .map(([flag, t_s]) =>
      entry(flag, flag.endsWith("_AMBER") ? "warning" : "critical", FLAG_DETAILS[flag] ?? flag, t_s),
    );

  return [...alertRows, ...flagRows].sort((a, b) => (a.t_s ?? Infinity) - (b.t_s ?? Infinity));
}

function barHexColor(status: "green" | "amber" | "red"): string {
  if (status === "red") return "#c84b31";
  if (status === "amber") return "#c97a16";
  return "#2f7d5b";
}

function formatBitmask(mask: number, width: number): string {
  return `0b${mask.toString(2).padStart(width, "0")}`;
}

function VoltageTooltip({
  active,
  payload,
  mapping,
}: {
  active?: boolean;
  payload?: Array<{ payload?: BarCellDatum }>;
  mapping: Record<string, string>;
}) {
  if (!active || !payload?.length || !payload[0]?.payload) return null;
  const c = payload[0].payload;
  const activeFault = c.fault_tag;
  return (
    <div className="rounded-[8px] border border-line bg-surface px-3 py-2 text-xs shadow-sm">
      <div className="font-semibold text-ink">
        {c.cell_id} ({mapping[c.cell_id] ?? "NASA"})
      </div>
      <div className="num mt-1 space-y-0.5 text-ink-2">
        <div>Voltage: {fmt(c.voltage_v, 3)} V</div>
        <div>Δ vs Mean: {c.delta_from_mean_mv >= 0 ? "+" : ""}{fmt(c.delta_from_mean_mv, 1)} mV</div>
        <div>EKF SoC: {fmt(c.soc_ekf_pct, 1)}%</div>
        <div>Cell Temp: {fmt(c.temp_c, 1)} °C ({c.dT_dt_c_per_min >= 0 ? "+" : ""}{fmt(c.dT_dt_c_per_min, 2)} °C/min)</div>
        <div>Cell Balancing: {c.balancing ? "Active Bleed" : "Idle"}</div>
        {activeFault ? <div className="font-semibold text-coral-fg">Alert: {activeFault}</div> : null}
      </div>
    </div>
  );
}

interface BarCellDatum extends PackTelemetryCellFrame {
  fault_tag: string | null;
  fault_tone: "red" | "amber" | "green";
  top_sub: string;
}

function renderTopCellOverlay(props: {
  x?: number | string;
  y?: number | string;
  width?: number | string;
  index?: number;
  data?: BarCellDatum[];
}) {
  const x = Number(props.x ?? 0);
  const y = Number(props.y ?? 0);
  const w = Number(props.width ?? 0);
  const item = props.index !== undefined && props.data ? props.data[props.index] : undefined;
  if (!item) return null;

  const cxMid = x + w / 2;
  const hasFault = Boolean(item.fault_tag);
  const badgeFill =
    item.fault_tone === "red"
      ? "#fde8e4"
      : item.fault_tone === "amber"
        ? "#fef3dc"
        : "#eef7f2";
  const badgeStroke =
    item.fault_tone === "red"
      ? "#c84b31"
      : item.fault_tone === "amber"
        ? "#c97a16"
        : "#2f7d5b";
  const textFill =
    item.fault_tone === "red"
      ? "#9f2f2d"
      : item.fault_tone === "amber"
        ? "#8f5407"
        : "#1e5b40";

  const badgeLabel = hasFault ? item.fault_tag! : "NOMINAL";
  const pillW = Math.max(92, badgeLabel.length * 7.8 + 20);
  const pillY = 4;
  const subY = pillY + 42;
  const stemStartY = subY + 7;

  return (
    <g>
      {y > stemStartY + 2 ? (
        <line
          x1={cxMid}
          y1={stemStartY}
          x2={cxMid}
          y2={y}
          stroke={badgeStroke}
          strokeWidth={1.5}
          strokeDasharray="3 3"
          strokeOpacity={0.7}
        />
      ) : null}
      <rect
        x={cxMid - pillW / 2}
        y={pillY}
        width={pillW}
        height={24}
        rx={6}
        fill={badgeFill}
        stroke={badgeStroke}
        strokeWidth={1.5}
      />
      <text
        x={cxMid}
        y={pillY + 16.5}
        textAnchor="middle"
        fill={textFill}
        fontSize={12.5}
        fontWeight={800}
      >
        {badgeLabel}
      </text>
      <text
        x={cxMid}
        y={subY}
        textAnchor="middle"
        fill="#111827"
        fontSize={14}
        fontWeight={800}
      >
        {item.top_sub}
      </text>
    </g>
  );
}

const VoltageBarChart = memo(function VoltageBarChart({
  barData,
  cellMapping,
}: {
  barData: BarCellDatum[];
  cellMapping: Record<string, string>;
}) {
  const renderOverlay = useCallback(
    (p: { x?: number | string; y?: number | string; width?: number | string; index?: number }) =>
      renderTopCellOverlay({ ...p, data: barData }),
    [barData],
  );

  return (
    <ResponsiveContainer width="100%" height={360}>
      <BarChart data={barData} margin={{ top: 12, right: 92, left: 6, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
        <XAxis dataKey="cell_id" height={34} tick={{ fontSize: 15, fontWeight: 800, fill: "#111827" }} />
        <YAxis domain={[1.5, 5.25]} ticks={[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]} width={56} tick={{ fontSize: 13, fontWeight: 700, fill: "#374151" }} unit=" V" />
        <Tooltip content={<VoltageTooltip mapping={cellMapping} />} />
        <ReferenceLine y={4.22} stroke="#c84b31" strokeDasharray="4 4" label={{ value: "COV 4.22V", position: "right", dy: -6, fontSize: 12, fontWeight: 700, fill: "#c84b31" }} />
        <ReferenceLine y={4.18} stroke="#c97a16" strokeDasharray="3 3" label={{ value: "4.18V", position: "right", dy: 8, fontSize: 12, fontWeight: 700, fill: "#c97a16" }} />
        <ReferenceLine y={3.1} stroke="#c97a16" strokeDasharray="3 3" label={{ value: "3.10V", position: "right", dy: -4, fontSize: 12, fontWeight: 700, fill: "#c97a16" }} />
        <ReferenceLine y={2.85} stroke="#c84b31" strokeDasharray="4 4" label={{ value: "CUV 2.85V", position: "right", dy: 7, fontSize: 12, fontWeight: 700, fill: "#c84b31" }} />
        <Bar dataKey="voltage_v" radius={[6, 6, 0, 0]} maxBarSize={74} isAnimationActive={false}>
          {barData.map((c) => (
            <Cell key={c.cell_id} fill={barHexColor(c.fault_tone)} />
          ))}
          <LabelList dataKey="voltage_v" content={renderOverlay} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
});

export function PackMatrixView({
  batteries,
  selectedId,
  maxCycle = 100,
  onPackEvaluated,
  onFaultEntries,
  paused = false,
}: {
  batteries: BatteryListItem[];
  selectedId: string;
  onSelectId?: (id: string) => void;
  cycleIdx?: number;
  maxCycle?: number;
  onCycleIdx?: (c: number) => void;
  onPackEvaluated?: (pack: PackEvaluateResponse | null) => void;
  onFaultEntries?: (entries: FaultLogEntry[]) => void;
  paused?: boolean;
}) {
  // Decouple simulation anchor/cycle from ordinary matrix cell selection so clicking a cell never triggers POST /api/pack/evaluate.
  const [packBatteryId, setPackBatteryId] = useState<string>(selectedId || "B0007");
  const [packCycleIdx, setPackCycleIdx] = useState<number | undefined>(undefined);
  const [simulationRequested, setSimulationRequested] = useState<boolean>(false);

  const packMeta = useMemo(
    () => batteries.find((b) => b.battery_id === packBatteryId),
    [batteries, packBatteryId],
  );
  const safeMaxCycle = Math.max(1, packMeta?.valid_cycles ?? maxCycle);
  const activeCycle = Math.min(safeMaxCycle, Math.max(1, packCycleIdx ?? safeMaxCycle));
  const [faultType, setFaultType] = useState<string>("nominal");
  const [targetCell, setTargetCell] = useState<string>("C4");
  const [daqMode, setDaqMode] = useState<"replay" | "live">("replay");
  const [playing, setPlaying] = useState<boolean>(true);
  const [speed, setSpeed] = useState<number>(1);
  const [frameIdx, setFrameIdx] = useState<number>(0);

  const [pack, setPack] = useState<PackEvaluateResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const daqModeRef = useRef(daqMode);
  const prevFaultRef = useRef({ faultType, targetCell });
  useEffect(() => {
    daqModeRef.current = daqMode;
  }, [daqMode]);

  useEffect(() => {
    if (!simulationRequested) return;
    const ctrl = new AbortController();
    const faultChanged =
      prevFaultRef.current.faultType !== faultType || prevFaultRef.current.targetCell !== targetCell;
    prevFaultRef.current = { faultType, targetCell };
    const delayMs = faultChanged ? 0 : 120;
    const timer = setTimeout(() => {
      setLoading(true);
      setError(null);
      evaluatePack(
        {
          fault_type: faultType,
          target_cell: targetCell,
          n_particles: 600,
          battery_id: packBatteryId,
          cycle_idx: packCycleIdx,
        },
        ctrl.signal,
      )
        .then((res) => {
          setPack(res);
          onPackEvaluated?.(res);
          const total = res.pack_telemetry_frames?.length ?? 0;
          const mode = daqModeRef.current;
          if (mode === "live" && total > 0) {
            setFrameIdx(total - 1);
          } else if (total > 0) {
            setFrameIdx(faultType === "nominal" ? 0 : Math.min(total - 1, Math.floor(total * 0.65)));
          }

          const entries = buildFaultEntries(res, faultType, targetCell, mode);
          if (entries.length > 0 && onFaultEntries) {
            onFaultEntries(entries);
          }
        })
        .catch((e: unknown) => {
          if (!ctrl.signal.aborted) {
            setError(e instanceof Error ? e.message : String(e));
          }
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setLoading(false);
        });
    }, delayMs);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [simulationRequested, faultType, targetCell, packBatteryId, packCycleIdx, onPackEvaluated, onFaultEntries]);

  const frames: PackTelemetryFrame[] = pack?.pack_telemetry_frames ?? [];
  const maxFrameIdx = Math.max(0, frames.length - 1);

  useEffect(() => {
    if (daqMode === "live") {
      setPlaying(false);
      if (frames.length > 0) setFrameIdx(frames.length - 1);
    }
  }, [daqMode, frames.length]);

  useEffect(() => {
    if (paused || daqMode !== "replay" || !playing || frames.length <= 1) return;
    const intervalMs = Math.max(120, Math.round(900 / speed));
    const t = setInterval(() => {
      if (typeof document !== "undefined" && document.hidden) return;
      setFrameIdx((idx) => (idx >= maxFrameIdx ? 0 : idx + 1));
    }, intervalMs);
    return () => clearInterval(t);
  }, [paused, daqMode, playing, speed, frames.length, maxFrameIdx]);

  const currentFrame: PackTelemetryFrame | null =
    frames.length > 0 ? frames[Math.min(frameIdx, frames.length - 1)] : null;

  const overallStatus: "green" | "amber" | "red" | "unknown" = useMemo(() => {
    if (!pack || loading || error) return "unknown";
    const hasCritical = pack.pack_alerts.some((a) => a.severity === "critical");
    const hasWarning = pack.pack_alerts.some((a) => a.severity === "warning");
    if (currentFrame?.status === "red" || (hasCritical && (daqMode === "live" || (currentFrame?.progress_pct ?? 0) >= 35))) {
      return "red";
    }
    if (currentFrame?.status === "amber" || hasWarning) return "amber";
    return "green";
  }, [pack, loading, error, currentFrame, daqMode]);

  const bannerCopy = useMemo(() => {
    if (overallStatus === "unknown") {
      if (error) {
        return { title: "TELEMETRY ERROR", sub: "Pack evaluation failed — no Go / No-Go decision is available." };
      }
      if (!simulationRequested) {
        return {
          title: "SIMULATION READY · NOT RUN",
          sub: "Select a fault scenario, adjust pack inputs, or click Run Simulation to evaluate the 4S pack.",
        };
      }
      return { title: "EVALUATING / NO TELEMETRY", sub: "Waiting for pack telemetry — no Go / No-Go decision yet." };
    }
    if (overallStatus === "red") {
      const critAlert = pack?.pack_alerts.find((a) => a.severity === "critical");
      const redFlag = currentFrame?.fault_reg_flags.find((f) => f.endsWith("_RED") || f === "COULOMB_DRIFT" || f === "RUL_LOW");
      return {
        title: "NO-GO · CRITICAL PACK FAULT",
        sub: critAlert?.detail ?? (redFlag ? humanizeDiagnosticCode(redFlag) : "Hard electrical, thermal, Coulomb-drift, or RUL threshold breached."),
      };
    }
    if (overallStatus === "amber") {
      const warnAlert = pack?.pack_alerts.find((a) => a.severity === "warning");
      const critAlert = pack?.pack_alerts.find((a) => a.severity === "critical");
      const amberFlag = currentFrame?.fault_reg_flags.find((f) => f.endsWith("_AMBER"));
      const reason =
        warnAlert?.detail ??
        (amberFlag ? `${humanizeDiagnosticCode(amberFlag)} · ΔV ${fmt(currentFrame?.pack_dv_mv, 1)} mV` : null) ??
        (currentFrame && currentFrame.bal_stat_mask > 0
          ? `Active cell balancing engaged · ΔV ${fmt(currentFrame.pack_dv_mv, 1)} mV ≥ 50 mV`
          : null) ??
        critAlert?.detail ??
        "Warning threshold or active cell balancing detected.";
      return {
        title: "ADVISORY · DERATE / MONITOR",
        sub: reason,
      };
    }
    return {
      title: "GO · PACK NOMINAL",
      sub: "All series cells within Vc, ΔV, Tc, ΔTpack, Tfet, Coulomb-drift, and RUL limits.",
    };
  }, [overallStatus, error, simulationRequested, pack, currentFrame]);

  const cellMapping = pack?.pack_cell_mapping ?? {};

  const barData: BarCellDatum[] = useMemo(() => {
    if (!currentFrame || !pack) return [];
    return currentFrame.cells.map((c) => {
      const cellOut = pack.cells?.[c.cell_id];
      const driftDetected = Boolean(cellOut?.ecm_ekf?.coulomb_drift_detected);
      const driftPct = cellOut?.ecm_ekf?.max_abs_coulomb_drift_pct ?? 0;
      const innovMv = cellOut?.ecm_ekf?.mean_abs_innovation_mV ?? 0;
      const cellRul = cellOut?.particle_filter_rul?.rul_median_cycles ?? 999;

      let fault_tag: string | null = null;
      let fault_tone: "red" | "amber" | "green" = c.status;

      if (c.voltage_v <= 2.85) {
        fault_tag = `CUV ${fmt(c.voltage_v, 2)}V`;
        fault_tone = "red";
      } else if (c.temp_c >= 60) {
        fault_tag = `OTD ${fmt(c.temp_c, 0)}°C`;
        fault_tone = "red";
      } else if (driftDetected && (daqMode === "live" || currentFrame.progress_pct >= 20)) {
        fault_tag = `DRIFT ${fmt(driftPct, 0)}%`;
        fault_tone = "red";
      } else if (innovMv >= 250 && (daqMode === "live" || currentFrame.progress_pct >= 35)) {
        fault_tag = `R-SURGE ${fmt(c.voltage_v, 2)}V`;
        fault_tone = "red";
      } else if (c.temp_c >= 50 || c.dT_dt_c_per_min >= 1.5) {
        fault_tag = `TEMP ${fmt(c.temp_c, 1)}°C`;
        fault_tone = c.temp_c >= 55 ? "red" : "amber";
      } else if (c.cell_id === pack.weakest_rul_cell && cellRul <= 15 && (daqMode === "live" || currentFrame.progress_pct >= 35)) {
        fault_tag = `WEAKEST · ${fmt(cellRul, 0)}c RUL`;
        fault_tone = "red";
      } else if (c.voltage_v <= 3.10) {
        fault_tag = `LOW V ${fmt(c.voltage_v, 2)}V`;
        fault_tone = "amber";
      } else if (c.balancing) {
        fault_tag = "BAL ON";
        fault_tone = "amber";
      }

      return {
        ...c,
        fault_tag,
        fault_tone,
        top_sub: `${fmt(c.voltage_v, 2)}V · ${fmt(c.temp_c, 1)}°C`,
      };
    });
  }, [currentFrame, pack, daqMode]);

  const chartInlineNotice = useMemo(() => {
    if (!pack || !currentFrame) return null;
    const critRul = pack.pack_alerts.find((a) => a.code === "PACK_RUL_CRITICAL" || a.code === "PACK_RUL_AMBER");
    if (critRul) {
      return {
        tone: critRul.severity === "critical" ? "coral" : "amber",
        text: `${humanizeDiagnosticCode(critRul.code)}: ${pack.weakest_rul_cell} is the weakest cell · ${fmt(pack.pack_rul_median_cycles, 0)} cycles remaining`,
      } as const;
    }
    const firstCrit = pack.pack_alerts.find((a) => a.severity === "critical");
    if (firstCrit) {
      return { tone: "coral", text: `${humanizeDiagnosticCode(firstCrit.code)}: ${firstCrit.detail}` } as const;
    }
    const firstWarn = pack.pack_alerts.find((a) => a.severity === "warning");
    if (firstWarn) {
      return { tone: "amber", text: `${humanizeDiagnosticCode(firstWarn.code)}: ${firstWarn.detail}` } as const;
    }
    return {
      tone: "sage",
      text: `Pack Nominal · Weakest RUL Cell: ${pack.weakest_rul_cell}`,
    } as const;
  }, [pack, currentFrame, cellMapping]);

  return (
    <div className="flex flex-col gap-3">
      {/* Simulation Transport, Scenario Injector & Go/No-Go Status */}
      <Card>
        <div
          className={cx(
            "flex flex-wrap items-center justify-between gap-3 border-b px-4 py-3",
            overallStatus === "unknown"
              ? "border-line bg-canvas text-ink-2"
              : overallStatus === "red"
                ? "border-coral-line bg-coral-bg text-coral-fg"
                : overallStatus === "amber"
                  ? "border-amber-line bg-amber-bg text-amber-fg"
                  : "border-sage-line bg-sage-bg text-sage-fg",
          )}
        >
          <div className="flex items-center gap-3">
            {overallStatus === "unknown" ? (
              <ShieldQuestion size={26} className="shrink-0" aria-hidden />
            ) : overallStatus === "red" ? (
              <AlertOctagon size={26} className="shrink-0" aria-hidden />
            ) : overallStatus === "amber" ? (
              <ShieldAlert size={26} className="shrink-0" aria-hidden />
            ) : (
              <CheckCircle2 size={26} className="shrink-0" aria-hidden />
            )}
            <div>
              <div className="text-[18px] font-extrabold leading-tight tracking-[0.06em] sm:text-[20px]">
                {bannerCopy.title}
              </div>
              <p className="mt-0.5 text-[14px] font-medium opacity-90">{bannerCopy.sub}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {overallStatus === "unknown" ? (
              <Badge tone="neutral">Protection Flags · —</Badge>
            ) : currentFrame && currentFrame.fault_reg_flags.length > 0 ? (
              currentFrame.fault_reg_flags.map((fl) => (
                <Badge key={fl} tone={fl.endsWith("_AMBER") ? "amber" : "coral"}>
                  {humanizeDiagnosticCode(fl)}
                </Badge>
              ))
            ) : (
              <Badge tone="sage">Protection Flags · Clear</Badge>
            )}
          </div>
        </div>

        <div className="flex flex-col gap-2.5 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-[7px] border border-line bg-canvas p-0.5">
                <button
                  type="button"
                  onClick={() => {
                    setSimulationRequested(true);
                    setDaqMode("replay");
                  }}
                  className={cx(
                    "flex items-center gap-1.5 rounded-[5px] px-2.5 py-1 text-xs font-medium",
                    daqMode === "replay" ? "bg-ink text-white" : "text-ink-mute hover:text-ink",
                  )}
                >
                  <Activity size={13} aria-hidden /> Replay Sim
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSimulationRequested(true);
                    setDaqMode("live");
                  }}
                  className={cx(
                    "flex items-center gap-1.5 rounded-[5px] px-2.5 py-1 text-xs font-medium",
                    daqMode === "live" ? "bg-ink text-white" : "text-ink-mute hover:text-ink",
                  )}
                >
                  <Radio size={13} aria-hidden /> Latest Frame
                </button>
              </div>

              {daqMode === "replay" ? (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      if (!simulationRequested) {
                        setSimulationRequested(true);
                        setPlaying(true);
                      } else {
                        setPlaying((p) => !p);
                      }
                    }}
                    className="flex items-center gap-1.5 rounded-[6px] border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-canvas"
                  >
                    {!simulationRequested ? (
                      <>
                        <Play size={13} aria-hidden /> Run Simulation
                      </>
                    ) : (
                      <>
                        {playing ? <Pause size={13} aria-hidden /> : <Play size={13} aria-hidden />}
                        {playing ? "Pause" : "Play"}
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => setFrameIdx(0)}
                    className="flex items-center gap-1 rounded-[6px] border border-line bg-surface px-2 py-1 text-xs text-ink-2 hover:bg-canvas"
                    title="Restart replay"
                  >
                    <RotateCcw size={13} aria-hidden />
                  </button>
                  <div className="inline-flex rounded-[6px] border border-line bg-canvas p-0.5">
                    {SPEED_OPTIONS.map((sp) => (
                      <button
                        key={sp}
                        type="button"
                        onClick={() => setSpeed(sp)}
                        className={cx(
                          "rounded-[4px] px-2 py-0.5 text-[11px] font-semibold",
                          speed === sp ? "bg-ink text-white" : "text-ink-mute hover:text-ink",
                        )}
                      >
                        {sp}×
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <Badge tone="sage">
                  <Dot tone="sage" pulse /> END-OF-CYCLE SNAPSHOT
                </Badge>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              <label className="flex items-center gap-1.5 text-ink-mute">
                C4 Anchor
                <select
                  value={packBatteryId}
                  onChange={(e) => {
                    setPackBatteryId(e.target.value);
                    setPackCycleIdx(undefined);
                    setSimulationRequested(true);
                  }}
                  className="rounded-[6px] border border-line bg-surface px-2 py-1 text-xs font-semibold text-ink"
                >
                  {batteries.map((b) => (
                    <option key={b.battery_id} value={b.battery_id}>
                      {b.battery_id}
                    </option>
                  ))}
                </select>
              </label>

              <div className="flex items-center gap-1.5 text-ink-mute">
                <label className="flex items-center gap-1.5">
                  Cycle
                  <input
                    type="range"
                    min={1}
                    max={safeMaxCycle}
                    step={1}
                    value={activeCycle}
                    onChange={(e) => {
                      setPackCycleIdx(Number(e.target.value));
                      setSimulationRequested(true);
                    }}
                    aria-label="Aging cycle index"
                    className="w-20 accent-ink"
                  />
                  <span className="num font-semibold text-ink">
                    #{activeCycle}/{safeMaxCycle}
                  </span>
                </label>
                {activeCycle > 1 ? (
                  <button
                    type="button"
                    onClick={() => {
                      setPackCycleIdx(1);
                      setSimulationRequested(true);
                    }}
                    title="Jump to healthy Cycle 1 baseline"
                    className="rounded-[5px] border border-line bg-canvas px-1.5 py-0.5 text-[11px] font-semibold text-ink hover:bg-surface"
                  >
                    Cyc 1
                  </button>
                ) : null}
              </div>

              <label className="flex items-center gap-1.5 text-ink-mute">
                Fault Target
                <select
                  value={targetCell}
                  onChange={(e) => {
                    setTargetCell(e.target.value);
                    setSimulationRequested(true);
                  }}
                  disabled={faultType === "nominal"}
                  className="rounded-[6px] border border-line bg-surface px-2 py-1 text-xs font-semibold text-ink disabled:opacity-50"
                >
                  {["C1", "C2", "C3", "C4"].map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          {frames.length > 0 && currentFrame ? (
            <div className="flex items-center gap-3 rounded-[8px] border border-line bg-canvas/60 px-3 py-1.5 text-xs">
              <span className="eyebrow !text-[10px] shrink-0">Timeline</span>
              <input
                type="range"
                min={0}
                max={maxFrameIdx}
                value={Math.min(frameIdx, maxFrameIdx)}
                disabled={daqMode === "live"}
                onChange={(e) => {
                  setPlaying(false);
                  setFrameIdx(Number(e.target.value));
                }}
                aria-label="Replay frame timeline"
                className="w-full accent-ink disabled:opacity-50"
              />
              <span className="num shrink-0 font-semibold text-ink">
                t = {fmt(currentFrame.t_s, 0)} s · {fmt(currentFrame.progress_pct, 0)}%
              </span>
            </div>
          ) : null}

          <div className="flex flex-col gap-2">
            <div className="grid w-full grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-5">
              {FAULT_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setFaultType(opt.id);
                    setSimulationRequested(true);
                  }}
                  title={opt.desc}
                  className={cx(
                    "w-full rounded-[8px] border px-4 py-2.5 text-center text-[14px] font-bold transition-colors",
                    faultType === opt.id
                      ? "border-ink bg-ink text-white shadow-xs"
                      : "border-line bg-canvas text-ink-2 hover:bg-surface",
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {loading ? <span className="text-xs font-medium text-ink-mute">Evaluating simulation…</span> : null}
          </div>

          {pack?.quarantine_notice ? (
            <div className="rounded-[8px] border border-amber-line bg-amber-bg px-3 py-2 text-xs text-amber-fg">
              {pack.quarantine_notice}
            </div>
          ) : null}

          {error ? (
            <div className="rounded-[8px] border border-coral-line bg-coral-bg px-3 py-2 text-xs text-coral-fg">
              Pack simulation error: {error}
            </div>
          ) : null}
        </div>
      </Card>

      {/* Unified Cell-Level Voltage & Balancing Matrix (with per-cell fault/sensor overlay on top of each bar) */}
      {pack && currentFrame ? (
        <Card className="flex flex-col">
          <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
            <div>
              <h2 className="text-[20px] font-extrabold uppercase tracking-[0.03em] text-ink">
                Cell-Level Voltage &amp; Balancing Matrix
              </h2>
              <p className="mt-0.5 text-[15px] font-semibold text-ink-2">Per-cell sensor changes &amp; faults</p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <Badge
                className="px-3.5 py-1.5 text-[14px] font-bold normal-case"
                tone={
                  currentFrame.pack_dv_mv >= 200
                    ? "coral"
                    : currentFrame.pack_dv_mv >= 120
                      ? "amber"
                      : "sage"
                }
              >
                <Zap size={15} aria-hidden /> ΔV = {fmt(currentFrame.pack_dv_mv, 1)} mV
              </Badge>
              <Badge tone={currentFrame.pack_dt_c >= 12 ? "coral" : currentFrame.pack_dt_c >= 5 ? "amber" : "sage"} className="px-3.5 py-1.5 text-[14px] font-bold">
                <Flame size={15} aria-hidden /> ΔT = {fmt(currentFrame.pack_dt_c, 1)} °C · Tfet {fmt(currentFrame.tfet_c, 0)} °C
              </Badge>
            </div>
          </header>
          <div className="flex flex-col gap-3 p-4">
            {chartInlineNotice ? (
              <div
                className={cx(
                  "rounded-[8px] border px-4 py-2.5 text-[15px] font-bold",
                  chartInlineNotice.tone === "coral"
                    ? "border-coral-line bg-coral-bg text-coral-fg"
                    : chartInlineNotice.tone === "amber"
                      ? "border-amber-line bg-amber-bg text-amber-fg"
                      : "border-sage-line bg-sage-bg text-sage-fg",
                )}
              >
                {chartInlineNotice.text}
              </div>
            ) : null}

            <div className="grid grid-cols-1 items-stretch gap-4 lg:grid-cols-12">
              <div className="min-w-0 lg:col-span-9">
                <VoltageBarChart barData={barData} cellMapping={cellMapping} />
              </div>

              <div className="flex flex-col justify-between rounded-[8px] border border-line bg-canvas/60 p-3.5 lg:col-span-3">
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-1.5">
                  <span className="text-[12.5px] font-extrabold uppercase tracking-[0.06em] text-ink">Active Cell Balancing Matrix</span>
                  <span className="num rounded border border-line bg-surface px-2.5 py-0.5 font-mono text-[12px] font-bold text-ink">
                    {formatBitmask(currentFrame.bal_stat_mask, currentFrame.cells.length)}
                  </span>
                </div>
                <div className="flex flex-1 flex-col justify-between gap-2.5">
                  {currentFrame.cells.map((c) => (
                    <div
                      key={c.cell_id}
                      className={cx(
                        "rounded-[8px] border px-3 py-2.5",
                        c.balancing ? "border-amber-line bg-amber-bg text-amber-fg" : "border-line bg-surface text-ink",
                      )}
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-[14px] font-extrabold">
                          {c.cell_id}
                        </span>
                        <Badge tone={c.balancing ? "amber" : "neutral"} className="!px-2 !py-0.5 !text-[11px] !font-bold">
                          {c.balancing ? "BAL ON" : "IDLE"}
                        </Badge>
                      </div>
                      <div className="num mt-1 text-[14.5px] font-bold">
                        {fmt(c.voltage_v, 3)} V · {fmt(c.temp_c, 1)} °C
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </Card>
      ) : null}
    </div>
  );
}
