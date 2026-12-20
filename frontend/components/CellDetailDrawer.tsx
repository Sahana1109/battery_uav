"use client";

import { useState } from "react";
import {
  AlertOctagon,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Info,
  ShieldAlert,
  X,
} from "lucide-react";
import { humanizeDiagnosticCode, humanizeFeature } from "@/lib/labels";
import type {
  BatteryHistoryResponse,
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  DaqHealthState,
  PredictionResponse,
} from "@/lib/types";
import { cx, fmt, resolveEffectiveSoh, type Tone } from "@/lib/ui";
import { DegradationCharts } from "./DegradationCharts";
import { HealthForecastGrid } from "./HealthForecastGrid";
import { OperationalForecasts } from "./OperationalForecasts";
import { Badge, Card } from "./primitives";
import { ShapAttributionPanel, type ShapMetricKey } from "./ShapAttributionPanel";

function MetricBox({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-[8px] border border-line bg-canvas/55 px-3 py-2.5">
      <div className="truncate text-[13px] font-bold text-ink" title={label}>{label}</div>
      <div className="num mt-1 text-[18px] font-semibold leading-6 text-ink">{value}</div>
    </div>
  );
}

function explainFindingPlain(code: string): string {
  switch (code) {
    case "ENG_OVER_TEMPERATURE":
      return "the cell overheated well above its safe operating temperature";
    case "MON_ELEVATED_TEMPERATURE":
      return "the cell is running hotter than normal due to rising thermal stress";
    case "ENG_RE_RESISTANCE_SURGE":
      return "internal resistance spiked sharply, limiting safe power output";
    case "MON_RE_RESISTANCE_GROWTH":
      return "internal resistance is steadily increasing from cell wear";
    case "ENG_SUDDEN_CAPACITY_DROP":
      return "usable battery capacity dropped suddenly compared to earlier cycles";
    case "ML_ISOLATION_FOREST_OUTLIER":
      return "its operating pattern differs noticeably from healthy baseline behavior";
    case "DQ_TESTBED_SOFTWARE_CRASH":
      return "testbed logging software crashed and corrupted the recorded cell data";
    case "DQ_CAPACITY_INVALID":
      return "usable capacity measurements became invalid or dropped below sensor limits";
    case "DQ_VOLTAGE_EXCURSION":
      return "voltage moved outside the safe hardware measurement window";
    case "DQ_IMPEDANCE_RE_INVALID":
    case "DQ_IMPEDANCE_RCT_INVALID":
      return "impedance sensor readings became invalid due to noise or measurement error";
    default:
      return "abnormal operating behavior was detected by diagnostics";
  }
}

function joinPlainReasons(reasons: string[], fallback: string): string {
  if (reasons.length === 0) return fallback;
  if (reasons.length === 1) return reasons[0];
  return `${reasons.slice(0, -1).join(", ")} and ${reasons[reasons.length - 1]}`;
}

function buildOperatorPlainSummary({
  cellId,
  tone,
  liveCell,
  liveState,
  overview,
  pred,
}: {
  cellId: string;
  tone: Tone;
  liveCell: DaqHealthState["cells"][number] | null;
  liveState: DaqHealthState | null;
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
}): {
  headline: string;
  faultReason: string;
  statusSentence: string;
  severityLabel: string;
} {
  if (liveCell && liveState) {
    const reasons: string[] = [];
    if (liveCell.voltage_v <= 2.85) {
      reasons.push("cell voltage dropped critically low");
    } else if (liveCell.voltage_v <= 3.10) {
      reasons.push("cell voltage is sagging under load");
    } else if (liveCell.voltage_v >= 4.22) {
      reasons.push("cell voltage rose above the safe upper limit");
    }
    if (liveCell.temp_c >= 60) {
      reasons.push("surface temperature reached a dangerous overheating level");
    } else if (liveCell.temp_c >= 50) {
      reasons.push("surface temperature is running hotter than normal");
    }
    if (liveCell.rdc_growth_pct >= 60) {
      reasons.push("internal resistance spiked sharply above baseline");
    } else if (liveCell.rdc_growth_pct >= 25) {
      reasons.push("internal resistance is rising faster than expected");
    }
    if (liveCell.balancing) {
      reasons.push("cell charge drifted out of balance with the rest of the pack");
    }
    if (liveState.pack.coulomb_drift_detected && liveState.pack.weakest_cell_id === cellId) {
      reasons.push("charge tracking diverged from the expected voltage behavior");
    }

    const reasonText = joinPlainReasons(reasons, "a pack safety threshold was triggered");

    if (tone === "coral") {
      return {
        severityLabel: "Critical / Unsafe",
        headline: `Cell ${cellId} is in critical condition.`,
        faultReason: `Unsafe because ${reasonText}.`,
        statusSentence: `Cell ${cellId} is unsafe for operation because ${reasonText}. Stop operation immediately and inspect this cell.`,
      };
    }
    if (tone === "amber") {
      return {
        severityLabel: "Warning / Needs Attention",
        headline: `Cell ${cellId} requires attention.`,
        faultReason: `Warning triggered because ${reasonText}.`,
        statusSentence: `Cell ${cellId} needs attention because ${reasonText}. Reduce peak load and monitor this cell closely.`,
      };
    }
    return {
      severityLabel: "Safe / Healthy",
      headline: `Cell ${cellId} is operating normally.`,
      faultReason: "No electrical, thermal, or balancing problems detected.",
      statusSentence: `Cell ${cellId} is healthy and operating normally because voltage, temperature, and internal resistance are all within safe limits.`,
    };
  }

  // NASA cell-level inspection
  if (overview && pred) {
    const { value: soh } = resolveEffectiveSoh(
      overview.calculated_kpis.soh_initial_pct,
      overview.calculated_kpis.soh_nominal_pct,
    );
    const findingReasons = Array.from(new Set(pred.anomaly.findings.map((f) => explainFindingPlain(f.code)))).slice(0, 2);

    if (overview.quality_and_censoring.is_crashed_cohort) {
      return {
        severityLabel: "Critical / Quarantined",
        headline: `Cell ${cellId} is quarantined due to corrupted test records.`,
        faultReason: "Testbed logging software crashed during testing and corrupted recorded data.",
        statusSentence: `Cell ${cellId} is unreliable because the testbed logging software crashed during testing and corrupted its measurements. Replace or re-verify this cell before use.`,
      };
    }

    if (tone === "coral") {
      if (
        (pred.rul_forecast.already_at_eol || (soh !== null && soh < 75)) &&
        !pred.anomaly.findings.some((f) => f.code === "ENG_SUDDEN_CAPACITY_DROP")
      ) {
        findingReasons.unshift("battery health faded past its safe service limit due to long-term aging");
      }
      if (findingReasons.length === 0) {
        findingReasons.push("critical aging wear or elevated internal stress was detected");
      }
      const reasonText = joinPlainReasons(findingReasons.slice(0, 2), "critical battery degradation was detected");
      return {
        severityLabel: "Critical / Unsafe",
        headline: `Cell ${cellId} is in critical condition.`,
        faultReason: `Critical condition because ${reasonText}.`,
        statusSentence: `Cell ${cellId} is in critical condition because ${reasonText}. Remove this cell from active flight service and inspect it before further use.`,
      };
    }
    if (tone === "amber") {
      if (findingReasons.length === 0) {
        if (soh !== null && soh < 85) {
          findingReasons.push("battery capacity is showing noticeable aging wear");
        } else {
          findingReasons.push("early degradation or warning stress was detected");
        }
      }
      const reasonText = joinPlainReasons(findingReasons, "early degradation was detected");
      return {
        severityLabel: "Warning / Needs Attention",
        headline: `Cell ${cellId} requires attention.`,
        faultReason: `Attention needed because ${reasonText}.`,
        statusSentence: `Cell ${cellId} requires attention because ${reasonText}. Monitor this cell closely and limit high-power flight loads.`,
      };
    }
    return {
      severityLabel: "Safe / Healthy",
      headline: `Cell ${cellId} is healthy.`,
      faultReason: "No faults or abnormal wear detected.",
      statusSentence: `Cell ${cellId} is healthy and cleared for normal use because voltage, temperature, capacity, and internal resistance are all operating normally.`,
    };
  }

  return {
    severityLabel: "Loading",
    headline: `Loading details for ${cellId}…`,
    faultReason: "Checking cell health and diagnostics.",
    statusSentence: `Checking current health and diagnostic status for cell ${cellId}.`,
  };
}

export function CellDetailDrawer({
  cellId,
  liveState,
  overview,
  history,
  pred,
  physics,
  historyLoading = false,
  physicsLoading = false,
  onClose,
}: {
  cellId: string;
  liveState?: DaqHealthState | null;
  overview: BatteryOverviewResponse | null;
  history: BatteryHistoryResponse | null;
  pred: PredictionResponse | null;
  physics: BatteryPhysicsResponse | null;
  historyLoading?: boolean;
  physicsLoading?: boolean;
  onClose: () => void;
}) {
  const [shapMetric, setShapMetric] = useState<ShapMetricKey>("soh");
  const [trendView, setTrendView] = useState<"health" | "resistance" | "operational">("health");

  const liveCell = liveState?.cells.find((c) => c.cell_id === cellId) ?? null;

  let tone: Tone = "neutral";
  if (liveCell) {
    tone = liveCell.status === "red" ? "coral" : liveCell.status === "amber" ? "amber" : "sage";
  } else if (overview && pred) {
    const { value: soh } = resolveEffectiveSoh(
      overview.calculated_kpis.soh_initial_pct,
      overview.calculated_kpis.soh_nominal_pct,
    );
    if (overview.quality_and_censoring.is_crashed_cohort || (soh !== null && soh < 75)) tone = "coral";
    else if (pred.anomaly.is_anomalous || (soh !== null && soh < 85)) tone = "amber";
    else tone = "sage";
  }

  const summary = buildOperatorPlainSummary({
    cellId,
    tone,
    liveCell,
    liveState: liveState ?? null,
    overview,
    pred,
  });

  // Essential cell telemetry values
  const { value: nasaSoh } = resolveEffectiveSoh(
    overview?.calculated_kpis.soh_initial_pct ?? null,
    overview?.calculated_kpis.soh_nominal_pct ?? null,
  );
  const sohVal = liveState ? `${fmt(liveState.soh.soh_combined_pct, 1)}%` : nasaSoh !== null ? `${fmt(nasaSoh, 1)}%` : "Unavailable";

  const effVal = liveCell
    ? null
    : overview?.calculated_kpis.coulombic_efficiency_pct !== null && overview?.calculated_kpis.coulombic_efficiency_pct !== undefined
      ? `${fmt(overview.calculated_kpis.coulombic_efficiency_pct, 1)}% / ${fmt(overview.calculated_kpis.energy_efficiency_pct, 1)}%`
      : null;

  const voltVal = liveCell
    ? `${fmt(liveCell.voltage_v, 3)} V`
    : overview?.direct_measurements.voltage_V !== null && overview?.direct_measurements.voltage_V !== undefined
      ? `${fmt(overview.direct_measurements.voltage_V, 3)} V`
      : "Unavailable";

  const tempVal = liveCell
    ? `${fmt(liveCell.temp_c, 1)} °C`
    : overview?.direct_measurements.temperature_degC !== null && overview?.direct_measurements.temperature_degC !== undefined
      ? `${fmt(overview.direct_measurements.temperature_degC, 1)} °C`
      : "Unavailable";

  const dcirVal = liveCell
    ? `${fmt(liveCell.rdc_ohm * 1000, 1)} mΩ`
    : overview?.direct_measurements.re_mOhm !== null && overview?.direct_measurements.re_mOhm !== undefined
      ? `${fmt(overview.direct_measurements.re_mOhm, 1)} / ${fmt(overview.direct_measurements.rct_mOhm, 1)} mΩ`
      : "Unavailable";

  const socVal = liveCell
    ? `${fmt(liveCell.soc_ekf_pct, 1)}%`
    : physics?.available && physics.ecm_ekf
      ? `${fmt(physics.ecm_ekf.soc_ekf_mid_pct, 1)}%`
      : overview?.calculated_kpis.soc_cycle_pct !== null && overview?.calculated_kpis.soc_cycle_pct !== undefined
        ? `${fmt(overview.calculated_kpis.soc_cycle_pct, 1)}%`
        : "Unavailable";

  const balVal = liveCell ? (liveCell.balancing ? "Active Bleed" : "Idle") : null;

  return (
    <Card className="border-2 border-ink/20 shadow-md">
      {/* Drawer Header */}
      <div
        className={cx(
          "flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3",
          tone === "coral"
            ? "border-coral-line bg-coral-bg text-coral-fg"
            : tone === "amber"
              ? "border-amber-line bg-amber-bg text-amber-fg"
              : tone === "neutral"
                ? "border-line bg-canvas text-ink"
                : "border-sage-line bg-sage-bg text-sage-fg",
        )}
      >
        <div className="flex items-center gap-3">
          {tone === "coral" ? (
            <AlertOctagon size={22} aria-hidden />
          ) : tone === "amber" ? (
            <ShieldAlert size={22} aria-hidden />
          ) : (
            <CheckCircle2 size={22} aria-hidden />
          )}
          <div>
            <div className="text-[16px] font-extrabold">
              Selected Cell: {cellId} · {summary.severityLabel}
            </div>
            <p className="text-[13px] font-medium">{summary.headline}</p>
            {historyLoading || physicsLoading ? (
              <p className="mt-0.5 text-[12px] font-medium opacity-80">
                Loading {historyLoading && physicsLoading ? "history & physics diagnostics" : historyLoading ? "cycle history" : "physics diagnostics"}…
              </p>
            ) : null}
          </div>
        </div>

        <button
          type="button"
          onClick={onClose}
          className="inline-flex items-center gap-2 rounded-[8px] border border-current/30 bg-surface px-5 py-2.5 text-[15px] font-bold text-ink shadow-xs transition hover:bg-canvas"
        >
          <X size={18} aria-hidden /> Close
        </button>
      </div>

      {/* Primary Predictions On Top, followed by Plain-English Summary, Metrics, SHAP & Graphs */}
      <div className="space-y-2.5 p-3.5">
        {liveCell && liveState ? (
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-4">
            <Card className="p-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[13.5px] font-extrabold uppercase tracking-[0.04em] text-ink">Live Battery Health</span>
                <Badge tone="sage">Hybrid NN + DCIR</Badge>
              </div>
              <div className="mt-2.5 flex items-baseline gap-1.5">
                <span className="num text-[26px] font-bold leading-none text-ink">{fmt(liveState.soh.soh_combined_pct, 1)}</span>
                <span className="text-sm font-medium text-ink-mute">%</span>
                <span className="ml-auto text-xs font-medium text-ink-mute">Rdc {fmt(liveCell.rdc_ohm * 1000, 1)} mΩ</span>
              </div>
            </Card>
            <Card className="p-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[13.5px] font-extrabold uppercase tracking-[0.04em] text-ink">Live Cell Charge &amp; Power</span>
                <Badge tone="neutral">2RC-ECM EKF</Badge>
              </div>
              <div className="mt-2.5 flex items-baseline gap-1.5">
                <span className="num text-[26px] font-bold leading-none text-ink">{fmt(liveCell.soc_ekf_pct, 1)}</span>
                <span className="text-sm font-medium text-ink-mute">% SoC</span>
                <span className="ml-auto text-xs font-medium text-ink-mute">{fmt(liveState.pack.sop_discharge_kw, 2)} kW SoP</span>
              </div>
            </Card>
            <Card className="p-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[13.5px] font-extrabold uppercase tracking-[0.04em] text-ink">Remaining Useful Life</span>
                <Badge tone="neutral">Particle Filter</Badge>
              </div>
              <div className="mt-2.5 flex items-baseline gap-1.5">
                <span className="num text-[26px] font-bold leading-none text-ink">{fmt(liveState.rul.rul_median_cycles, 0)}</span>
                <span className="text-sm font-medium text-ink-mute">cycles</span>
                <span className="ml-auto text-xs font-medium text-ink-mute">to 80% EoL</span>
              </div>
            </Card>
            <Card
              className={cx(
                "p-3.5",
                tone === "coral"
                  ? "border-coral-line bg-coral-bg/35"
                  : tone === "amber"
                    ? "border-amber-line bg-amber-bg/35"
                    : "",
              )}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-[13.5px] font-extrabold uppercase tracking-[0.04em] text-ink">Fault Diagnostics</span>
                <Badge tone={tone}>{summary.severityLabel}</Badge>
              </div>
              <div className="mt-2 text-[15px] font-bold leading-snug text-ink">
                {liveState.fault_flags.length > 0 ? humanizeDiagnosticCode(liveState.fault_flags[0]) : "No Active Faults"}
              </div>
              <p className="mt-1 text-xs leading-snug text-ink-2 line-clamp-2">
                {summary.faultReason}
              </p>
            </Card>
          </div>
        ) : (
          <HealthForecastGrid pred={pred} onInspectShap={(target) => setShapMetric(target)} compact />
        )}

        <div className="rounded-[8px] border border-line bg-canvas/70 px-3.5 py-2.5 text-[14px] font-bold leading-relaxed text-ink">
          Status Summary: {summary.statusSentence}
        </div>

        {/* Essential Measurements Only (no duplicate RUL or N/A filler) */}
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
          <MetricBox label="Battery Health" value={sohVal} />
          <MetricBox label="Remaining Charge" value={socVal} />
          <MetricBox label="Voltage" value={voltVal} />
          <MetricBox label="Temperature" value={tempVal} />
          <MetricBox label="Resistance" value={dcirVal} />
          {balVal ? <MetricBox label="Balancing" value={balVal} /> : effVal ? <MetricBox label="Efficiency" value={effVal} /> : null}
        </div>

        {/* SHAP Drivers + History & Forecast Trends side-by-side at one go */}
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          <div className="flex flex-col gap-2">
            {liveCell ? (
              <div className="rounded-[7px] border border-line bg-canvas/60 px-3 py-1.5 text-[11px] text-ink-2">
                <span className="inline-flex items-center gap-1 font-semibold text-ink">
                  <Info size={12} aria-hidden /> Physics Estimators (Live Mode):
                </span>{" "}
                {cellId} SoC/SoP use the analytical <b>2RC-ECM EKF</b> and RUL uses the <b>800-particle Filter</b> (not SHAP). Reference NASA SHAP below:
              </div>
            ) : null}
            <ShapAttributionPanel
              pred={pred}
              physics={physics}
              pack={null}
              selectedMetric={shapMetric}
              onSelectMetric={setShapMetric}
              compact
            />
          </div>

          <div className="flex flex-col gap-2">
            {liveCell ? (
              <Card className="flex h-full items-center justify-center p-4 text-xs text-ink-mute">
                Historical cycle curves apply to multi-cycle NASA cell records. Live pack waveforms and fault indicators update in real time in Pack Overview &amp; Simulation.
              </Card>
            ) : (
              <div className="flex flex-col gap-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-[9px] border border-line bg-canvas/75 px-3.5 py-2.5">
                  <span className="text-[15.5px] font-extrabold uppercase tracking-[0.04em] text-ink">
                    History &amp; Forecast Trends
                  </span>
                  <div className="inline-flex items-center gap-1 rounded-[8px] border border-line bg-surface p-1">
                    {(
                      [
                        ["health", "Health & Cap"],
                        ["resistance", "Resistance"],
                        ["operational", "Others"],
                      ] as const
                    ).map(([k, lbl]) => {
                      const active = trendView === k;
                      const isOthers = k === "operational";
                      return (
                        <button
                          key={k}
                          type="button"
                          onClick={() => setTrendView(k)}
                          className={cx(
                            "rounded-[6px] px-3.5 py-1.5 text-[13.5px] font-bold transition",
                            active
                              ? "bg-ink text-white shadow-xs"
                              : isOthers
                                ? "border border-sky-fg/30 bg-sky-bg text-sky-fg hover:opacity-90"
                                : "text-ink hover:bg-canvas",
                          )}
                        >
                          {lbl}
                        </button>
                      );
                    })}
                  </div>
                </div>
                {trendView === "operational" ? (
                  <OperationalForecasts pred={pred} chartHeight={205} compact />
                ) : (
                  <DegradationCharts
                    history={history}
                    selectedCycle={overview?.selected_cycle_idx ?? null}
                    mode={trendView}
                    chartHeight={215}
                  />
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </Card>
  );
}
