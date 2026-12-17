"use client";

import { humanizeDiagnosticCode } from "@/lib/labels";
import type { PredictionResponse } from "@/lib/types";
import { anomalyTone, fmt } from "@/lib/ui";
import { Badge, Card } from "./primitives";

export function HealthForecastGrid({
  pred,
  onInspectShap,
  compact = false,
}: {
  pred: PredictionResponse | null;
  onInspectShap?: (target: "soh" | "capacity" | "rul") => void;
  compact?: boolean;
}) {
  if (!pred) {
    return (
      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className={compact ? "card h-[96px] animate-pulseDot" : "card h-[140px] animate-pulseDot"} aria-hidden />
        ))}
      </div>
    );
  }
  const { soh_forecast: soh, capacity_forecast: cap, rul_forecast: rul, anomaly } = pred;
  const diagTone = anomalyTone(anomaly.overall_category);
  const firstFinding = anomaly.findings[0] ?? null;
  const pad = compact ? "p-3.5" : "p-4";
  const numCls = compact ? "num text-[26px] font-bold leading-none text-ink" : "num text-[30px] font-bold leading-none text-ink";
  const titleCls = "text-[13.5px] font-extrabold uppercase tracking-[0.04em] text-ink";

  return (
    <div className={compact ? "grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-4" : "grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4"}>
      <Card className={`flex flex-col justify-between ${pad}`}>
        <div>
          <div className="flex items-center justify-between gap-2">
            <span className={titleCls}>Future Battery Health</span>
            {onInspectShap && soh.available ? (
              <button
                type="button"
                onClick={() => onInspectShap("soh")}
                className="shrink-0 rounded-[5px] border border-line bg-canvas px-2 py-0.5 text-[11px] font-semibold text-ink-2 hover:bg-surface hover:text-ink"
              >
                SHAP Drivers
              </button>
            ) : (
              <Badge tone="neutral">Forecast</Badge>
            )}
          </div>
          {soh.available ? (
            <div className="mt-2.5 flex items-baseline gap-1.5">
              <span className={numCls}>{fmt(soh.predicted_soh_pct, 1)}</span>
              <span className="text-sm font-medium text-ink-mute">%</span>
              <span className="ml-auto text-xs font-medium text-ink-mute">in +{soh.horizon_cycles} cycles</span>
            </div>
          ) : (
            <p className="mt-2 text-xs text-coral-fg">{soh.reason}</p>
          )}
        </div>
      </Card>

      <Card className={`flex flex-col justify-between ${pad}`}>
        <div>
          <div className="flex items-center justify-between gap-2">
            <span className={titleCls}>Future Usable Capacity</span>
            {onInspectShap && cap.available ? (
              <button
                type="button"
                onClick={() => onInspectShap("capacity")}
                className="shrink-0 rounded-[5px] border border-line bg-canvas px-2 py-0.5 text-[11px] font-semibold text-ink-2 hover:bg-surface hover:text-ink"
              >
                SHAP Drivers
              </button>
            ) : (
              <Badge tone="neutral">Forecast</Badge>
            )}
          </div>
          {cap.available ? (
            <div className="mt-2.5 flex items-baseline gap-1.5">
              <span className={numCls}>{fmt(cap.predicted_capacity_Ah, 3)}</span>
              <span className="text-sm font-medium text-ink-mute">Ah</span>
              <span className="ml-auto text-xs font-medium text-ink-mute">in +{cap.horizon_cycles} cycles</span>
            </div>
          ) : (
            <p className="mt-2 text-xs text-coral-fg">{cap.reason}</p>
          )}
        </div>
      </Card>

      <Card className={`flex flex-col justify-between ${pad}`}>
        <div>
          <div className="flex items-center justify-between gap-2">
            <span className={titleCls}>Remaining Useful Life</span>
            {onInspectShap && rul.available && !rul.already_at_eol ? (
              <button
                type="button"
                onClick={() => onInspectShap("rul")}
                className="shrink-0 rounded-[5px] border border-line bg-canvas px-2 py-0.5 text-[11px] font-semibold text-ink-2 hover:bg-surface hover:text-ink"
              >
                SHAP Drivers
              </button>
            ) : (
              <Badge tone={rul.is_censored ? "amber" : "neutral"}>Forecast</Badge>
            )}
          </div>
          {rul.available ? (
            <>
              <div className="mt-2.5 flex items-baseline gap-1.5">
                <span className={numCls}>{fmt(rul.predicted_rul_cycles, 0)}</span>
                <span className="text-sm font-medium text-ink-mute">cycles</span>
                <span className="ml-auto text-xs font-medium text-ink-mute">to {fmt(rul.eol_threshold_pct, 0)}% EoL</span>
              </div>
              {rul.already_at_eol ? <p className="mt-1.5 text-xs font-medium text-amber-fg">{rul.reason}</p> : null}
            </>
          ) : (
            <p className="mt-2 text-xs text-coral-fg">{rul.reason}</p>
          )}
        </div>
      </Card>

      <Card
        className={`flex flex-col justify-between ${pad} ${
          diagTone === "coral"
            ? "border-coral-line bg-coral-bg/35"
            : diagTone === "amber"
              ? "border-amber-line bg-amber-bg/35"
              : ""
        }`}
      >
        <div>
          <div className="flex items-center justify-between gap-1.5">
            <span className={titleCls}>Fault Diagnostics</span>
            <Badge tone={diagTone}>
              {anomaly.findings.length === 0
                ? "Normal"
                : `${anomaly.findings.length} Active`}
            </Badge>
          </div>
          {firstFinding ? (
            <>
              <div className="mt-2 text-[15px] font-bold leading-snug text-ink">
                {humanizeDiagnosticCode(firstFinding.code)}
              </div>
              <p className="mt-1 text-xs leading-snug text-ink-2 line-clamp-2" title={firstFinding.detail}>
                {firstFinding.detail}
              </p>
            </>
          ) : (
            <>
              <div className="mt-2 text-[15px] font-bold leading-snug text-sage-fg">
                No Active Faults
              </div>
              <p className="mt-1 text-xs leading-snug text-ink-2">
                Voltage, thermal, resistance &amp; fade rate within limits.
              </p>
            </>
          )}
        </div>
      </Card>
    </div>
  );
}
