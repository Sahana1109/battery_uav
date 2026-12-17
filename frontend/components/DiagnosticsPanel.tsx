"use client";

import { AlertOctagon, AlertTriangle, CheckCircle2, Info } from "lucide-react";
import { humanizeDiagnosticCode } from "@/lib/labels";
import type { PredictionResponse } from "@/lib/types";
import { anomalyTone, fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

export function DiagnosticsPanel({ pred }: { pred: PredictionResponse | null }) {
  if (!pred) {
    return <div className="card h-[54px] animate-pulseDot" aria-hidden />;
  }

  const { anomaly } = pred;
  const tone = anomalyTone(anomaly.overall_category);

  return (
    <Card className="flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
        <div className="flex items-center gap-2 text-xs">
          <Badge tone={tone}>{anomaly.overall_category}</Badge>
          <span className="font-semibold text-ink">Anomaly &amp; Fault Diagnostics</span>
          <span className="text-ink-mute">
            {anomaly.findings.length === 0
              ? "· Voltage, thermal, resistance & fade rate within limits"
              : `· ${anomaly.findings.length} active finding${anomaly.findings.length > 1 ? "s" : ""}`}
          </span>
        </div>
        <span className="num text-xs text-ink-mute">
          Isolation Forest Score:{" "}
          <b className="text-ink">
            {anomaly.statistical_anomaly_score !== null ? fmt(anomaly.statistical_anomaly_score, 4) : "—"}
          </b>
        </span>
      </div>

      {anomaly.findings.length > 0 ? (
        <div className="grid grid-cols-1 gap-2 border-t border-line px-4 py-2.5 md:grid-cols-2">
          {anomaly.findings.map((f, idx) => {
            const fTone = anomalyTone(f.category);
            const Icon = f.category === "Confirmed Engineering Fault" ? AlertOctagon : f.category === "Data Quality Error" ? Info : AlertTriangle;
            const boxCls =
              fTone === "coral"
                ? "border-coral-line bg-coral-bg text-coral-fg"
                : fTone === "amber"
                ? "border-amber-line bg-amber-bg text-amber-fg"
                : "border-line bg-canvas text-ink-2";
            return (
              <div key={`${f.code}-${idx}`} className={`rounded-[7px] border px-3 py-2 text-xs ${boxCls}`}>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <Icon size={13} aria-hidden />
                    <span>{humanizeDiagnosticCode(f.code)}</span>
                  </div>
                  <span className="rounded bg-white/60 px-1.5 py-0.5 text-[9.5px] font-semibold uppercase">{f.severity}</span>
                </div>
                <p className="mt-0.5 leading-snug">{f.detail}</p>
              </div>
            );
          })}
        </div>
      ) : null}
    </Card>
  );
}
