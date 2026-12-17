"use client";

import { useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import type {
  BatteryHistoryResponse,
  BatteryPhysicsResponse,
  PackEvaluateResponse,
  PredictionResponse,
} from "@/lib/types";
import { ChartsWorkspace } from "./ChartsWorkspace";
import { Card } from "./primitives";
import { ShapAttributionPanel, type ShapMetricKey } from "./ShapAttributionPanel";

export function PrognosticsSection({
  pred,
  history,
  physics,
  pack,
  selectedCycle,
}: {
  pred: PredictionResponse | null;
  history: BatteryHistoryResponse | null;
  physics: BatteryPhysicsResponse | null;
  pack: PackEvaluateResponse | null;
  selectedCycle?: number | null;
}) {
  const [expanded, setExpanded] = useState(false);
  const [shapMetric, setShapMetric] = useState<ShapMetricKey>("soh");

  return (
    <div className="flex flex-col gap-3">
      {/* Progressive Disclosure Toggle for Detailed Graphs & SHAP */}
      <Card className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
        <div className="text-xs text-ink-mute">
          <b className="text-ink">Detailed Graphs &amp; Explanations:</b> Capacity fade, DCIR resistance, +10s operational forecasts, Particle Filter RUL &amp; SHAP attribution
        </div>
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="inline-flex items-center gap-1.5 rounded-[6px] border border-line bg-surface px-3 py-1.5 text-xs font-semibold text-ink hover:bg-canvas"
        >
          {expanded ? <ChevronUp size={14} aria-hidden /> : <ChevronDown size={14} aria-hidden />}
          {expanded ? "Hide Detailed Graphs & SHAP" : "Show Detailed Graphs & SHAP"}
        </button>
      </Card>

      {expanded ? (
        <div className="flex flex-col gap-3">
          <ChartsWorkspace
            history={history}
            pred={pred}
            physics={physics}
            selectedCycle={selectedCycle}
          />
          <ShapAttributionPanel
            pred={pred}
            physics={physics}
            pack={pack}
            selectedMetric={shapMetric}
            onSelectMetric={setShapMetric}
          />
        </div>
      ) : null}
    </div>
  );
}
