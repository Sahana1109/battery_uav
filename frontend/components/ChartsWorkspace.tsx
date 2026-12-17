"use client";

import { useState } from "react";
import type {
  BatteryHistoryResponse,
  BatteryPhysicsResponse,
  PredictionResponse,
} from "@/lib/types";
import { cx } from "@/lib/ui";
import { DegradationCharts } from "./DegradationCharts";
import { OperationalForecasts } from "./OperationalForecasts";
import { PhysicsAndPrognosticsPanel } from "./PhysicsAndPrognosticsPanel";
import { Card } from "./primitives";

type GraphTab = "degradation" | "operational" | "physics" | "all";

const TABS: { id: GraphTab; label: string }[] = [
  { id: "degradation", label: "Health & Resistance" },
  { id: "operational", label: "Operational (+10s)" },
  { id: "physics", label: "Physics & RUL" },
  { id: "all", label: "Show All" },
];

export function ChartsWorkspace({
  history,
  pred,
  physics,
  selectedCycle,
}: {
  history: BatteryHistoryResponse | null;
  pred: PredictionResponse | null;
  physics: BatteryPhysicsResponse | null;
  selectedCycle?: number | null;
}) {
  const [tab, setTab] = useState<GraphTab>("degradation");

  return (
    <div className="flex flex-col gap-3">
      <Card className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
        <div>
          <span className="eyebrow !text-[10.5px]">Telemetry &amp; Prognostic Graphs</span>
          <p className="text-xs text-ink-mute">Switch between views or expand all charts</p>
        </div>
        <div role="tablist" aria-label="Telemetry graph views" className="flex flex-wrap rounded-[8px] border border-line bg-canvas p-0.5">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              onClick={() => setTab(t.id)}
              className={cx(
                "rounded-[6px] px-3 py-1 text-xs font-medium transition-colors",
                tab === t.id ? "bg-ink text-white" : "text-ink-2 hover:text-ink",
              )}
            >
              {t.label}
            </button>
          ))}
        </div>
      </Card>

      {tab === "degradation" || tab === "all" ? (
        <DegradationCharts history={history} selectedCycle={selectedCycle} />
      ) : null}

      {tab === "operational" || tab === "all" ? (
        <OperationalForecasts pred={pred} />
      ) : null}

      {tab === "physics" || tab === "all" ? (
        <PhysicsAndPrognosticsPanel physics={physics} />
      ) : null}
    </div>
  );
}
