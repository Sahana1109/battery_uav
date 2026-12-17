"use client";

import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { BatteryHistoryResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Card } from "./primitives";

const AXIS = { fontSize: 12.5, fontWeight: 700, fill: "#374151" };
const TIP = { border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 13, fontWeight: 600, boxShadow: "none" };

export function DegradationCharts({
  history,
  selectedCycle,
  mode = "both",
  chartHeight = 230,
}: {
  history: BatteryHistoryResponse | null;
  selectedCycle?: number | null;
  mode?: "both" | "health" | "resistance";
  chartHeight?: number;
}) {
  if (!history) {
    return (
      <div className={mode === "both" ? "grid grid-cols-1 gap-3 lg:grid-cols-2" : ""}>
        <div className="card h-[240px] animate-pulseDot" aria-hidden />
        {mode === "both" ? <div className="card h-[240px] animate-pulseDot" aria-hidden /> : null}
      </div>
    );
  }

  const rows = history.cycle_history;
  const hasImp = rows.some((r) => r.re_mOhm !== null || r.rct_mOhm !== null);

  return (
    <div className={mode === "both" ? "grid grid-cols-1 gap-3 lg:grid-cols-2" : ""}>
      {mode === "both" || mode === "health" ? (
      <Card>
        <div className="border-b border-line px-4 py-3">
          <h3 className="text-[15px] font-extrabold uppercase tracking-[0.03em] text-ink">
            Capacity Fade &amp; Battery Health Trend
          </h3>
          <p className="mt-0.5 text-[13.5px] font-semibold text-ink-2">
            Observed health &amp; usable capacity across {rows.length} valid discharge cycles
          </p>
        </div>
        <div className="p-3.5">
          <ResponsiveContainer width="100%" height={chartHeight}>
            <LineChart data={rows} margin={{ top: 14, right: 14, bottom: 6, left: 4 }}>
              <CartesianGrid stroke="#EAEAEA" vertical={false} />
              <XAxis dataKey="cycle_idx" tick={AXIS} />
              <YAxis yAxisId="soh" domain={["auto", 105]} tick={AXIS} width={54} tickFormatter={(v) => `${Math.round(Number(v))}%`} />
              <YAxis yAxisId="cap" orientation="right" domain={["auto", 2.2]} tick={AXIS} width={48} tickFormatter={(v) => `${fmt(Number(v), 1)}`} />
              <ReferenceLine yAxisId="soh" y={80} stroke="#D9695F" strokeDasharray="4 4" label={{ value: "80% End-of-Life", position: "insideBottomLeft", style: { fontSize: 12.5, fontWeight: 700, fill: "#9F2F2D" } }} />
              {selectedCycle ? (
                <ReferenceLine yAxisId="soh" x={selectedCycle} stroke="#1F6C9F" strokeWidth={2} label={{ value: `Cycle ${selectedCycle}`, position: "top", style: { fontSize: 12.5, fontWeight: 700, fill: "#1F6C9F" } }} />
              ) : null}
              <Tooltip contentStyle={TIP} labelFormatter={(c) => `Cycle ${c}`} />
              <Legend verticalAlign="top" height={32} iconType="plainline" wrapperStyle={{ fontSize: 13.5, fontWeight: 700 }} />
              <Line yAxisId="soh" type="monotone" dataKey="soh_initial_pct" name="Health vs. Initial (%)" stroke="#111111" strokeWidth={2.2} dot={false} isAnimationActive={false} />
              <Line yAxisId="soh" type="monotone" dataKey="soh_nominal_pct" name="Health vs. Rated Spec (%)" stroke="#6B9B76" strokeWidth={2} strokeDasharray="4 3" dot={false} isAnimationActive={false} />
              <Line yAxisId="cap" type="monotone" dataKey="capacity_Ah" name="Usable Capacity (Ah)" stroke="#1F6C9F" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
      ) : null}

      {mode === "both" || mode === "resistance" ? (
      <Card>
        <div className="border-b border-line px-4 py-3">
          <h3 className="text-[15px] font-extrabold uppercase tracking-[0.03em] text-ink">
            Internal Resistance &amp; Efficiency Over Life
          </h3>
          <p className="mt-0.5 text-[13.5px] font-semibold text-ink-2">
            {hasImp ? "Electrolyte (Re), charge-transfer resistance (Rct), and round-trip energy efficiency" : "No valid impedance test readings available for this cell"}
          </p>
        </div>
        <div className="p-3.5">
          <ResponsiveContainer width="100%" height={chartHeight}>
            <LineChart data={rows} margin={{ top: 14, right: 14, bottom: 6, left: 4 }}>
              <CartesianGrid stroke="#EAEAEA" vertical={false} />
              <XAxis dataKey="cycle_idx" tick={AXIS} />
              <YAxis yAxisId="r" tick={AXIS} width={48} tickFormatter={(v) => `${fmt(Number(v), 0)}`} />
              <YAxis yAxisId="eff" orientation="right" domain={[60, 105]} tick={AXIS} width={46} tickFormatter={(v) => `${v}%`} />
              {selectedCycle ? (
                <ReferenceLine yAxisId="r" x={selectedCycle} stroke="#1F6C9F" strokeWidth={2} />
              ) : null}
              <Tooltip contentStyle={TIP} labelFormatter={(c) => `Cycle ${c}`} />
              <Legend verticalAlign="top" height={32} iconType="plainline" wrapperStyle={{ fontSize: 13.5, fontWeight: 700 }} />
              <Line yAxisId="r" type="monotone" dataKey="re_mOhm" name="Electrolyte Resistance (mΩ)" stroke="#C9962B" strokeWidth={2.2} dot={false} connectNulls={false} isAnimationActive={false} />
              <Line yAxisId="r" type="monotone" dataKey="rct_mOhm" name="Charge-Transfer Resistance (mΩ)" stroke="#D9695F" strokeWidth={2.2} dot={false} connectNulls={false} isAnimationActive={false} />
              <Line yAxisId="eff" type="monotone" dataKey="energy_efficiency_pct" name="Energy Efficiency (%)" stroke="#1F6C9F" strokeWidth={2} strokeDasharray="4 3" dot={false} connectNulls={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
      ) : null}
    </div>
  );
}
