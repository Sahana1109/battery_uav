"use client";

import { useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { PredictionResponse } from "@/lib/types";
import { cx, fmt } from "@/lib/ui";
import { Badge, Card } from "./primitives";

type OpTab = "voltage" | "current" | "power" | "energy" | "temperature";

const OP_META: Record<OpTab, { label: string; unit: string; actualKey: string; predKey: string }> = {
  voltage: { label: "Terminal Voltage Forecast", unit: "V", actualKey: "actual_future_voltage_V", predKey: "pred_voltage_V" },
  current: { label: "Discharge Current Forecast", unit: "A", actualKey: "actual_future_current_A", predKey: "pred_current_A" },
  power: { label: "Power Output Forecast (P = V × I)", unit: "W", actualKey: "actual_future_power_W", predKey: "pred_power_W" },
  energy: { label: "Remaining Cycle Energy", unit: "Wh", actualKey: "actual_rem_energy_Wh", predKey: "pred_rem_energy_Wh" },
  temperature: { label: "Cell Temperature Forecast", unit: "°C", actualKey: "actual_future_temp_degC", predKey: "pred_temp_degC" },
};

export function OperationalForecasts({
  pred,
  chartHeight = 205,
  compact = false,
}: {
  pred: PredictionResponse | null;
  chartHeight?: number;
  compact?: boolean;
}) {
  const [tab, setTab] = useState<OpTab>("power");

  if (!pred) {
    return <div className="card h-[360px] animate-pulseDot" aria-hidden />;
  }

  const op = pred.operational_forecast;
  const meta = OP_META[tab];

  let summaryStats: { now?: number; actualFuture?: number; predicted?: number; lo?: number; hi?: number } = {};
  if (op.available) {
    if (tab === "voltage" && op.voltage) {
      summaryStats = {
        now: op.voltage.actual_now_V, actualFuture: op.voltage.actual_future_V,
        predicted: op.voltage.predicted_V, lo: op.voltage.lower_bound, hi: op.voltage.upper_bound,
      };
    } else if (tab === "current" && op.current) {
      summaryStats = {
        now: op.current.actual_now_A, actualFuture: op.current.actual_future_A,
        predicted: op.current.predicted_A, lo: op.current.lower_bound, hi: op.current.upper_bound,
      };
    } else if (tab === "power" && op.power) {
      summaryStats = {
        now: op.power.actual_now_W, actualFuture: op.power.actual_future_W,
        predicted: op.power.predicted_W, lo: op.power.lower_bound, hi: op.power.upper_bound,
      };
    } else if (tab === "energy" && op.energy) {
      summaryStats = {
        now: op.energy.cumulative_delivered_Wh, actualFuture: op.energy.actual_remaining_Wh,
        predicted: op.energy.predicted_remaining_Wh, lo: op.energy.lower_bound, hi: op.energy.upper_bound,
      };
    } else if (tab === "temperature" && op.temperature) {
      summaryStats = {
        now: op.temperature.actual_now_degC, actualFuture: op.temperature.actual_future_degC,
        predicted: op.temperature.predicted_degC, lo: op.temperature.lower_bound, hi: op.temperature.upper_bound,
      };
    }
  }

  return (
    <Card className="flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
        <div>
          <h3 className="text-[15px] font-extrabold uppercase tracking-[0.03em] text-ink">
            {meta.label}
          </h3>
          <p className="mt-0.5 text-[13.5px] font-semibold text-ink-2">
            {op.available
              ? `Cycle ${op.cycle_idx} · +${fmt(op.horizon_seconds, 0)} s ahead across discharge profile`
              : op.reason}
          </p>
        </div>
        <div role="group" aria-label="Operational forecast target" className="flex flex-wrap gap-1 rounded-[8px] border border-line p-1">
          {(Object.keys(OP_META) as OpTab[]).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={tab === k}
              onClick={() => setTab(k)}
              className={cx(
                "rounded-[6px] px-3 py-1 text-[13px] font-bold transition",
                tab === k ? "bg-ink text-white" : "text-ink-2 hover:bg-canvas",
              )}
            >
              {k === "energy" ? "Energy" : k.charAt(0).toUpperCase() + k.slice(1)}
            </button>
          ))}
        </div>
      </div>
      {op.available ? (
        <div className={compact ? "flex flex-col gap-2 p-3.5" : "flex flex-col gap-2.5 p-3.5"}>
          {!compact ? (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-1.5">
              <div className="eyebrow !text-[10px]">{tab === "energy" ? "Delivered So Far" : "Current Reading"}</div>
              <div className="num text-sm font-semibold text-ink">{fmt(summaryStats.now, 3)} {meta.unit}</div>
            </div>
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-1.5">
              <div className="eyebrow !text-[10px]">Observed Future</div>
              <div className="num text-sm font-semibold text-ink">{fmt(summaryStats.actualFuture, 3)} {meta.unit}</div>
            </div>
            <div className="rounded-[8px] border border-sage-line bg-sage-bg px-3 py-1.5">
              <div className="eyebrow !text-[10px]">AI Forecast</div>
              <div className="num text-sm font-semibold text-sage-fg">{fmt(summaryStats.predicted, 3)} {meta.unit}</div>
            </div>
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-1.5">
              <div className="eyebrow !text-[10px]">90% Expected Range</div>
              <div className="num text-sm font-medium text-ink">{fmt(summaryStats.lo, 2)} – {fmt(summaryStats.hi, 2)} {meta.unit}</div>
            </div>
          </div>
          ) : (
            <div className="flex flex-wrap items-center gap-4 text-[13.5px] font-semibold text-ink-2">
              <span>Now: <b className="num font-extrabold text-ink">{fmt(summaryStats.now, 2)} {meta.unit}</b></span>
              <span>AI Forecast: <b className="num font-extrabold text-sage-fg">{fmt(summaryStats.predicted, 2)} {meta.unit}</b></span>
            </div>
          )}

          <div className="w-full">
            <ResponsiveContainer width="100%" height={chartHeight}>
              <LineChart data={pred.operational_trajectory} margin={{ top: 10, right: 14, bottom: 6, left: 4 }}>
                <CartesianGrid stroke="#EAEAEA" vertical={false} />
                <XAxis dataKey="time_s" tick={{ fontSize: 12.5, fontWeight: 700, fill: "#374151" }} tickFormatter={(v) => `${v}s`} />
                <YAxis tick={{ fontSize: 12.5, fontWeight: 700, fill: "#374151" }} width={56} tickFormatter={(v) => fmt(Number(v), tab === "voltage" ? 2 : 1)} />
                <Tooltip
                  contentStyle={{ border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 13, fontWeight: 600, boxShadow: "none" }}
                  labelFormatter={(t) => `Elapsed Time: ${t} s`}
                  formatter={(v, n) => [`${fmt(Number(v), 3)} ${meta.unit}`, String(n)]}
                />
                <Legend verticalAlign="top" height={30} iconType="plainline" wrapperStyle={{ fontSize: 13.5, fontWeight: 700 }} />
                <Line type="monotone" dataKey={meta.actualKey} name="Observed Value" stroke="#111111" strokeWidth={2.2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey={meta.predKey} name="AI Forecast" stroke="#1F6C9F" strokeWidth={2.2} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : (
        <div className="p-4">
          <Badge tone="amber">Unavailable</Badge>
          <p className="mt-2 text-xs text-ink-mute">{op.reason}</p>
        </div>
      )}
    </Card>
  );
}
