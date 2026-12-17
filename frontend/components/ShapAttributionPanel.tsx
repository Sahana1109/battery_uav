"use client";

import { useMemo } from "react";
import { Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { humanizeFeature } from "@/lib/labels";
import { buildDynamicShapExplanation } from "@/lib/shapExplain";
import type {
  BatteryPhysicsResponse,
  PackEvaluateResponse,
  PredictionResponse,
  ShapExplanation,
} from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Card } from "./primitives";

export type ShapMetricKey =
  | "soh"
  | "capacity"
  | "rul"
  | "power"
  | "voltage"
  | "current"
  | "energy"
  | "temperature"
  | "anomaly"
  | "hybrid_soh_nn"
  | "pack_soh"
  | "pack_rul"
  | "pack_anomaly";

interface ShapEntry {
  key: ShapMetricKey;
  label: string;
  scope: "Cell" | "Pack";
  unit: string;
  predictionText: string;
  contextLabel: string;
  shap?: ShapExplanation | null;
  unavailableReason?: string;
}

export function ShapAttributionPanel({
  pred,
  physics,
  pack,
  selectedMetric,
  onSelectMetric,
  compact = false,
}: {
  pred: PredictionResponse | null;
  physics: BatteryPhysicsResponse | null;
  pack: PackEvaluateResponse | null;
  selectedMetric: ShapMetricKey;
  onSelectMetric: (m: ShapMetricKey) => void;
  compact?: boolean;
}) {
  const entries = useMemo<Record<ShapMetricKey, ShapEntry>>(() => {
    const bid = pred?.battery_id ?? physics?.battery_id ?? "Cell";
    const op = pred?.operational_forecast;
    const packAttr = pack?.pack_shap_attribution;
    const packCtx = packAttr?.available
      ? `Pack ${packAttr.focus_cell_id}${packAttr.focus_battery_id ? ` (${packAttr.focus_battery_id})` : ""}`
      : "4S Pack";

    return {
      soh: {
        key: "soh",
        label: "Future Battery Health",
        scope: "Cell",
        unit: "%",
        predictionText: pred?.soh_forecast.available ? `${fmt(pred.soh_forecast.predicted_soh_pct, 2)}%` : "Withheld",
        contextLabel: bid,
        shap: pred?.soh_forecast.shap_explanation,
        unavailableReason: pred?.soh_forecast.reason,
      },
      capacity: {
        key: "capacity",
        label: "Future Capacity",
        scope: "Cell",
        unit: "Ah",
        predictionText: pred?.capacity_forecast.available ? `${fmt(pred.capacity_forecast.predicted_capacity_Ah, 3)} Ah` : "Withheld",
        contextLabel: bid,
        shap: pred?.capacity_forecast.shap_explanation,
        unavailableReason: pred?.capacity_forecast.reason,
      },
      rul: {
        key: "rul",
        label: "Remaining Useful Life",
        scope: "Cell",
        unit: "cyc",
        predictionText: pred?.rul_forecast.available ? `${fmt(pred.rul_forecast.predicted_rul_cycles, 1)} cycles` : "Unavailable",
        contextLabel: bid,
        shap: pred?.rul_forecast.shap_explanation,
        unavailableReason: pred?.rul_forecast.reason,
      },
      power: {
        key: "power",
        label: "Operational Power",
        scope: "Cell",
        unit: "W",
        predictionText: op?.available && op.power ? `${fmt(op.power.predicted_W, 2)} W` : "Unavailable",
        contextLabel: bid,
        shap: op?.power?.shap,
        unavailableReason: op?.reason,
      },
      voltage: {
        key: "voltage",
        label: "Operational Voltage",
        scope: "Cell",
        unit: "V",
        predictionText: op?.available && op.voltage ? `${fmt(op.voltage.predicted_V, 3)} V` : "Unavailable",
        contextLabel: bid,
        shap: op?.voltage?.shap,
        unavailableReason: op?.reason,
      },
      current: {
        key: "current",
        label: "Operational Current",
        scope: "Cell",
        unit: "A",
        predictionText: op?.available && op.current ? `${fmt(op.current.predicted_A, 3)} A` : "Unavailable",
        contextLabel: bid,
        shap: op?.current?.shap,
        unavailableReason: op?.reason,
      },
      energy: {
        key: "energy",
        label: "Remaining Energy",
        scope: "Cell",
        unit: "Wh",
        predictionText: op?.available && op.energy ? `${fmt(op.energy.predicted_remaining_Wh, 2)} Wh` : "Unavailable",
        contextLabel: bid,
        shap: op?.energy?.shap,
        unavailableReason: op?.reason,
      },
      temperature: {
        key: "temperature",
        label: "Operational Temp",
        scope: "Cell",
        unit: "°C",
        predictionText: op?.available && op.temperature ? `${fmt(op.temperature.predicted_degC, 2)} °C` : "Unavailable",
        contextLabel: bid,
        shap: op?.temperature?.shap,
        unavailableReason: op?.reason,
      },
      anomaly: {
        key: "anomaly",
        label: "Anomaly Score (IF)",
        scope: "Cell",
        unit: "",
        predictionText: pred?.anomaly ? `${fmt(pred.anomaly.statistical_anomaly_score, 4)}` : "Unavailable",
        contextLabel: bid,
        shap: pred?.anomaly?.shap_explanation,
      },
      hybrid_soh_nn: {
        key: "hybrid_soh_nn",
        label: "Hybrid SoH NN",
        scope: "Cell",
        unit: "%",
        predictionText:
          physics?.available && physics.hybrid_soh_nn_pct !== null && physics.hybrid_soh_nn_pct !== undefined
            ? `${fmt(physics.hybrid_soh_nn_pct, 2)}%`
            : "Unavailable",
        contextLabel: bid,
        shap: physics?.hybrid_soh_shap,
        unavailableReason: physics?.reason,
      },
      pack_soh: {
        key: "pack_soh",
        label: "Pack Focus SoH",
        scope: "Pack",
        unit: "%",
        predictionText: packAttr?.focus_soh_pct !== null && packAttr?.focus_soh_pct !== undefined ? `${fmt(packAttr.focus_soh_pct, 2)}%` : "Pending",
        contextLabel: packCtx,
        shap: packAttr?.soh_shap,
        unavailableReason: packAttr?.reason ?? "Run Pack Simulation below to inspect pack focus cell SHAP.",
      },
      pack_rul: {
        key: "pack_rul",
        label: "Pack Focus RUL",
        scope: "Pack",
        unit: "cyc",
        predictionText: packAttr?.focus_rul_cycles !== null && packAttr?.focus_rul_cycles !== undefined ? `${fmt(packAttr.focus_rul_cycles, 1)} cycles` : "Pending",
        contextLabel: packCtx,
        shap: packAttr?.rul_shap,
        unavailableReason: packAttr?.reason ?? "Run Pack Simulation below to inspect pack focus cell SHAP.",
      },
      pack_anomaly: {
        key: "pack_anomaly",
        label: "Pack Focus Anomaly",
        scope: "Pack",
        unit: "",
        predictionText: packAttr?.anomaly_shap?.prediction_value !== undefined ? `${fmt(packAttr.anomaly_shap.prediction_value, 4)}` : "Pending",
        contextLabel: packCtx,
        shap: packAttr?.anomaly_shap,
        unavailableReason: packAttr?.reason ?? "Run Pack Simulation below to inspect pack focus cell SHAP.",
      },
    };
  }, [pred, physics, pack]);

  const active = entries[selectedMetric] ?? entries.soh;
  const shap = active.shap;

  const barData = useMemo(() => {
    if (!shap?.top_factors?.length) return [];
    return shap.top_factors.map((f) => ({
      name: humanizeFeature(f.feature),
      shap: f.shap_contribution,
      absShap: Math.abs(f.shap_contribution),
      rawVal: f.feature_value,
    }));
  }, [shap]);

  return (
    <div id="shap-attribution-panel">
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
        <span className="text-[15.5px] font-extrabold uppercase tracking-[0.04em] text-ink">
          Prediction Drivers
        </span>
        <label className="flex items-center gap-2 rounded-[9px] border-2 border-sky-fg/45 bg-sky-bg/40 px-2.5 py-1">
          <span className="text-[13px] font-extrabold uppercase tracking-[0.05em] text-sky-fg">
            Target
          </span>
          <select
            aria-label="Select SHAP target prediction"
            value={active.key}
            onChange={(e) => onSelectMetric(e.target.value as ShapMetricKey)}
            className="h-8 rounded-[6px] border-2 border-sky-fg/60 bg-surface px-2.5 text-[13.5px] font-extrabold text-ink shadow-xs outline-none focus:border-ink"
          >
            {(Object.values(entries) as ShapEntry[]).map((item) => (
              <option key={item.key} value={item.key}>
                {item.scope === "Pack" ? `Pack · ${item.label.replace("Pack Focus ", "")}` : item.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="space-y-3 p-3.5">
        {/* Highlighted Plain-English Drivers */}
        <div className="rounded-[9px] border border-sky-fg/25 bg-sky-bg/35 px-3.5 py-2.5">
          <div className="text-[15px] font-extrabold text-ink">
            {active.label}: <span className="num">{active.predictionText}</span>
          </div>
          <p className="mt-1 text-[14px] font-bold leading-relaxed text-ink">
            {buildDynamicShapExplanation(active.label, active.shap, active.unavailableReason, active.contextLabel)}
          </p>
          {!shap?.top_factors?.length && shap?.note ? (
            <p className="mt-1 flex items-start gap-1 text-[12px] font-semibold text-ink-2">
              <Info size={13} className="mt-0.5 shrink-0" aria-hidden />
              <span>{shap.note}</span>
            </p>
          ) : null}
        </div>

        {/* Feature Impact Bar Chart */}
        {shap && barData.length > 0 ? (
          <div className="rounded-[8px] border border-line bg-surface p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[12.5px] font-extrabold uppercase tracking-[0.04em] text-ink">
                Factor Impact
              </span>
              <div className="flex items-center gap-3 text-[12px] font-bold">
                <span className="text-sage-fg">+ Increases</span>
                <span className="text-coral-fg">− Decreases</span>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={compact ? 195 : 215}>
              <BarChart data={barData} layout="vertical" margin={{ top: 4, right: 18, bottom: 4, left: 8 }}>
                <CartesianGrid stroke="#EAEAEA" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 12, fontWeight: 700, fill: "#374151" }} />
                <YAxis type="category" dataKey="name" width={175} tick={{ fontSize: 12, fontWeight: 600, fill: "#111827" }} />
                <ReferenceLine x={0} stroke="#787774" strokeDasharray="3 3" />
                <Tooltip
                  contentStyle={{ border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12.5, fontWeight: 600 }}
                  formatter={(val, _name, item) => [
                    `${Number(val) >= 0 ? "+" : ""}${fmt(Number(val), 4)}${active.unit ? ` ${active.unit}` : ""} (input=${fmt(item?.payload?.rawVal, 3)})`,
                    "SHAP Value",
                  ]}
                />
                <Bar dataKey="shap" radius={[3, 3, 3, 3]} isAnimationActive={false}>
                  {barData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.shap >= 0 ? "#2f7d5b" : "#c84b31"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : null}
      </div>
    </Card>
    </div>
  );
}
