"use client";

import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BatteryPhysicsResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

const AXIS = { fontSize: 11, fill: "#787774" };
const TIP = { border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12, boxShadow: "none" };

export function PhysicsAndPrognosticsPanel({ physics }: { physics: BatteryPhysicsResponse | null }) {
  if (!physics) {
    return (
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card h-[120px] animate-pulseDot" aria-hidden />
        ))}
      </div>
    );
  }

  if (!physics.available || !physics.ecm_ekf || !physics.particle_filter_rul) {
    return (
      <Card className="p-4">
        <div className="flex items-center justify-between">
          <span className="eyebrow">2RC-ECM · EKF SoC/SoP · Particle Filter RUL</span>
          <Badge tone="amber">Withheld</Badge>
        </div>
        <p className="mt-2 text-xs text-coral-fg">{physics.reason ?? "Physics estimation unavailable for this cell."}</p>
      </Card>
    );
  }

  const ekf = physics.ecm_ekf;
  const pf = physics.particle_filter_rul;
  const driftTone = ekf.coulomb_drift_detected ? "coral" : "sage";

  const chartData = pf.projected_soh_horizons.map((pt) => ({
    horizon: `+${pt.horizon_cycles}c`,
    target_cycle: pt.target_cycle_idx,
    median: pt.median_soh_pct,
    band: [pt.p05_soh_pct, pt.p95_soh_pct] as [number, number],
    p05: pt.p05_soh_pct,
    p95: pt.p95_soh_pct,
  }));

  return (
    <Card>
      <CardHeader
        title={`2RC-ECM Physics & Particle Filter RUL · ${pf.n_particles} Particles`}
        sub={`Sequential Monte Carlo projection to ${fmt(pf.eol_threshold_pct, 0)}% SoH retirement threshold`}
        right={
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={driftTone}>{ekf.coulomb_drift_detected ? "Drift Fault" : "Coulomb Aligned"}</Badge>
            <Badge tone={pf.rul_median_cycles <= 20 ? "coral" : pf.rul_median_cycles <= 50 ? "amber" : "sage"}>
              Median RUL: {fmt(pf.rul_median_cycles, 0)} cyc
            </Badge>
            <Badge tone="neutral">
              90% CI: {fmt(pf.rul_lower_p05_cycles, 0)}–{fmt(pf.rul_upper_p95_cycles, 0)} cyc
            </Badge>
          </div>
        }
      />

      <div className="space-y-3 p-4">
        <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
          <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
            <div className="eyebrow !text-[10px]">EKF Closed-Loop SoC</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">
              {fmt(ekf.soc_ekf_mid_pct, 1)}% <span className="text-xs font-normal text-ink-mute">±{fmt(ekf.ekf_soc_std_pct, 1)}%</span>
            </div>
          </div>
          <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
            <div className="eyebrow !text-[10px]">Coulomb Drift Check</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">
              {fmt(ekf.max_abs_coulomb_drift_pct, 2)}% <span className="text-xs font-normal text-ink-mute">/ 12.0% limit</span>
            </div>
          </div>
          <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
            <div className="eyebrow !text-[10px]">State of Power (10s SoP)</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">
              {fmt(ekf.sop_discharge_mid_w, 1)} W <span className="text-xs font-normal text-ink-mute">({fmt(ekf.sop_max_discharge_a, 2)} A)</span>
            </div>
          </div>
          <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
            <div className="eyebrow !text-[10px]">Hybrid Physics-NN SoH</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">
              {physics.hybrid_soh_nn_pct !== null && physics.hybrid_soh_nn_pct !== undefined
                ? `${fmt(physics.hybrid_soh_nn_pct, 1)}%`
                : "—"}{" "}
              <span className="text-xs font-normal text-ink-mute">Cycle {physics.cycle_idx}</span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[240px_1fr]">
          <div className="flex flex-col justify-between gap-1.5 rounded-[8px] border border-line bg-canvas/60 p-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Current Cycle</span>
              <span className="num font-semibold text-ink">{pf.current_cycle_idx}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Median RUL</span>
              <span className="num font-semibold text-ink">{fmt(pf.rul_median_cycles, 1)} cycles</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Mean RUL</span>
              <span className="num font-semibold text-ink">{fmt(pf.rul_mean_cycles, 1)} cycles</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Credible Band (p05–p95)</span>
              <span className="num font-semibold text-ink">
                {fmt(pf.rul_lower_p05_cycles, 0)} – {fmt(pf.rul_upper_p95_cycles, 0)}
              </span>
            </div>
            <div className="flex items-center justify-between border-t border-line pt-1.5">
              <span className="text-ink-mute">P(EoL ≤ 50 cycles)</span>
              <span className="num font-semibold text-ink">{fmt(pf.eol_within_50_cycles_prob * 100, 1)}%</span>
            </div>
          </div>

          <div className="w-full">
            <ResponsiveContainer width="100%" height={195}>
              <ComposedChart data={chartData} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid stroke="#EAEAEA" vertical={false} />
                <XAxis dataKey="horizon" tick={AXIS} />
                <YAxis domain={[55, 105]} tick={AXIS} width={44} tickFormatter={(v) => `${v}%`} />
                <ReferenceLine
                  y={pf.eol_threshold_pct}
                  stroke="#D9695F"
                  strokeDasharray="4 4"
                  label={{ value: `${pf.eol_threshold_pct}% EoL`, position: "insideBottomLeft", style: { ...AXIS, fill: "#9F2F2D" } }}
                />
                <Tooltip contentStyle={TIP} />
                <Area type="monotone" dataKey="band" name="90% Particle Band (p05–p95)" fill="#1F6C9F" fillOpacity={0.14} stroke="none" isAnimationActive={false} />
                <Line type="monotone" dataKey="p95" name="p95 Upper (%)" stroke="#1F6C9F" strokeDasharray="3 3" strokeWidth={1} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="p05" name="p05 Lower (%)" stroke="#1F6C9F" strokeDasharray="3 3" strokeWidth={1} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="median" name="Median Projected SoH (%)" stroke="#111111" strokeWidth={2.2} dot={{ r: 3 }} isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </Card>
  );
}
