"use client";

import { humanizeDiagnosticCode, humanizeFeature, humanizePartition } from "@/lib/labels";
import type { BatteryOverviewResponse, ModelPerformanceResponse, PredictionResponse } from "@/lib/types";
import { fmt, resolveEffectiveSoh } from "@/lib/ui";
import { DUTY_PROFILES, evaluateDutyProfile } from "./MissionReadiness";

export function InspectionReport({
  overview,
  pred,
  perf,
  generatedAt,
}: {
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
  perf: ModelPerformanceResponse | null;
  generatedAt: string | null;
}) {
  if (!overview || !pred) return null;

  const dm = overview.direct_measurements;
  const kpi = overview.calculated_kpis;
  const qc = overview.quality_and_censoring;
  const op = pred.operational_forecast;
  const m = pred.maintenance;
  const r = pred.readiness;
  const anom = pred.anomaly;

  const profileEvals = DUTY_PROFILES.map((p) => ({
    profile: p,
    eval: evaluateDutyProfile(p, overview, pred),
  }));
  const stdEligibility = profileEvals[1]?.eval;

  const lifecycleLabel = qc.is_censored
    ? "Ongoing (Above 80% Limit)"
    : qc.eol_cycle_idx !== null && overview.selected_cycle_idx < qc.eol_cycle_idx
    ? `Above 80% here (EoL @ Cyc ${qc.eol_cycle_idx})`
    : `End-of-Life @ Cycle ${qc.eol_cycle_idx}`;

  const impedanceConditionLabel =
    qc.imp_condition_warning ||
    (dm.imp_ambient_temp_c !== null
      ? `Verified @ ${fmt(dm.imp_ambient_temp_c, 0)} \u00b0C`
      : "No EIS sweep recorded at this cycle");

  const { value: effectiveSoh, usesRatedBaseline: hasLowInitBaseline } = resolveEffectiveSoh(
    kpi.soh_initial_pct,
    kpi.soh_nominal_pct,
  );
  const sohDisplay = hasLowInitBaseline
    ? `${fmt(effectiveSoh, 2)}% (rated)`
    : `${fmt(effectiveSoh, 2)}%`;

  const clippedSohLower =
    pred.soh_forecast.lower_bound !== undefined
      ? Math.max(0, Math.min(100, pred.soh_forecast.lower_bound))
      : undefined;
  const clippedSohUpper =
    pred.soh_forecast.upper_bound !== undefined
      ? Math.max(0, Math.min(100, pred.soh_forecast.upper_bound))
      : undefined;

  return (
    <div className="hidden print:block text-[9.5px] leading-tight text-ink">
      <div className="flex items-start justify-between border-b-2 border-ink pb-2">
        <div>
          <div className="text-[8.5px] font-semibold uppercase tracking-[0.12em] text-ink-mute">
            NASA Li-Ion Battery Prognostics &amp; Health Intelligence Report
          </div>
          <h1 className="mt-0.5 text-[17px] font-bold tracking-tight text-ink">
            Cell Inspection Dossier &mdash; {overview.battery_id}
          </h1>
          <p className="mt-0.5 text-[9.5px] text-ink-mute">
            Chemistry: {overview.chemistry} &middot; {humanizePartition(overview.split)} &middot; Cycle {overview.selected_cycle_idx} of{" "}
            {dm.total_valid_cycles} &middot; Chamber {fmt(dm.ambient_temperature_degC, 0)} &deg;C &middot; Age {fmt(dm.elapsed_days, 1)} days
          </p>
        </div>
        <div className="text-right">
          <div className="inline-block rounded border border-ink px-2 py-0.5 text-[9px] font-bold uppercase">
            {m.status} &middot; Readiness: {r.readiness_status}
          </div>
          <div className="mt-0.5 text-[8.5px] text-ink-mute">Generated: {generatedAt || "Current Session"}</div>
        </div>
      </div>

      <section className="print-section mt-2 rounded border border-line bg-canvas/40 px-2.5 py-1.5">
        <h2 className="text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          1. Test Cohort, Data Quality &amp; Lifecycle Audit
        </h2>
        <div className="mt-1 grid grid-cols-4 gap-x-2 gap-y-0.5 text-[9px]">
          <div>
            Cycle Quality: <b>{qc.is_clean_cycle ? "Verified Clean" : "Flagged"}</b>
          </div>
          <div>
            Crash Cohort: <b>{qc.is_crashed_cohort ? "YES (Quarantined)" : "No"}</b>
          </div>
          <div>
            Lifecycle: <b>{lifecycleLabel}</b>
          </div>
          <div>
            Specified EoL: <b>{qc.documented_eol_Ah !== null ? `${fmt(qc.documented_eol_Ah, 1)} Ah` : "Not reached"}</b>
          </div>
          <div>
            Early Cutoffs: <b>{qc.early_voltage_cutoffs ?? 0}</b> &middot; Partial Stops: <b>{qc.partial_test_stops ?? 0}</b>
          </div>
          <div>
            Filtered EIS Fits: <b>{qc.invalid_eis_fits}</b>
          </div>
          <div className="col-span-2">
            Impedance Condition: <b>{impedanceConditionLabel}</b>
          </div>
        </div>
      </section>

      <section className="print-section mt-2">
        <h2 className="border-b border-line pb-0.5 text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          2. Cycle Measurements &amp; Engineering Health Indicators
        </h2>
        <table className="mt-1 w-full border-collapse text-[9px]">
          <thead>
            <tr className="border-b border-line bg-canvas text-left text-[8.5px] uppercase text-ink-mute">
              <th className="px-1.5 py-0.5">Indicator</th>
              <th className="px-1.5 py-0.5">Value</th>
              <th className="px-1.5 py-0.5">Source</th>
              <th className="px-1.5 py-0.5">Indicator</th>
              <th className="px-1.5 py-0.5">Value</th>
              <th className="px-1.5 py-0.5">Source</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Usable Capacity</td>
              <td className="num px-1.5 py-0.5 font-semibold">{fmt(dm.capacity_Ah, 4)} Ah</td>
              <td className="px-1.5 py-0.5 text-ink-mute">Recorded</td>
              <td className="px-1.5 py-0.5 font-medium">Battery Health (vs. Initial)</td>
              <td className="num px-1.5 py-0.5 font-semibold">{sohDisplay}</td>
              <td className="px-1.5 py-0.5 text-ink-mute">
                Derived ({fmt(dm.initial_validated_cap_Ah, 3)} Ah init)
              </td>
            </tr>
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Terminal Voltage / Current</td>
              <td className="num px-1.5 py-0.5">{fmt(dm.voltage_V, 3)} V / {fmt(dm.current_A, 3)} A</td>
              <td className="px-1.5 py-0.5 text-ink-mute">Recorded</td>
              <td className="px-1.5 py-0.5 font-medium">Battery Health (vs. 2.0 Ah Spec)</td>
              <td className="num px-1.5 py-0.5 font-semibold">{fmt(kpi.soh_nominal_pct, 2)}%</td>
              <td className="px-1.5 py-0.5 text-ink-mute">Derived</td>
            </tr>
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Peak Cell Temperature</td>
              <td className="num px-1.5 py-0.5">{fmt(dm.max_cycle_temp_degC, 2)} &deg;C</td>
              <td className="px-1.5 py-0.5 text-ink-mute">Recorded</td>
              <td className="px-1.5 py-0.5 font-medium">Average Power &amp; Total Energy</td>
              <td className="num px-1.5 py-0.5">{fmt(kpi.mean_cycle_power_W, 2)} W &middot; {fmt(kpi.total_discharge_energy_Wh, 3)} Wh</td>
              <td className="px-1.5 py-0.5 text-ink-mute">Derived</td>
            </tr>
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Internal Resistance (Re / Rct)</td>
              <td className="num px-1.5 py-0.5">{fmt(dm.re_mOhm, 2)} / {fmt(dm.rct_mOhm, 2)} m&Omega;</td>
              <td className="px-1.5 py-0.5 text-ink-mute">Recorded</td>
              <td className="px-1.5 py-0.5 font-medium">Charge / Energy Efficiency</td>
              <td className="num px-1.5 py-0.5">
                {kpi.coulombic_efficiency_pct !== null ? `${fmt(kpi.coulombic_efficiency_pct, 2)}%` : "\u2014"} /{" "}
                {kpi.energy_efficiency_pct !== null ? `${fmt(kpi.energy_efficiency_pct, 2)}%` : "\u2014"}
              </td>
              <td className="px-1.5 py-0.5 text-ink-mute">Derived</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="print-section mt-2">
        <h2 className="border-b border-line pb-0.5 text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          3. Predictive Forecasts (90% Expected Ranges) &amp; Primary Drivers
        </h2>
        <table className="mt-1 w-full border-collapse text-[9px]">
          <thead>
            <tr className="border-b border-line bg-canvas text-left text-[8.5px] uppercase text-ink-mute">
              <th className="px-1.5 py-0.5">Forecast Target</th>
              <th className="px-1.5 py-0.5">Horizon</th>
              <th className="px-1.5 py-0.5">Forecast</th>
              <th className="px-1.5 py-0.5">90% Expected Range</th>
              <th className="px-1.5 py-0.5">Key Contributing Measurements</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Future Battery Health</td>
              <td className="num px-1.5 py-0.5">+{pred.soh_forecast.horizon_cycles ?? "\u2014"} cyc</td>
              <td className="num px-1.5 py-0.5 font-semibold">
                {pred.soh_forecast.available ? `${fmt(pred.soh_forecast.predicted_soh_pct, 2)}%` : "Withheld"}
              </td>
              <td className="num px-1.5 py-0.5">
                {pred.soh_forecast.available
                  ? `${fmt(clippedSohLower, 2)} \u2013 ${fmt(clippedSohUpper, 2)}%`
                  : pred.soh_forecast.reason}
              </td>
              <td className="px-1.5 py-0.5 text-[8.5px] text-ink-mute">
                {pred.soh_forecast.shap_explanation?.top_factors
                  ?.slice(0, 2)
                  .map((f) => `${humanizeFeature(f.feature)} (${f.shap_contribution >= 0 ? "+" : ""}${fmt(f.shap_contribution, 2)})`)
                  .join(", ") || "\u2014"}
              </td>
            </tr>
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Future Usable Capacity</td>
              <td className="num px-1.5 py-0.5">+{pred.capacity_forecast.horizon_cycles ?? "\u2014"} cyc</td>
              <td className="num px-1.5 py-0.5 font-semibold">
                {pred.capacity_forecast.available ? `${fmt(pred.capacity_forecast.predicted_capacity_Ah, 3)} Ah` : "Withheld"}
              </td>
              <td className="num px-1.5 py-0.5">
                {pred.capacity_forecast.available
                  ? `${fmt(pred.capacity_forecast.lower_bound, 3)} \u2013 ${fmt(pred.capacity_forecast.upper_bound, 3)} Ah`
                  : pred.capacity_forecast.reason}
              </td>
              <td className="px-1.5 py-0.5 text-[8.5px] text-ink-mute">
                {pred.capacity_forecast.shap_explanation?.top_factors
                  ?.slice(0, 2)
                  .map((f) => `${humanizeFeature(f.feature)} (${f.shap_contribution >= 0 ? "+" : ""}${fmt(f.shap_contribution, 3)})`)
                  .join(", ") || "\u2014"}
              </td>
            </tr>
            <tr>
              <td className="px-1.5 py-0.5 font-medium">Remaining Useful Life</td>
              <td className="px-1.5 py-0.5">80% EoL</td>
              <td className="num px-1.5 py-0.5 font-semibold">
                {pred.rul_forecast.available ? `${fmt(pred.rul_forecast.predicted_rul_cycles, 1)} cyc` : "Unavailable"}
              </td>
              <td className="num px-1.5 py-0.5">
                {pred.rul_forecast.available
                  ? `${fmt(pred.rul_forecast.lower_bound, 1)} \u2013 ${fmt(pred.rul_forecast.upper_bound, 1)} cyc`
                  : pred.rul_forecast.reason}
              </td>
              <td className="px-1.5 py-0.5 text-[8.5px] text-ink-mute">
                {pred.rul_forecast.shap_explanation?.top_factors
                  ?.slice(0, 2)
                  .map((f) => `${humanizeFeature(f.feature)} (${f.shap_contribution >= 0 ? "+" : ""}${fmt(f.shap_contribution, 1)})`)
                  .join(", ") || pred.rul_forecast.reason || "\u2014"}
              </td>
            </tr>
            {op.available ? (
              <>
                <tr>
                  <td className="px-1.5 py-0.5 font-medium">Terminal Voltage</td>
                  <td className="num px-1.5 py-0.5">+{fmt(op.horizon_seconds, 0)} s</td>
                  <td className="num px-1.5 py-0.5 font-semibold">{fmt(op.voltage?.predicted_V, 3)} V</td>
                  <td className="num px-1.5 py-0.5">{fmt(op.voltage?.lower_bound, 3)} &ndash; {fmt(op.voltage?.upper_bound, 3)} V</td>
                  <td className="px-1.5 py-0.5 text-[8.5px] text-ink-mute">Current reading: {fmt(op.voltage?.actual_now_V, 3)} V</td>
                </tr>
                <tr>
                  <td className="px-1.5 py-0.5 font-medium">Discharge Power</td>
                  <td className="num px-1.5 py-0.5">+{fmt(op.horizon_seconds, 0)} s</td>
                  <td className="num px-1.5 py-0.5 font-semibold">{fmt(op.power?.predicted_W, 2)} W</td>
                  <td className="num px-1.5 py-0.5">{fmt(op.power?.lower_bound, 2)} &ndash; {fmt(op.power?.upper_bound, 2)} W</td>
                  <td className="px-1.5 py-0.5 text-[8.5px] text-ink-mute">
                    Current: {fmt(op.power?.actual_now_W, 2)} W &middot; {fmt(op.current?.predicted_A, 2)} A forecast
                  </td>
                </tr>
                <tr>
                  <td className="px-1.5 py-0.5 font-medium">Remaining Energy &amp; Temp</td>
                  <td className="num px-1.5 py-0.5">+{fmt(op.horizon_seconds, 0)} s</td>
                  <td className="num px-1.5 py-0.5 font-semibold">
                    {fmt(op.energy?.predicted_remaining_Wh, 2)} Wh &middot; {fmt(op.temperature?.predicted_degC, 2)} &deg;C
                  </td>
                  <td className="num px-1.5 py-0.5">{fmt(op.energy?.lower_bound, 2)}&ndash;{fmt(op.energy?.upper_bound, 2)} Wh</td>
                  <td className="px-1.5 py-0.5 text-[8.5px] text-ink-mute">
                    Temp range: {fmt(op.temperature?.lower_bound, 2)}&ndash;{fmt(op.temperature?.upper_bound, 2)} &deg;C
                  </td>
                </tr>
              </>
            ) : null}
          </tbody>
        </table>
      </section>

      <section className="print-section mt-2 grid grid-cols-2 gap-2.5">
        <div className="rounded border border-line p-2">
          <h2 className="text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
            4. Anomaly &amp; Fault Diagnostics ({anom.overall_category})
          </h2>
          <p className="mt-1 text-[9px] text-ink-mute">
            Statistical Pattern Deviation Index: <b className="num text-ink">{fmt(anom.statistical_anomaly_score, 4)}</b>
          </p>
          {anom.findings.length === 0 ? (
            <p className="mt-1 text-[9px]">No unusual operating patterns, sensor faults, or degradation risks detected.</p>
          ) : (
            <ul className="mt-1 list-disc space-y-0.5 pl-3.5 text-[8.5px]">
              {anom.findings.slice(0, 4).map((f, idx) => (
                <li key={`${f.code}-${idx}`}>
                  <b>[{humanizeDiagnosticCode(f.code)}]</b> {f.detail}
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded border border-line p-2">
          <h2 className="text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
            5. Maintenance &amp; Mission / Load Eligibility
          </h2>
          <p className="mt-1 text-[9px]">
            <b>{m.status}:</b> {m.detected_issue}
          </p>
          <p className="mt-0.5 text-[8.5px] text-ink-2">{m.action}</p>
          <div className="mt-1.5 grid grid-cols-3 gap-1 text-[8px]">
            {profileEvals.map(({ profile: p, eval: ev }) => (
              <div key={p.id} className="rounded border border-line bg-canvas/60 px-1.5 py-1">
                <div className="font-semibold text-ink">{p.label.split(" ")[0]} ({p.avgW}W)</div>
                <div className="font-bold">{ev.verdict}</div>
                <div className="num text-ink-mute">{ev.marginPct}% &middot; {ev.estMinutes}m</div>
              </div>
            ))}
          </div>
          {stdEligibility ? (
            <p className="mt-1 text-[8.5px] text-ink-mute">
              <b>Standard 2 A Note:</b> {stdEligibility.limitingFactor}
            </p>
          ) : null}
        </div>
      </section>

      <section className="print-section mt-2 rounded border border-line p-2">
        <h2 className="text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          6. Executive Plain-English Assessment (Numeric-Grounded Brief)
        </h2>
        <p className="mt-1 text-[9px] leading-snug text-ink-2">{pred.intelligence_brief.summary}</p>
        <p className="mt-1.5 border-t border-line/70 pt-1 text-[8px] text-ink-mute">
          Engineering Verification Note: Model forecasts, conformal intervals, and load eligibility scores are calibrated on NASA Ames PCoE 18650 bench cycles for inspection planning and do not replace hardware BMS protection limits or flight-worthiness certification.
        </p>
      </section>

      {perf ? (
        <section className="print-section mt-2">
          <h2 className="border-b border-line pb-0.5 text-[9px] font-bold uppercase tracking-[0.08em] text-ink-mute">
            7. Verified Model Evaluation Metrics &amp; Global SHAP Drivers (Held-Out NASA Test Cells)
          </h2>
          <table className="mt-1 w-full border-collapse text-[8.5px]">
            <thead>
              <tr className="border-b border-line bg-canvas text-left text-[8px] uppercase text-ink-mute">
                <th className="px-1.5 py-0.5">Model Task</th>
                <th className="px-1.5 py-0.5">Architecture</th>
                <th className="px-1.5 py-0.5">Test MAE</th>
                <th className="px-1.5 py-0.5">Test RMSE</th>
                <th className="px-1.5 py-0.5">Test R&sup2;</th>
                <th className="px-1.5 py-0.5">90% Conformal Coverage</th>
                <th className="px-1.5 py-0.5">Top Global SHAP Drivers</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {Object.entries(perf.models).map(([key, m]) => {
                if (!m?.available) return null;
                const isAnom = key === "anomaly";
                const topShap = (m.global_shap_importance ?? [])
                  .slice(0, 3)
                  .map((s) => `${humanizeFeature(s.feature)} (${fmt(s.mean_abs_shap, 3)})`)
                  .join(", ");
                return (
                  <tr key={key}>
                    <td className="px-1.5 py-0.5 font-medium">{m.task_name ?? key}</td>
                    <td className="px-1.5 py-0.5 text-ink-mute">{m.model_name ?? "\u2014"}</td>
                    <td className="num px-1.5 py-0.5">{isAnom ? "\u2014" : fmt(m.metrics?.test_mae, 4)}</td>
                    <td className="num px-1.5 py-0.5">{isAnom ? "\u2014" : fmt(m.metrics?.test_rmse, 4)}</td>
                    <td className="num px-1.5 py-0.5">{isAnom ? "\u2014" : fmt(m.metrics?.test_r2, 4)}</td>
                    <td className="num px-1.5 py-0.5">
                      {isAnom
                        ? `Outlier rate ${fmt((m.metrics?.test_statistical_anomaly_rate ?? 0) * 100, 2)}%`
                        : m.metrics?.conformal_coverage !== undefined
                          ? `${fmt(m.metrics.conformal_coverage * 100, 1)}%`
                          : "\u2014"}
                    </td>
                    <td className="px-1.5 py-0.5 text-ink-mute">{topShap || (isAnom ? "Local KernelExplainer on decision_function" : "\u2014")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      ) : null}
    </div>
  );
}