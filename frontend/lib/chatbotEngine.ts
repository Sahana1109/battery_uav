import { humanizeDiagnosticCode } from "./labels";
import { buildDynamicShapExplanation } from "./shapExplain";
import type {
  BatteryListItem,
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  DaqStatusResponse,
  ModelPerformanceResponse,
  PackEvaluateResponse,
  PredictionResponse,
} from "./types";
import { fmt, resolveEffectiveSoh } from "./ui";

export interface ChatbotContext {
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
  physics: BatteryPhysicsResponse | null;
  pack: PackEvaluateResponse | null;
  batteries: BatteryListItem[];
  perf: ModelPerformanceResponse | null;
  daq: DaqStatusResponse | null;
  faultLogCount: number;
}

function simpleTier(b: BatteryListItem): "Safe" | "Needs Attention" | "Critical" {
  if (b.is_crashed_cohort) return "Critical";
  const { value: soh } = resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct);
  if (soh === null) return "Needs Attention";
  if (soh >= 85) return "Safe";
  if (soh >= 75) return "Needs Attention";
  return "Critical";
}

export function describeSimpleCondition(
  overview: BatteryOverviewResponse,
  pred: PredictionResponse,
  effSoh: number | null,
): string {
  if (overview.quality_and_censoring.is_crashed_cohort) {
    return "testbed software crashed during testing, so the stored measurements cannot be trusted";
  }
  const codes = pred.anomaly.findings.map((f) => f.code);
  if (codes.includes("ENG_OVER_TEMPERATURE")) return "the battery overheated above safe temperature limits";
  if (codes.includes("MON_ELEVATED_TEMPERATURE")) return "the battery is running warmer than normal";
  if (codes.includes("ENG_RE_RESISTANCE_SURGE")) return "internal resistance spiked sharply, reducing power delivery";
  if (codes.includes("ENG_SUDDEN_CAPACITY_DROP")) return "usable charge capacity dropped suddenly";
  if (codes.includes("MON_RE_RESISTANCE_GROWTH")) return "internal wear is steadily increasing electrical resistance";
  if (pred.rul_forecast.already_at_eol || (effSoh !== null && effSoh < 75)) {
    return "battery strength has worn down past its healthy flying limit";
  }
  if (effSoh !== null && effSoh < 85) {
    return "battery strength is showing moderate aging wear";
  }
  if (pred.anomaly.is_anomalous) {
    return "operating readings differ slightly from a normal healthy battery";
  }
  return "no faults detected — voltage, temperature, strength, and resistance all look healthy";
}

function simpleFlightVerdict(overview: BatteryOverviewResponse, pred: PredictionResponse, effSoh: number | null): {
  status: string;
  light: string;
  normal: string;
  heavy: string;
} {
  if (
    overview.quality_and_censoring.is_crashed_cohort ||
    pred.anomaly.findings.some((f) => f.severity === "critical") ||
    (effSoh !== null && effSoh < 75) ||
    pred.rul_forecast.already_at_eol
  ) {
    return {
      status: "Do not fly",
      light: "Do not fly",
      normal: "Do not fly",
      heavy: "Do not fly",
    };
  }
  if (pred.anomaly.is_anomalous || (effSoh !== null && effSoh < 85)) {
    return {
      status: "Caution — light or short flights only",
      light: "Caution — short flight only",
      normal: "Caution — avoid heavy load",
      heavy: "Do not fly in heavy wind or heavy payload",
    };
  }
  return {
    status: "Safe to fly",
    light: "Safe to fly",
    normal: "Safe to fly",
    heavy: "Safe to fly (monitor temperature on long climbs)",
  };
}

function formatSpecificBatterySummary(b: BatteryListItem): string {
  const tier = simpleTier(b);
  const { value: soh } = resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct);
  const crashedNote = b.is_crashed_cohort ? " (testbed logging crashed — quarantined)" : "";
  return `${b.battery_id}: Status is ${tier}${crashedNote} · Health ${soh !== null ? `${fmt(soh, 1)}%` : "Unavailable"} · Tested at ${b.ambient_temperature}°C across ${b.valid_cycles} cycles.`;
}

export function answerBatteryQuestion(query: string, ctx: ChatbotContext): string {
  const raw = query.trim();
  const q = raw.toLowerCase();
  const { overview, pred, physics, pack, batteries, perf, daq, faultLogCount } = ctx;

  if (!raw) return "Please type a question about any battery, cell status, forecast, or flight safety.";

  if (/^(hi|hello|hey|help|what can you (do|answer))\b/.test(q)) {
    return (
      "Ask me anything about the UAV batteries on this dashboard — in simple words, using only real monitored data:\n" +
      "• Cell status & sensors: \"What is the temperature, voltage, or resistance?\"\n" +
      "• Fleet checks: \"Which batteries are critical?\" or \"How is B0006?\"\n" +
      "• Forecasts & reasons: \"How many flights left?\" or \"Why is the health low?\"\n" +
      "• Pack & safety: \"Is it safe to fly?\", \"Check C1 in the 4-cell pack\", or \"How accurate is the AI?\""
    );
  }

  // Detect specific battery ID mentions (e.g., B0006, B0099)
  const mentionedBids = Array.from(new Set((q.match(/\bb\d{3,4}\b/g) ?? []).map((id) => id.toUpperCase())));
  const unknownBids = mentionedBids.filter((id) => !batteries.some((b) => b.battery_id === id));
  if (unknownBids.length > 0 && batteries.length > 0) {
    return `${unknownBids.join(", ")} is not in the monitored fleet on this dashboard. Available cells are ${batteries[0].battery_id} through ${batteries[batteries.length - 1].battery_id} (${batteries.length} total).`;
  }

  // Detect specific pack cell mentions (C1..C4)
  const mentionedPackCells = Array.from(new Set((q.match(/\bc[1-4]\b/g) ?? []).map((c) => c.toUpperCase())));

  // Strict domain check — reject unrelated non-battery/non-dashboard questions without hallucinating
  const inDomain =
    mentionedBids.length > 0 ||
    mentionedPackCells.length > 0 ||
    /batter|cell|uav|drone|summar|health|soh|rul|life|useful|forecast|predict|shap|driver|factor|why|wrong|anomal|fault|alert|maint|action|fix|replace|do|done|ready|readiness|mission|duty|safe|fly|flight|pack|temp|hot|heat|cool|thermal|resist|dcir|ohm|impedance|charge|soc|volt|curr|amp|power|watt|energy|endurance|time|minute|effic|cycle|age|day|fleet|red|amber|green|worst|weakest|best|healthy|clean|crashed|balanc|daq|live|replay|stale|accura|mae|rmse|model|error|log|csv|json/.test(
      q,
    );

  if (!inDomain) {
    return `I only answer questions about the UAV battery dashboard and its actual monitored data (currently inspecting ${overview?.battery_id ?? "battery fleet"}). Ask me about cell health, voltage, temperature, resistance, faults, remaining flights, pack cells, model accuracy, or flight safety.`;
  }

  if (!overview || !pred) {
    if (mentionedBids.length > 0 && batteries.length > 0) {
      return mentionedBids
        .map((id) => formatSpecificBatterySummary(batteries.find((b) => b.battery_id === id)!))
        .join("\n");
    }
    return "Battery measurements are still loading from the backend. Please wait a moment and try again.";
  }

  const bid = overview.battery_id;
  const { value: effSoh } = resolveEffectiveSoh(
    overview.calculated_kpis.soh_initial_pct,
    overview.calculated_kpis.soh_nominal_pct,
  );
  const m = overview.direct_measurements;
  const k = overview.calculated_kpis;

  // If the user explicitly asked about DIFFERENT NASA cell(s) from the active one
  const otherBids = mentionedBids.filter((id) => id !== bid);
  if (otherBids.length > 0) {
    const lines = mentionedBids
      .map((id) => {
        const item = batteries.find((b) => b.battery_id === id);
        return item ? formatSpecificBatterySummary(item) : `${id}: unavailable`;
      });
    lines.push("Click any cell tile in the Cell Matrix to load its full charts and diagnostics.");
    return lines.join("\n");
  }

  const answers: string[] = [];

  // 1. Fleet / Matrix overview questions
  if (/\b(fleet|all cells|how many)\b|\bwhich\b.*\b(red|amber|green|bad|critical|warn|warning|safe|healthy)\b|\b(worst|healthiest|best cell)\b/.test(q) && batteries.length > 0) {
    const safeList = batteries.filter((b) => simpleTier(b) === "Safe");
    const warnList = batteries.filter((b) => simpleTier(b) === "Needs Attention");
    const critList = batteries.filter((b) => simpleTier(b) === "Critical");
    const operating = batteries
      .filter((b) => !b.is_crashed_cohort)
      .map((b) => ({
        id: b.battery_id,
        soh: resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct).value ?? 0,
      }))
      .sort((a, b) => a.soh - b.soh);
    const critIds = critList.slice(0, 6).map((b) => b.battery_id).join(", ");
    answers.push(
      `Fleet Status (${batteries.length} monitored cells): ${safeList.length} Healthy (Green), ${warnList.length} Need Attention (Amber), and ${critList.length} Critical (Red${critIds ? `: ${critIds}${critList.length > 6 ? "…" : ""}` : ""}). ` +
        `Healthiest cell: ${operating[operating.length - 1]?.id ?? "—"} (${fmt(operating[operating.length - 1]?.soh, 1)}%); lowest-health operating cell: ${operating[0]?.id ?? "—"} (${fmt(operating[0]?.soh, 1)}%).`,
    );
  }

  // 2. Live / Replay DAQ & Fault Log queries
  if (/\b(daq|live|replay|stream|stale|fault log)\b/.test(q)) {
    const modeTxt = daq
      ? daq.source_mode === "live_hardware"
        ? `connected to live hardware (${daq.transport})`
        : daq.source_mode === "replay_demo"
          ? `running replay stream (${daq.replay_speed}× speed)`
          : "using stored NASA bench records (no live hardware connected)"
      : "using stored NASA bench records";
    const staleTxt = daq?.stale ? ` Warning: data is stale (${fmt(daq.stale_age_s, 1)} s old).` : "";
    answers.push(`Data Source: Currently ${modeTxt}.${staleTxt} Fault Log currently holds ${faultLogCount} recorded event${faultLogCount === 1 ? "" : "s"}.`);
  }

  // 3. Specific 4-cell Pack / C1..C4 / Balancing questions
  if (/\b(pack|c[1-4]|balanc\w*|bleed\w*|imbalanc\w*)\b/.test(q)) {
    const liveCells = daq?.health_state && daq.source_mode !== "disconnected" ? daq.health_state.cells : null;
    const frames = pack?.pack_telemetry_frames ?? [];
    const latestFrame = frames.length ? frames[frames.length - 1] : null;
    if (mentionedPackCells.length > 0) {
      for (const cid of mentionedPackCells) {
        const lc = liveCells?.find((c) => c.cell_id === cid);
        const fc = latestFrame?.cells.find((c) => c.cell_id === cid);
        const mapped = pack?.pack_cell_mapping?.[cid];
        if (lc) {
          answers.push(
            `Pack Cell ${cid}: Status ${lc.status.toUpperCase()}, voltage ${fmt(lc.voltage_v, 3)} V, temperature ${fmt(lc.temp_c, 1)} °C, charge ${fmt(lc.soc_ekf_pct, 1)}%, balancing ${lc.balancing ? "ON" : "IDLE"}.`,
          );
        } else if (fc) {
          answers.push(
            `Pack Cell ${cid}${mapped ? ` (${mapped})` : ""}: Status ${fc.status.toUpperCase()}, voltage ${fmt(fc.voltage_v, 3)} V, temperature ${fmt(fc.temp_c, 1)} °C, charge ${fmt(fc.soc_ekf_pct, 1)}%, balancing ${fc.balancing ? "ON" : "IDLE"}.`,
          );
        } else {
          answers.push(`Pack Cell ${cid} details are not available yet — inspect the 4-cell simulation view below.`);
        }
      }
    } else if (pack) {
      const alertSummary = pack.pack_alerts.length
        ? pack.pack_alerts.map((a) => humanizeDiagnosticCode(a.code)).join(", ")
        : "no active pack faults";
      answers.push(
        `4-Cell Pack Summary: Weakest cell is ${pack.weakest_rul_cell}, voltage spread is ${fmt(pack.pack_voltage_imbalance_mv, 1)} mV, temperature spread is ${fmt(pack.pack_thermal_gradient_c, 1)} °C, and status shows ${alertSummary}.`,
      );
    } else {
      answers.push("Pack telemetry has not loaded yet.");
    }
  }

  // 4. Individual Sensor & Metric Queries
  if (/\b(volt|voltage|volts|mv)\b/.test(q) && !/\bimbalanc\w*\b/.test(q)) {
    const vPred =
      pred.operational_forecast.available && pred.operational_forecast.voltage
        ? ` (short-horizon +10s forecast: ${fmt(pred.operational_forecast.voltage.predicted_V, 3)} V)`
        : "";
    answers.push(
      m.voltage_V !== null && m.voltage_V !== undefined
        ? `${bid} Voltage: Currently ${fmt(m.voltage_V, 3)} V at cycle #${overview.selected_cycle_idx}${vPred}.`
        : `${bid} Voltage reading is unavailable for this cycle.`,
    );
  }
  if (/\b(current|amps?|amperage)\b/.test(q)) {
    answers.push(
      m.current_A !== null && m.current_A !== undefined
        ? `${bid} Current: ${fmt(m.current_A, 3)} A.`
        : `${bid} Current reading is unavailable for this cycle.`,
    );
  }
  if (/\b(temp|temperature|hot|hotter|heat|heating|overheat|overheating|thermal)\b/.test(q) && !/\bpack\b/.test(q)) {
    answers.push(
      m.temperature_degC !== null && m.temperature_degC !== undefined
        ? `${bid} Temperature: Currently ${fmt(m.temperature_degC, 1)} °C (peaked at ${fmt(m.max_cycle_temp_degC, 1)} °C during discharge in a ${fmt(m.ambient_temperature_degC, 0)} °C test chamber).`
        : `${bid} Temperature reading is unavailable for this cycle.`,
    );
  }
  if (/\b(resist|resistance|dcir|ohms?|mohm|impedance|re|rct)\b/.test(q)) {
    answers.push(
      m.re_mOhm !== null && m.re_mOhm !== undefined
        ? `${bid} Internal Resistance: Electrolyte resistance is ${fmt(m.re_mOhm, 1)} mΩ and charge-transfer resistance is ${fmt(m.rct_mOhm, 1)} mΩ${k.re_growth_pct !== null ? ` (grew ${fmt(k.re_growth_pct, 1)}% from baseline)` : ""}.`
        : `${bid} Internal resistance measurements are unavailable on this cycle (missing clean impedance sweep).`,
    );
  }
  if (/\b(charge|soc)\b/.test(q)) {
    const soc = physics?.available && physics.ecm_ekf ? physics.ecm_ekf.soc_ekf_mid_pct : k.soc_cycle_pct;
    answers.push(
      soc !== null && soc !== undefined
        ? `${bid} Remaining Charge: ${fmt(soc, 1)}%.`
        : `${bid} Remaining charge is unavailable for this cycle.`,
    );
  }
  if (/\b(power|watts?|kw|energy|wh|endurance|how long|minutes?)\b/.test(q) && !/\b(readiness|mission|safe|safety|fly|flying|flight)\b/.test(q)) {
    const sopKw = pack ? pack.pack_sop_discharge_kw : physics?.available && physics.ecm_ekf ? physics.ecm_ekf.sop_discharge_mid_w / 1000 : null;
    const endMin = pack?.pack_telemetry_frames?.length
      ? pack.pack_telemetry_frames[pack.pack_telemetry_frames.length - 1].estimated_endurance_min
      : null;
    const pieces: string[] = [];
    if (k.actual_power_W !== null && k.actual_power_W !== undefined) pieces.push(`measured discharge power is ${fmt(k.actual_power_W, 2)} W`);
    if (k.total_discharge_energy_Wh !== null && k.total_discharge_energy_Wh !== undefined) pieces.push(`delivered ${fmt(k.total_discharge_energy_Wh, 2)} Wh`);
    if (sopKw !== null) pieces.push(`available power limit is ${fmt(sopKw, 3)} kW`);
    if (endMin !== null) pieces.push(`estimated remaining runtime is ${fmt(endMin, 1)} min`);
    answers.push(pieces.length ? `${bid} Power & Energy: ${pieces.join(", ")}.` : `${bid} Power & energy data is unavailable on this cycle.`);
  }
  if (/\b(cap|capacity|fade|ah)\b/.test(q) && !/\b(why|driver|drivers|shap)\b/.test(q)) {
    const curCap = m.capacity_Ah !== null && m.capacity_Ah !== undefined ? `${fmt(m.capacity_Ah, 3)} Ah` : "unavailable";
    const futCap = pred.capacity_forecast.available
      ? `expected to be ${fmt(pred.capacity_forecast.predicted_capacity_Ah, 3)} Ah after ${pred.capacity_forecast.horizon_cycles} more cycles`
      : pred.capacity_forecast.reason ?? "future forecast unavailable";
    answers.push(`${bid} Capacity: Holds ${curCap} right now, and ${futCap}.`);
  }
  if (/\beffic\w*\b/.test(q)) {
    answers.push(
      k.coulombic_efficiency_pct !== null || k.energy_efficiency_pct !== null
        ? `${bid} Efficiency: Charge efficiency is ${fmt(k.coulombic_efficiency_pct, 1)}% and energy efficiency is ${fmt(k.energy_efficiency_pct, 1)}%.`
        : `${bid} Efficiency cannot be calculated here because no valid charge-discharge pair precedes this cycle.`,
    );
  }
  if (/\b(cycle|cycles|age|aged|days?)\b/.test(q) && !/\b(rul|life|left|remain\w*|useful|health)\b/.test(q)) {
    answers.push(
      `${bid} Age: Viewing Cycle #${overview.selected_cycle_idx} of ${overview.direct_measurements.total_valid_cycles} valid recorded cycles${m.elapsed_days !== null ? ` (${fmt(m.elapsed_days, 1)} days elapsed)` : ""}.`,
    );
  }

  // 5. Model Accuracy & Validation
  if (/\b(accura\w*|mae|rmse|r2|r²|models?|how good|trust\w*)\b/.test(q)) {
    if (!perf || !perf.comparison_table?.length) {
      answers.push("Model accuracy metrics are not loaded yet from the backend.");
    } else {
      const selectedModels = perf.comparison_table.filter((r) => r.selected);
      const lines = selectedModels.slice(0, 4).map(
        (r) => `• ${r.task} (${r.model_name}): test MAE ${fmt(r.test_mae, 3)}, RMSE ${fmt(r.test_rmse, 3)}, R² ${fmt(r.test_r2, 3)}`,
      );
      answers.push(`Verified Test-Set Accuracy (on unseen NASA test cells):\n${lines.join("\n")}`);
    }
  }

  // 6. Safety / Flight Readiness
  if (/\b(readiness|mission|duty|safe|safety|fly|flying|flight|flights)\b/.test(q)) {
    const v = simpleFlightVerdict(overview, pred, effSoh);
    answers.push(
      `Flight Safety for ${bid}:\n` +
        `• Light hovering: ${v.light}\n` +
        `• Normal flight: ${v.normal}\n` +
        `• Heavy wind / heavy load: ${v.heavy}\n` +
        `Reason: ${describeSimpleCondition(overview, pred, effSoh)}.`,
    );
  }

  // 7. Recommended Maintenance / Actions
  const askedWhy = /\b(shap|driver|drivers|factor|factors|why|reason|reasons|wrong|cause|causes|anomal\w*|fault|faults|alert|alerts)\b/.test(q);
  const askedAction = /\b(action|actions|done|maint\w*|what should|what can|fix|replace\w*|care)\b/.test(q);

  if (askedWhy) {
    const issueTxt = describeSimpleCondition(overview, pred, effSoh);
    let targetLabel = "Future Battery Health";
    let shapExp = pred.soh_forecast.shap_explanation;
    if (/\b(rul|life|flight|flights)\b/.test(q)) {
      targetLabel = "Remaining Useful Life";
      shapExp = pred.rul_forecast.shap_explanation;
    } else if (/\b(cap|capacity)\b/.test(q)) {
      targetLabel = "Future Capacity";
      shapExp = pred.capacity_forecast.shap_explanation;
    } else if (/\bpower\b/.test(q)) {
      targetLabel = "Power Output";
      shapExp = pred.operational_forecast.power?.shap;
    } else if (/\b(temp|temperature)\b/.test(q)) {
      targetLabel = "Temperature";
      shapExp = pred.operational_forecast.temperature?.shap;
    } else if (/\b(volt|voltage)\b/.test(q)) {
      targetLabel = "Voltage";
      shapExp = pred.operational_forecast.voltage?.shap;
    } else if (/\b(anomal\w*|fault|faults)\b/.test(q)) {
      targetLabel = "Anomaly Score";
      shapExp = pred.anomaly.shap_explanation;
    }
    const driverSentence = buildDynamicShapExplanation(targetLabel, shapExp, undefined, bid);
    answers.push(`Why ${bid} looks this way: ${issueTxt}.\n${driverSentence}`);
  }

  if (askedAction) {
    const issueTxt = describeSimpleCondition(overview, pred, effSoh);
    let advice = "Keep using this battery normally with routine charging checks.";
    if (overview.quality_and_censoring.is_crashed_cohort) {
      advice = "Do not fly with this battery. Replace it or test it manually on a bench first.";
    } else if (pred.anomaly.findings.some((f) => f.code === "ENG_OVER_TEMPERATURE")) {
      advice = "Let the battery cool down completely, check airflow/cooling vents, and inspect before flying again.";
    } else if (pred.rul_forecast.already_at_eol || (effSoh !== null && effSoh < 75)) {
      advice = "Retire this cell from drone flights and swap in a healthy replacement.";
    } else if (pred.anomaly.is_anomalous || (effSoh !== null && effSoh < 85)) {
      advice = "Use only for light, short flights and watch temperature and voltage closely before takeoff.";
    }
    answers.push(askedWhy ? `Recommended next step: ${advice}` : `What is happening with ${bid}: ${issueTxt}.\nRecommended next step: ${advice}`);
  }

  // 9. Health & Useful Life / RUL
  if (/\b(health|healthy|soh|rul|useful|life|left|remain\w*|future|forecast\w*|predict\w*)\b/.test(q) && !askedWhy) {
    const cur = effSoh !== null ? `about ${fmt(effSoh, 1)}% of its original strength` : "unavailable";
    const fut = pred.soh_forecast.available
      ? `expected around ${fmt(pred.soh_forecast.predicted_soh_pct, 1)}% in +${pred.soh_forecast.horizon_cycles} cycles`
      : pred.soh_forecast.reason ?? "future forecast unavailable";
    const life = pred.rul_forecast.available
      ? pred.rul_forecast.already_at_eol
        ? "It has already passed its safe service limit and should be retired/replaced."
        : `About ${fmt(pred.rul_forecast.predicted_rul_cycles, 0)} healthy flights remaining.`
      : pred.rul_forecast.reason ?? "Remaining flights unavailable.";
    answers.push(`${bid} Health & Useful Life:\n• Current strength: ${cur}.\n• Near-term outlook: ${fut}.\n• Remaining life: ${life}`);
  }

  // 10. Overall Summary fallback (only if explicit summary requested or no narrower intent matched)
  if (answers.length === 0 || /\b(summar\w*|overview|status|tell me about)\b/.test(q)) {
    const issueTxt = describeSimpleCondition(overview, pred, effSoh);
    const v = simpleFlightVerdict(overview, pred, effSoh);
    const lifeTxt = pred.rul_forecast.available
      ? pred.rul_forecast.already_at_eol
        ? "Past its healthy service life — replace before flying."
        : `About ${fmt(pred.rul_forecast.predicted_rul_cycles, 0)} healthy flights left.`
      : "Remaining flight estimate unavailable.";
    const summaryText =
      `Simple Summary for ${bid}:\n` +
      `• Condition: ${issueTxt}.\n` +
      `• Health: ${effSoh !== null ? `${fmt(effSoh, 1)}%` : "Unavailable"} · Flight check: ${v.status}.\n` +
      `• Useful life: ${lifeTxt}`;
    if (answers.length === 0) return summaryText;
    // Prepend summary only if explicitly asked for summary alongside another question
    if (/summar|overview/.test(q)) answers.unshift(summaryText);
  }

  return answers.join("\n\n");
}
