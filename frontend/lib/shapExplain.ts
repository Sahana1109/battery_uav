import { humanizeFeature } from "./labels";
import type { ShapExplanation } from "./types";

function cleanFeatureNoun(feature: string): string {
  return humanizeFeature(feature)
    .replace(/\s*\([^)]*\)/g, "")
    .replace(/\s*vs\.\s*2\.0 Ah Rated Spec/gi, " compared to rated spec")
    .trim()
    .toLowerCase();
}

function describeFactorDirection(feature: string, shapVal: number): string {
  const positive = shapVal >= 0;
  switch (feature) {
    case "soh_initial_pct":
    case "soh_nominal_pct":
    case "prev_soh_initial_pct":
    case "cycle_soh_initial_pct":
    case "cycle_soh_nominal_pct":
      return positive ? "strong current battery health" : "already-weakened battery health";
    case "capacity_Ah":
    case "initial_cap_Ah":
      return positive ? "healthy charge-holding capacity" : "reduced usable charge capacity";
    case "capacity_fade_initial_Ah":
    case "capacity_fade_nominal_Ah":
      return positive ? "very little capacity lost so far" : "large cumulative capacity loss from aging";
    case "rolling3_soh_mean":
    case "rolling3_soh_std":
    case "delta_soh_1cyc":
    case "capacity_fade_rate_per_cycle":
      return positive ? "a steady recent health trend" : "a declining recent health trend";
    case "last_Re_mOhm":
    case "last_Rct_mOhm":
    case "re_growth_pct":
    case "rct_growth_pct":
    case "delta_re_1cyc_mOhm":
    case "delta_rct_1cyc_mOhm":
      return positive
        ? "low internal resistance allowing smooth energy flow"
        : "higher internal resistance restricting smooth charge and power flow";
    case "mean_temp_degC":
    case "max_temp_degC":
    case "temp_rise_degC":
    case "Temperature_measured":
    case "temp_degC":
    case "temp_lag1_degC":
    case "temp_roll5_mean_degC":
    case "ambient_temperature":
    case "imp_ambient_temp_c":
    case "temp_above_ambient_degC":
    case "dT_dt_degC_per_s":
      return positive
        ? "favorable operating temperatures"
        : "elevated thermal stress during operation";
    case "max_power_W":
    case "mean_power_W":
    case "power_discharge_W":
    case "power_lag1_W":
    case "power_lag2_W":
    case "power_lag5_W":
    case "power_roll5_mean_W":
    case "mean_discharge_current_A":
    case "Current_measured":
    case "current_A":
    case "current_lag1_A":
      return positive
        ? "healthy power and load handling"
        : "heavy or constrained power draw during discharge";
    case "voltage_drop_V":
    case "start_voltage_V":
    case "end_voltage_V":
    case "Voltage_measured":
    case "voltage_V":
    case "voltage_lag1_V":
    case "voltage_roll5_mean_V":
    case "dV_dt_V_per_s":
    case "dv_dt_V_per_s":
      return positive ? "stable discharge voltage" : "noticeable voltage drop under load";
    case "cycle_idx":
    case "elapsed_days":
      return positive ? "low operating age so far" : "accumulated operating age over many cycles";
    case "soc_cycle_pct":
      return positive ? "healthy remaining charge state" : "lower remaining charge state";
    case "coulombic_efficiency_pct":
    case "energy_efficiency_pct":
      return positive ? "high charge-transfer efficiency" : "reduced cycle efficiency";
    default:
      return positive
        ? `${cleanFeatureNoun(feature)} supporting the estimate`
        : `${cleanFeatureNoun(feature)} pulling the estimate down`;
  }
}

function joinNatural(items: string[]): string {
  if (items.length === 0) return "";
  if (items.length === 1) return items[0];
  if (items.length === 2) return `${items[0]} and ${items[1]}`;
  return `${items.slice(0, -1).join(", ")}, and ${items[items.length - 1]}`;
}

export function buildDynamicShapExplanation(
  label: string,
  shap?: ShapExplanation | null,
  unavailableReason?: string,
  contextId?: string,
): string {
  if (!shap || !shap.top_factors?.length) {
    return unavailableReason || shap?.note || `Explanation drivers are unavailable for ${label}.`;
  }

  const top = shap.top_factors.slice(0, 3);
  const lead = top[0];
  const leadPhrase = describeFactorDirection(lead.feature, lead.shap_contribution);

  const upPhrases = Array.from(
    new Set(top.filter((f) => f.shap_contribution >= 0).map((f) => describeFactorDirection(f.feature, f.shap_contribution))),
  );
  const downPhrases = Array.from(
    new Set(top.filter((f) => f.shap_contribution < 0).map((f) => describeFactorDirection(f.feature, f.shap_contribution))),
  );

  const predVal = shap.prediction_value;
  const baseVal = shap.base_value;
  const spanRef = Math.max(Math.abs(baseVal) * 0.04, 0.25);
  let levelNote = "";
  if (predVal !== undefined && predVal !== null) {
    const diff = predVal - baseVal;
    const prefix = contextId ? `${contextId}'s ${label.toLowerCase()} estimate` : `This ${label.toLowerCase()} estimate`;
    if (diff > spanRef) {
      levelNote = `${prefix} sits above typical cells`;
    } else if (diff < -spanRef) {
      levelNote = `${prefix} falls below typical cells`;
    } else {
      levelNote = `${prefix} stays close to the fleet average`;
    }
  } else {
    levelNote = `For ${label.toLowerCase()}`;
  }

  if (downPhrases.length > 0 && upPhrases.length === 0) {
    const others = downPhrases.filter((p) => p !== leadPhrase);
    if (others.length > 0) {
      return `${levelNote} primarily because of ${leadPhrase}, compounded by ${joinNatural(others)}.`;
    }
    return `${levelNote} primarily due to ${leadPhrase}.`;
  }

  if (upPhrases.length > 0 && downPhrases.length === 0) {
    const others = upPhrases.filter((p) => p !== leadPhrase);
    if (others.length > 0) {
      return `${levelNote} mainly thanks to ${leadPhrase}, supported by ${joinNatural(others)}.`;
    }
    return `${levelNote} mainly thanks to ${leadPhrase}.`;
  }

  // Mixed positive and negative influences: highlight what drives the lead vs what offsets it
  if (lead.shap_contribution < 0) {
    const extraDown = downPhrases.filter((p) => p !== leadPhrase);
    const downPart = extraDown.length > 0 ? `${leadPhrase} alongside ${joinNatural(extraDown)}` : leadPhrase;
    return `${levelNote}, held back mainly by ${downPart}, though offset by ${joinNatural(upPhrases)}.`;
  }

  const extraUp = upPhrases.filter((p) => p !== leadPhrase);
  const upPart = extraUp.length > 0 ? `${leadPhrase} and ${joinNatural(extraUp)}` : leadPhrase;
  return `${levelNote}, lifted by ${upPart}, while ${joinNatural(downPhrases)} pulls it down.`;
}
