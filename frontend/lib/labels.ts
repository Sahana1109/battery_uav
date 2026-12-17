/**
 * Plain-English industry translations for developer field names,
 * engineering diagnostic codes, and dataset cohort labels.
 */

export const FEATURE_DISPLAY_NAMES: Record<string, string> = {
  ambient_temperature: "Chamber Ambient Temperature (°C)",
  cycle_idx: "Completed Discharge Cycles",
  elapsed_days: "Operating Age (Days)",
  initial_cap_Ah: "Initial Validated Capacity (Ah)",
  capacity_Ah: "Current Discharge Capacity (Ah)",
  soh_nominal_pct: "Health vs. 2.0 Ah Rated Spec (%)",
  soh_initial_pct: "Current Battery Health (% Initial)",
  capacity_fade_nominal_Ah: "Capacity Loss vs. Rated Spec (Ah)",
  capacity_fade_initial_Ah: "Cumulative Capacity Fade (Ah)",
  prev_soh_initial_pct: "Prior-Cycle Battery Health (%)",
  delta_soh_1cyc: "Single-Cycle Health Shift (%)",
  capacity_fade_rate_per_cycle: "Average Fade Rate (% / Cycle)",
  rolling3_soh_mean: "3-Cycle Smoothed Health Trend (%)",
  rolling3_soh_std: "3-Cycle Health Volatility",
  last_Re_mOhm: "Electrolyte Resistance Re (mΩ)",
  last_Rct_mOhm: "Charge-Transfer Resistance Rct (mΩ)",
  imp_ambient_temp_c: "Impedance Test Temperature (°C)",
  re_growth_pct: "Electrolyte Resistance Growth (%)",
  rct_growth_pct: "Charge-Transfer Resistance Growth (%)",
  delta_re_1cyc_mOhm: "Recent Electrolyte Resistance Shift",
  delta_rct_1cyc_mOhm: "Recent Charge-Transfer Resistance Shift",
  duration_s: "Discharge Duration (s)",
  mean_power_W: "Average Discharge Power (W)",
  max_power_W: "Peak Discharge Power (W)",
  total_energy_Wh: "Total Cycle Energy Delivered (Wh)",
  start_voltage_V: "Start-of-Discharge Voltage (V)",
  end_voltage_V: "End-of-Discharge Cutoff Voltage (V)",
  voltage_drop_V: "Cycle Voltage Drop (V)",
  mean_discharge_current_A: "Average Discharge Current (A)",
  is_pulsed_load: "Pulsed Load Duty Profile",
  mean_temp_degC: "Average Cell Temperature (°C)",
  max_temp_degC: "Peak Cell Temperature (°C)",
  temp_rise_degC: "Intra-Cycle Temperature Rise (°C)",
  coulombic_efficiency_pct: "Coulombic Efficiency (%)",
  energy_efficiency_pct: "Round-Trip Energy Efficiency (%)",
  horizon_cycles: "Forecast Window (Cycles)",
  Time: "Elapsed Cycle Time (s)",
  dt_s: "Measurement Interval (s)",
  Voltage_measured: "Terminal Voltage (V)",
  Current_measured: "Load Current (A)",
  Temperature_measured: "Cell Surface Temperature (°C)",
  power_discharge_W: "Instantaneous Power Output (W)",
  cum_energy_Wh: "Cumulative Energy Delivered (Wh)",
  soc_cycle_pct: "Remaining Cycle Charge (%)",
  cycle_soh_nominal_pct: "Cycle Health vs. Rated Spec (%)",
  cycle_soh_initial_pct: "Cycle Health vs. Initial Baseline (%)",
  voltage_lag1_V: "Prior-Step Voltage (V)",
  current_lag1_A: "Prior-Step Current (A)",
  temp_lag1_degC: "Prior-Step Temperature (°C)",
  power_lag1_W: "Prior-Step Power (W)",
  power_lag2_W: "2-Step Prior Power (W)",
  power_lag5_W: "5-Step Prior Power (W)",
  power_roll5_mean_W: "Recent 5-Step Average Power (W)",
  power_roll5_std_W: "Recent 5-Step Power Fluctuation",
  voltage_roll5_mean_V: "Recent 5-Step Average Voltage (V)",
  temp_roll5_mean_degC: "Recent 5-Step Average Temperature (°C)",
  dV_dt_V_per_s: "Voltage Drop Rate (V/s)",
  dI_dt_A_per_s: "Current Change Rate (A/s)",
  dT_dt_degC_per_s: "Self-Heating Rate (°C/s)",
  dP_dt_W_per_s: "Power Change Rate (W/s)",
  voltage_V: "Terminal Voltage (V)",
  current_A: "Load Current (A)",
  temp_degC: "Cell Temperature (°C)",
  temp_above_ambient_degC: "Temperature Above Ambient (°C)",
  dv_dt_V_per_s: "Voltage Slope (V/s)",
};

export function humanizeFeature(name: string | null | undefined): string {
  if (!name) return "—";
  if (FEATURE_DISPLAY_NAMES[name]) return FEATURE_DISPLAY_NAMES[name];
  return name
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

const DIAGNOSTIC_LABELS: Record<string, string> = {
  DQ_CAPACITY_INVALID: "Capacity Reading Out of Range",
  DQ_VOLTAGE_EXCURSION: "Voltage Sensor Excursion",
  DQ_TESTBED_SOFTWARE_CRASH: "Testbed Software Interruption",
  DQ_IMPEDANCE_RE_INVALID: "Invalid Resistance Fit (Re)",
  DQ_IMPEDANCE_RCT_INVALID: "Invalid Resistance Fit (Rct)",
  ENG_OVER_TEMPERATURE: "Critical High Temperature",
  MON_ELEVATED_TEMPERATURE: "Elevated Temperature Watch",
  ENG_LOW_TEMPERATURE: "Cold-Soak Temperature Alert",
  ENG_CRITICAL_RESISTANCE: "Critical Resistance Surge",
  MON_RESISTANCE_GROWTH: "Resistance Growth Watch",
  ENG_SUDDEN_HEALTH_DROP: "Abrupt Capacity Drop",
  MON_FAST_FADE: "Accelerated Degradation Rate",
  ENG_END_OF_LIFE: "End-of-Life Reached",
  MON_APPROACHING_EOL: "Approaching End-of-Life",
  STAT_ANOMALY: "Unusual Operating Pattern",
  CUV_AMBER: "Low Cell Voltage Warning",
  CUV_RED: "Critical Cell Undervoltage",
  COV_AMBER: "High Cell Voltage Warning",
  COV_RED: "Critical Cell Overvoltage",
  DV_AMBER: "Voltage Imbalance Warning",
  DV_RED: "Critical Voltage Imbalance",
  OTD_AMBER: "Elevated Cell Temperature",
  OTD_RED: "Critical Overtemperature",
  DT_AMBER: "Thermal Spread Warning",
  DT_RED: "Critical Thermal Spread",
  TFET_AMBER: "Elevated MOSFET Temperature",
  TFET_RED: "MOSFET Thermal Overload",
  COULOMB_DRIFT: "Coulomb Counter Drift",
  RUL_LOW: "Low Remaining Life",
  PACK_IMBALANCE_AMBER: "Pack Voltage Imbalance Warning",
  PACK_IMBALANCE_RED: "Critical Pack Voltage Imbalance",
  PACK_THERMAL_GRADIENT_AMBER: "Pack Thermal Spread Warning",
  PACK_THERMAL_GRADIENT_RED: "Critical Pack Thermal Spread",
  COULOMB_DRIFT_FAULT: "Coulomb Counting Drift Fault",
  ECM_RESIDUAL_FAULT: "ECM Voltage Innovation Fault",
  PACK_RUL_CRITICAL: "Critical Low Remaining Life",
  PACK_RUL_AMBER: "Low Remaining Life Warning",
};

const FAULT_SCENARIO_LABELS: Record<string, string> = {
  nominal: "Nominal",
  coulomb_drift: "Coulomb Drift",
  resistance_surge: "Resistance Surge",
  thermal_excursion: "Thermal Excursion",
  accelerated_fade: "Accelerated Fade",
};

export function humanizeDiagnosticCode(code: string): string {
  return DIAGNOSTIC_LABELS[code] || code.replace(/^(DQ_|ENG_|MON_|PACK_)/, "").replace(/_/g, " ");
}

export function humanizeFaultScenario(scenario: string): string {
  return FAULT_SCENARIO_LABELS[scenario] || humanizeFeature(scenario);
}

export function humanizeXaiSummary(summary: string | null | undefined): string {
  if (!summary) return "";
  let out = summary;
  for (const ch of [
    "temp_above_ambient_degC",
    "dT_dt_degC_per_s",
    "dv_dt_V_per_s",
    "voltage_V",
    "current_A",
    "temp_degC",
  ]) {
    out = out.replaceAll(`'${ch}'`, `'${FEATURE_DISPLAY_NAMES[ch] ?? ch}'`).replaceAll(ch, FEATURE_DISPLAY_NAMES[ch] ?? ch);
  }
  return out;
}

export function humanizePartition(split: string): string {
  return split.toLowerCase() === "test" ? "Validation Holdout" : "Reference Cohort";
}
