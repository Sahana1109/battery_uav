export interface BatteryListItem {
  battery_id: string;
  dataset_source: string;
  split: "dev" | "test";
  ambient_temperature: number;
  initial_cap_Ah: number | null;
  latest_cap_Ah: number | null;
  latest_soh_nominal_pct: number | null;
  latest_soh_initial_pct: number | null;
  valid_cycles: number;
  clean_cycles: number;
  aborted_cycles: number;
  early_voltage_cutoffs?: number;
  partial_test_stops?: number;
  invalid_eis_fits: number;
  is_censored: boolean;
  is_crashed_cohort: boolean;
  eol_cycle_idx: number | null;
  latest_re_mOhm: number | null;
  latest_rct_mOhm: number | null;
  imp_ambient_temp_c: number | null;
  latest_ce_pct: number | null;
  latest_ee_pct: number | null;
}

export interface BatteryOverviewResponse {
  battery_id: string;
  dataset_source: string;
  split: string;
  chemistry: string;
  selected_cycle_idx: number;
  direct_measurements: {
    capacity_Ah: number | null;
    initial_validated_cap_Ah: number | null;
    nominal_rated_cap_Ah: number;
    voltage_V: number | null;
    current_A: number | null;
    temperature_degC: number | null;
    max_cycle_temp_degC: number | null;
    ambient_temperature_degC: number | null;
    re_mOhm: number | null;
    rct_mOhm: number | null;
    imp_ambient_temp_c: number | null;
    cycle_idx: number;
    total_valid_cycles: number;
    elapsed_days: number | null;
  };
  calculated_kpis: {
    soc_cycle_pct: number | null;
    soc_note: string;
    soh_initial_pct: number | null;
    soh_nominal_pct: number | null;
    capacity_retention_pct: number | null;
    capacity_fade_initial_Ah: number | null;
    capacity_fade_rate_pct_per_cycle: number | null;
    actual_power_W: number | null;
    mean_cycle_power_W: number | null;
    total_discharge_energy_Wh: number | null;
    prior_charge_energy_Wh: number | null;
    coulombic_efficiency_pct: number | null;
    energy_efficiency_pct: number | null;
    efficiency_note: string | null;
    re_growth_pct: number | null;
    rct_growth_pct: number | null;
  };
  quality_and_censoring: {
    is_clean_cycle: boolean;
    is_crashed_cohort: boolean;
    is_censored: boolean;
    eol_cycle_idx: number | null;
    documented_eol_Ah: number | null;
    documented_eol_cycle_idx: number | null;
    aborted_discharges: number;
    early_voltage_cutoffs?: number;
    partial_test_stops?: number;
    invalid_eis_fits: number;
    imp_condition_warning: string | null;
  };
}

export interface CycleHistoryPoint {
  cycle_idx: number;
  elapsed_days: number | null;
  capacity_Ah: number | null;
  soh_initial_pct: number | null;
  soh_nominal_pct: number | null;
  re_mOhm: number | null;
  rct_mOhm: number | null;
  re_growth_pct: number | null;
  rct_growth_pct: number | null;
  imp_ambient_temp_c: number | null;
  mean_power_W: number | null;
  total_energy_Wh: number | null;
  max_temp_degC: number | null;
  coulombic_efficiency_pct: number | null;
  energy_efficiency_pct: number | null;
  is_clean_cycle: boolean;
}

export interface CycleTimeseriesPoint {
  time_s: number;
  voltage_V: number;
  current_A: number;
  temp_degC: number;
  power_W: number;
  cum_energy_Wh: number;
  soc_pct: number;
}

export interface BatteryHistoryResponse {
  battery_id: string;
  dataset_source: string;
  available_ts_cycles: number[];
  selected_ts_cycle: number | null;
  cycle_history: CycleHistoryPoint[];
  cycle_timeseries: CycleTimeseriesPoint[];
}

export interface ShapFactor {
  feature: string;
  feature_value: number;
  shap_contribution: number;
  direction: "increases_prediction" | "decreases_prediction";
  attribution_note: string;
}

export interface ShapExplanation {
  explainer_type?: string;
  base_value: number;
  prediction_value?: number;
  shap_sum?: number;
  additivity_diff?: number;
  top_factors: ShapFactor[];
  all_factors?: ShapFactor[];
  main_factor: string | null;
  note?: string;
}

export interface OperationalTrajectoryPoint {
  time_s: number;
  actual_future_voltage_V: number;
  pred_voltage_V: number;
  actual_future_current_A: number;
  pred_current_A: number;
  actual_future_power_W: number;
  pred_power_W: number;
  actual_rem_energy_Wh: number;
  pred_rem_energy_Wh: number;
  actual_future_temp_degC: number;
  pred_temp_degC: number;
}

export interface AnomalyFinding {
  category: "Data Quality Error" | "Statistical Anomaly" | "Confirmed Engineering Fault";
  severity: string;
  code: string;
  detail: string;
}

export interface PredictionResponse {
  battery_id: string;
  dataset_source: string;
  soh_forecast: {
    available: boolean;
    reason?: string;
    current_soh_pct?: number;
    predicted_soh_pct?: number;
    lower_bound?: number;
    upper_bound?: number;
    horizon_cycles?: number;
    model_name?: string;
    shap_explanation?: ShapExplanation;
  };
  capacity_forecast: {
    available: boolean;
    reason?: string;
    current_capacity_Ah?: number;
    initial_capacity_Ah?: number;
    predicted_capacity_Ah?: number;
    lower_bound?: number;
    upper_bound?: number;
    horizon_cycles?: number;
    model_name?: string;
    shap_explanation?: ShapExplanation;
  };
  rul_forecast: {
    available: boolean;
    already_at_eol?: boolean;
    reason?: string;
    predicted_rul_cycles?: number;
    lower_bound?: number;
    upper_bound?: number;
    is_censored?: boolean;
    eol_threshold_pct?: number;
    model_name?: string;
    shap_explanation?: ShapExplanation;
  };
  operational_forecast: {
    available: boolean;
    reason?: string;
    cycle_idx?: number;
    time_s?: number;
    horizon_seconds?: number;
    voltage?: {
      actual_now_V: number;
      actual_future_V: number;
      predicted_V: number;
      lower_bound: number;
      upper_bound: number;
      model_name: string;
      shap: ShapExplanation;
    };
    current?: {
      actual_now_A: number;
      actual_future_A: number;
      predicted_A: number;
      lower_bound: number;
      upper_bound: number;
      model_name: string;
      shap?: ShapExplanation;
    };
    power?: {
      actual_now_W: number;
      actual_future_W: number;
      predicted_W: number;
      lower_bound: number;
      upper_bound: number;
      model_name: string;
      shap: ShapExplanation;
    };
    energy?: {
      cumulative_delivered_Wh: number;
      actual_remaining_Wh: number;
      predicted_remaining_Wh: number;
      lower_bound: number;
      upper_bound: number;
      model_name: string;
      shap?: ShapExplanation;
    };
    temperature?: {
      actual_now_degC: number;
      actual_future_degC: number;
      predicted_degC: number;
      lower_bound: number;
      upper_bound: number;
      model_name: string;
      shap: ShapExplanation;
    };
  };
  operational_trajectory: OperationalTrajectoryPoint[];
  anomaly: {
    overall_category: string;
    is_anomalous: boolean;
    statistical_anomaly_score: number | null;
    findings: AnomalyFinding[];
    shap_explanation?: ShapExplanation;
  };
  maintenance: {
    status: string;
    detected_issue: string;
    supporting_measurements: string[];
    why_it_matters: string;
    reason: string;
    action: string;
    inspection_required: boolean;
  };
  readiness: {
    readiness_status: string;
    summary: string;
    conditions_requiring_attention: string[];
  };
  intelligence_brief: {
    title: string;
    summary: string;
    sections: Record<string, { category: string; text: string; validation: { valid: boolean } }>;
  };
}

export interface ModelStatusSummary {
  available: boolean;
  task_name?: string;
  model_name?: string;
  model_version?: string;
  trained_at?: string;
  conformal_alpha?: number;
  conformal_half_width?: number;
  train_groups?: number;
  test_groups?: number;
  test_battery_ids?: string[];
  metrics?: {
    train_mae?: number;
    val_mae?: number;
    test_mae?: number;
    test_rmse?: number;
    test_r2?: number;
    test_mape_pct?: number | null;
    conformal_coverage?: number;
    conformal_mean_width?: number;
    test_statistical_anomaly_rate?: number;
  };
  global_shap_importance?: { feature: string; mean_abs_shap: number }[];
}

export interface ModelPerformanceResponse {
  dataset_source: string;
  models: Record<string, ModelStatusSummary>;
  comparison_table: {
    task: string;
    validation_mode: string;
    model_name: string;
    target_variable: string;
    train_mae: number;
    val_mae: number;
    test_mae: number;
    test_rmse: number;
    test_r2: number;
    test_mape_pct: number | null;
    selected: boolean;
  }[];
}

export interface ParticleFilterRulResult {
  current_cycle_idx: number;
  n_particles: number;
  eol_threshold_pct: number;
  rul_median_cycles: number;
  rul_mean_cycles: number;
  rul_lower_p05_cycles: number;
  rul_upper_p95_cycles: number;
  eol_within_50_cycles_prob: number;
  projected_soh_horizons: {
    horizon_cycles: number;
    target_cycle_idx: number;
    median_soh_pct: number;
    p05_soh_pct: number;
    p95_soh_pct: number;
  }[];
}

export interface EcmEkfResult {
  soc_ekf_mid_pct: number;
  soc_ekf_end_pct: number;
  soc_coulomb_end_pct: number;
  coulomb_drift_end_pct: number;
  max_abs_coulomb_drift_pct: number;
  coulomb_drift_detected: boolean;
  mean_abs_innovation_mV: number;
  sop_discharge_mid_w: number;
  sop_charge_mid_w: number;
  sop_max_discharge_a: number;
  ekf_soc_std_pct: number;
}

export interface BatteryPhysicsResponse {
  battery_id: string;
  cycle_idx?: number;
  available: boolean;
  reason?: string;
  ecm_ekf?: EcmEkfResult;
  hybrid_soh_nn_pct?: number | null;
  hybrid_soh_shap?: ShapExplanation | null;
  particle_filter_rul?: ParticleFilterRulResult;
}

export interface PackShapAttribution {
  available: boolean;
  focus_cell_id: string;
  focus_battery_id?: string | null;
  focus_cycle_idx?: number;
  focus_soh_pct?: number | null;
  focus_rul_cycles?: number | null;
  soh_shap?: ShapExplanation | null;
  rul_shap?: ShapExplanation | null;
  anomaly_shap?: ShapExplanation | null;
  ekf_innovation_mV?: number;
  coulomb_drift_pct?: number;
  note?: string;
  reason?: string;
}

export interface PackEvaluateResponse {
  dataset_source: string;
  pack_cell_mapping: Record<string, string>;
  pack_cycle_mapping?: Record<string, number>;
  quarantine_notice?: string | null;
  fault_injection: {
    fault_type: string;
    target_cell: string | null;
    expected_channel_hint?: string | null;
  };
  pack_cells_count: number;
  pack_soc_ekf_pct: number;
  pack_sop_discharge_kw: number;
  pack_rul_median_cycles: number;
  pack_voltage_imbalance_mv: number;
  pack_thermal_gradient_c: number;
  pack_alerts: { severity: string; code: string; detail: string }[];
  weakest_rul_cell: string;
  weakest_sop_cell: string;
  max_coulomb_drift_pct: number;
  coulomb_drift_cells: string[];
  pack_shap_attribution?: PackShapAttribution;
  pack_tfet_max_c?: number;
  pack_bal_stat_mask?: number;
  pack_fault_reg_flags?: string[];
  pack_telemetry_frames?: PackTelemetryFrame[];
  cells: Record<
    string,
    {
      ecm_ekf: EcmEkfResult;
      hybrid_soh_nn_pct: number | null;
      hybrid_soh_shap?: ShapExplanation | null;
      particle_filter_rul: ParticleFilterRulResult;
    }
  >;
}

export interface PackTelemetryCellFrame {
  cell_id: string;
  voltage_v: number;
  current_a: number;
  temp_c: number;
  dT_dt_c_per_min: number;
  soc_ekf_pct: number;
  sop_w: number;
  delta_from_mean_mv: number;
  balancing: boolean;
  status: "green" | "amber" | "red";
}

export interface PackTelemetryFrame {
  frame_idx: number;
  t_s: number;
  progress_pct: number;
  pack_voltage_v: number;
  pack_current_a: number;
  pack_soc_pct: number;
  pack_sop_kw: number;
  estimated_endurance_min: number;
  pack_dv_mv: number;
  pack_dt_c: number;
  max_dT_dt_c_per_min: number;
  tfet_c: number;
  bal_stat_mask: number;
  fault_reg_flags: string[];
  status: "green" | "amber" | "red";
  cells: PackTelemetryCellFrame[];
}

export interface DaqFaultLogEntry {
  seq: number;
  timestamp_utc: string;
  elapsed_s: number | null;
  source_mode: string;
  status: "green" | "amber" | "red";
  go_nogo: string;
  weakest_cell_id: string | null;
  fault_flags: string[];
  summary: string;
}

export interface DaqHealthState {
  timestamp_s: number;
  cycle_idx: number;
  step_idx: number;
  go_nogo: "GO" | "ADVISORY" | "NO-GO";
  status: "green" | "amber" | "red";
  health_score: number;
  xai_summary: string;
  fault_flags: string[];
  reasons_red: string[];
  reasons_amber: string[];
  replay_completed?: boolean;
  pack: {
    pack_voltage_v: number;
    load_voltage_v: number | null;
    vpack_vload_diff_v: number;
    pack_current_a: number;
    soc_ekf_pct: number;
    soc_coulomb_pct: number;
    coulomb_drift_pct: number;
    coulomb_drift_detected: boolean;
    max_abs_innovation_v: number;
    sop_discharge_kw: number;
    sop_charge_kw: number;
    estimated_endurance_min: number;
    dv_imbalance_mv: number;
    dt_pack_c: number;
    max_dt_dt_c_per_min: number;
    tfet_c: number;
    rdc_mean_ohm: number;
    rdc_max_ohm: number;
    rdc_max_growth_pct: number;
    weakest_cell_id: string;
    active_balancing_cells: string[];
    bal_stat_mask: number;
    fault_reg_mask: number;
    stale: boolean;
    stale_age_s: number;
    qc_flags: string[];
  };
  cells: {
    cell_id: string;
    voltage_v: number;
    delta_from_mean_mv: number;
    temp_c: number;
    soc_ekf_pct: number;
    soc_coulomb_pct: number;
    rdc_ohm: number;
    rdc_growth_pct: number;
    balancing: boolean;
    bal_duty_cycle_pct: number;
    status: "green" | "amber" | "red";
  }[];
  soh: {
    soh_combined_pct: number;
    soh_nn_pct: number | null;
    rdc_ratio_vs_baseline: number;
  };
  rul: {
    rul_median_cycles: number;
    rul_mean_cycles: number;
    rul_lower_95_cycles: number;
    rul_upper_95_cycles: number;
    eol_within_50_cycles_prob: number;
  };
  timing_ms: Record<string, number>;
}

export interface DaqStatusResponse {
  seq_id: number;
  source_mode: "disconnected" | "live_hardware" | "replay_demo";
  is_live_hardware: boolean;
  transport: string;
  source_label: string;
  replay_speed: number;
  last_update_iso: string | null;
  stale: boolean;
  stale_age_s: number;
  error: string | null;
  ring_buffer_frames: number;
  qc_stats: Record<string, number>;
  latency_stats: {
    n_steps?: number;
    mean_ms?: number;
    p95_ms?: number;
    p99_ms?: number;
    throughput_hz?: number;
  };
  health_state: DaqHealthState | null;
  fault_log: DaqFaultLogEntry[];
}
