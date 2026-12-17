import type {
  BatteryHistoryResponse,
  BatteryListItem,
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  DaqStatusResponse,
  ModelPerformanceResponse,
  PackEvaluateResponse,
  PredictionResponse,
} from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let detail = "";
    try {
      detail = JSON.stringify(await res.json());
    } catch {
      /* ignore non-JSON */
    }
    throw new Error(`${res.status} ${res.statusText} ${detail}`.trim());
  }
  return (await res.json()) as T;
}

export const getHealth = (signal?: AbortSignal) =>
  request<{ status: string; dataset: string; models: Record<string, unknown> }>("/api/health", { signal });

export const getBatteries = (signal?: AbortSignal) =>
  request<{ dataset: string; batteries: BatteryListItem[] }>("/api/batteries", { signal }).then((r) => r.batteries);

export const getBatteryOverview = (batteryId: string, cycleIdx?: number, signal?: AbortSignal) => {
  const qs = cycleIdx ? `?cycle_idx=${cycleIdx}` : "";
  return request<BatteryOverviewResponse>(`/api/battery/${encodeURIComponent(batteryId)}/overview${qs}`, { signal });
};

export const getBatteryHistory = (batteryId: string, cycleIdx?: number, signal?: AbortSignal) => {
  const qs = cycleIdx ? `?cycle_idx=${cycleIdx}` : "";
  return request<BatteryHistoryResponse>(`/api/battery/${encodeURIComponent(batteryId)}/history${qs}`, { signal });
};

export const predictBattery = (
  body: { battery_id: string; horizon_cycles: number; cycle_idx?: number; step_index?: number },
  signal?: AbortSignal,
) =>
  request<PredictionResponse>("/api/battery/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

export const getModelPerformance = (signal?: AbortSignal) =>
  request<ModelPerformanceResponse>("/api/models/performance", { signal });

export const getBatteryPhysics = (batteryId: string, cycleIdx?: number, signal?: AbortSignal) => {
  const qs = cycleIdx ? `?cycle_idx=${cycleIdx}` : "";
  return request<BatteryPhysicsResponse>(`/api/battery/${encodeURIComponent(batteryId)}/physics${qs}`, { signal });
};

export const evaluatePack = (
  body: { fault_type: string; target_cell: string; n_particles?: number; battery_id?: string; cycle_idx?: number },
  signal?: AbortSignal,
) =>
  request<PackEvaluateResponse>("/api/pack/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

export const getDaqState = (signal?: AbortSignal) =>
  request<DaqStatusResponse>("/api/daq/state", { signal });

export const startDaqStream = (body: {
  mode: "live" | "replay";
  transport?: string;
  host?: string;
  udp_port?: number;
  port?: string;
  baudrate?: number;
  can_channel?: string;
  file_path?: string;
  replay_speed?: number;
}) =>
  request<DaqStatusResponse>("/api/daq/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const stopDaqStream = () =>
  request<DaqStatusResponse>("/api/daq/stop", { method: "POST" });
