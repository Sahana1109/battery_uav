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

const MAX_CACHE_ENTRIES = 200;
const DEFAULT_MAX_RETRIES = 3;
const DEFAULT_BASE_DELAY_MS = 2000;
const DEFAULT_MAX_DELAY_MS = 16000;

export class ApiError extends Error {
  status: number;
  retryable: boolean;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryable = status === 0 || status === 429 || status === 502 || status === 503 || status === 504;
  }
}

export interface RetryOptions {
  maxRetries?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
}

const responseCache = new Map<string, unknown>();
const inFlightCache = new Map<string, Promise<unknown>>();
let liveDaqBypassSnapshots = false;

function setCacheEntry(key: string, value: unknown): void {
  if (responseCache.has(key)) {
    responseCache.delete(key);
  }
  responseCache.set(key, value);
  while (responseCache.size > MAX_CACHE_ENTRIES) {
    const oldestKey = responseCache.keys().next().value;
    if (oldestKey === undefined) break;
    responseCache.delete(oldestKey);
  }
}

function getCacheEntry<T>(key: string): T | undefined {
  if (!responseCache.has(key)) return undefined;
  const val = responseCache.get(key) as T;
  responseCache.delete(key);
  responseCache.set(key, val);
  return val;
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException
    ? err.name === "AbortError"
    : err instanceof Error && err.name === "AbortError";
}

function makeAbortError(): Error {
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(makeAbortError());
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(makeAbortError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function withAbortSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(makeAbortError());
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(makeAbortError());
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (val) => {
        signal.removeEventListener("abort", onAbort);
        resolve(val);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
}

async function trySnapshot<T>(snapshotPath: string): Promise<T | null> {
  if (typeof window === "undefined" || liveDaqBypassSnapshots) return null;
  try {
    const res = await fetch(snapshotPath, { cache: "force-cache" });
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

async function rawRequest<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    if (isAbortError(err)) throw err;
    const msg = err instanceof Error ? err.message : String(err);
    throw new ApiError(`Network error: ${msg}`, 0);
  }
  if (!res.ok) {
    let detail = "";
    try {
      detail = JSON.stringify(await res.json());
    } catch {
      /* ignore non-JSON */
    }
    throw new ApiError(`${res.status} ${res.statusText} ${detail}`.trim(), res.status);
  }
  return (await res.json()) as T;
}

async function requestWithBackoff<T>(
  path: string,
  init?: RequestInit,
  retryOpts?: RetryOptions,
): Promise<T> {
  const maxRetries = retryOpts?.maxRetries ?? DEFAULT_MAX_RETRIES;
  const baseDelayMs = retryOpts?.baseDelayMs ?? DEFAULT_BASE_DELAY_MS;
  const maxDelayMs = retryOpts?.maxDelayMs ?? DEFAULT_MAX_DELAY_MS;
  const signal = init?.signal ?? undefined;

  let attempt = 0;
  while (true) {
    try {
      return await rawRequest<T>(path, init);
    } catch (err) {
      if (isAbortError(err)) throw err;
      const retryable = err instanceof ApiError ? err.retryable : false;
      if (!retryable || attempt >= maxRetries) {
        throw err;
      }
      const delayMs = Math.min(maxDelayMs, baseDelayMs * 2 ** attempt);
      attempt += 1;
      await sleep(delayMs, signal);
    }
  }
}

async function cachedRequest<T>(
  cacheKey: string,
  loader: () => Promise<T>,
  signal?: AbortSignal,
  snapshotPath?: string,
): Promise<T> {
  const cached = getCacheEntry<T>(cacheKey);
  if (cached !== undefined) {
    if (signal?.aborted) throw makeAbortError();
    return cached;
  }

  let pending = inFlightCache.get(cacheKey) as Promise<T> | undefined;
  if (!pending) {
    pending = (async () => {
      if (snapshotPath) {
        const snap = await trySnapshot<T>(snapshotPath);
        if (snap !== null) {
          return snap;
        }
      }
      return loader();
    })()
      .then((value) => {
        setCacheEntry(cacheKey, value);
        return value;
      })
      .finally(() => {
        inFlightCache.delete(cacheKey);
      });
    inFlightCache.set(cacheKey, pending);
  }

  return withAbortSignal(pending, signal);
}

/** Invalidate cached entries globally or matching a key prefix (never caches errors). */
export function clearApiCache(prefix?: string): void {
  if (!prefix) {
    responseCache.clear();
    return;
  }
  for (const key of Array.from(responseCache.keys())) {
    if (key.startsWith(prefix)) {
      responseCache.delete(key);
    }
  }
}

export function getApiCacheStats(): { entries: number; inFlight: number } {
  return { entries: responseCache.size, inFlight: inFlightCache.size };
}

export const getHealth = (signal?: AbortSignal) =>
  rawRequest<{ status: string; dataset: string; models: Record<string, unknown> }>("/api/health", { signal });

export const getBatteries = (signal?: AbortSignal) =>
  cachedRequest<BatteryListItem[]>(
    "GET:/api/batteries",
    () =>
      requestWithBackoff<{ dataset: string; batteries: BatteryListItem[] }>("/api/batteries").then(
        (r) => r.batteries,
      ),
    signal,
    "/snapshots/batteries.json",
  );

export const getBatteryOverview = (batteryId: string, cycleIdx?: number, signal?: AbortSignal) => {
  const cycKey = cycleIdx ?? "latest";
  const qs = cycleIdx ? `?cycle_idx=${cycleIdx}` : "";
  const encodedId = encodeURIComponent(batteryId);
  const path = `/api/battery/${encodedId}/overview${qs}`;
  return cachedRequest<BatteryOverviewResponse>(
    `GET:/api/battery/${encodedId}/overview?cycle=${cycKey}`,
    () => requestWithBackoff<BatteryOverviewResponse>(path),
    signal,
    cycleIdx === undefined ? `/snapshots/overview/${encodedId}.json` : undefined,
  );
};

export const getBatteryHistory = (batteryId: string, cycleIdx?: number, signal?: AbortSignal) => {
  const cycKey = cycleIdx ?? "latest";
  const qs = cycleIdx ? `?cycle_idx=${cycleIdx}` : "";
  const encodedId = encodeURIComponent(batteryId);
  const path = `/api/battery/${encodedId}/history${qs}`;
  return cachedRequest<BatteryHistoryResponse>(
    `GET:/api/battery/${encodedId}/history?cycle=${cycKey}`,
    () => requestWithBackoff<BatteryHistoryResponse>(path),
    signal,
    cycleIdx === undefined ? `/snapshots/history/${encodedId}.json` : undefined,
  );
};

export const predictBattery = (
  body: { battery_id: string; horizon_cycles: number; cycle_idx?: number; step_index?: number },
  signal?: AbortSignal,
) => {
  const cycKey = body.cycle_idx ?? "latest";
  const stepKey = body.step_index ?? "default";
  const encodedId = encodeURIComponent(body.battery_id);
  const cacheKey = `POST:/api/battery/predict?battery=${encodedId}&cycle=${cycKey}&h=${body.horizon_cycles}&step=${stepKey}`;
  const isDefaultSnapshot =
    body.cycle_idx === undefined && body.step_index === undefined && body.horizon_cycles === 10;
  return cachedRequest<PredictionResponse>(
    cacheKey,
    () =>
      requestWithBackoff<PredictionResponse>("/api/battery/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    signal,
    isDefaultSnapshot ? `/snapshots/predict/${encodedId}.json` : undefined,
  );
};

export const getModelPerformance = (signal?: AbortSignal) =>
  cachedRequest<ModelPerformanceResponse>(
    "GET:/api/models/performance",
    () => requestWithBackoff<ModelPerformanceResponse>("/api/models/performance"),
    signal,
    "/snapshots/models_performance.json",
  );

export const getBatteryPhysics = (batteryId: string, cycleIdx?: number, signal?: AbortSignal) => {
  const cycKey = cycleIdx ?? "latest";
  const qs = cycleIdx ? `?cycle_idx=${cycleIdx}` : "";
  const encodedId = encodeURIComponent(batteryId);
  const path = `/api/battery/${encodedId}/physics${qs}`;
  return cachedRequest<BatteryPhysicsResponse>(
    `GET:/api/battery/${encodedId}/physics?cycle=${cycKey}`,
    () => requestWithBackoff<BatteryPhysicsResponse>(path),
    signal,
    cycleIdx === undefined ? `/snapshots/physics/${encodedId}.json` : undefined,
  );
};

export const evaluatePack = (
  body: { fault_type: string; target_cell: string; n_particles?: number; battery_id?: string; cycle_idx?: number },
  signal?: AbortSignal,
) => {
  const batId = body.battery_id ?? "default";
  const encodedBat = encodeURIComponent(batId);
  const cycKey = body.cycle_idx ?? "latest";
  const nKey = body.n_particles ?? 800;
  const cacheKey = `POST:/api/pack/evaluate?battery=${encodedBat}&cycle=${cycKey}&fault=${encodeURIComponent(body.fault_type)}&target=${encodeURIComponent(body.target_cell)}&n=${nKey}`;
  const isDefaultSnapshot =
    body.fault_type === "nominal" &&
    body.target_cell === "C4" &&
    body.cycle_idx === undefined &&
    nKey === 600 &&
    Boolean(body.battery_id);
  return cachedRequest<PackEvaluateResponse>(
    cacheKey,
    () =>
      requestWithBackoff<PackEvaluateResponse>("/api/pack/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    signal,
    isDefaultSnapshot ? `/snapshots/pack/${encodedBat}.json` : undefined,
  );
};

export const getDaqState = (signal?: AbortSignal) =>
  rawRequest<DaqStatusResponse>("/api/daq/state", { signal });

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
}) => {
  liveDaqBypassSnapshots = true;
  clearApiCache("GET:/api/battery/");
  return rawRequest<DaqStatusResponse>("/api/daq/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
};

export const stopDaqStream = () => {
  liveDaqBypassSnapshots = false;
  return rawRequest<DaqStatusResponse>("/api/daq/stop", { method: "POST" });
};
