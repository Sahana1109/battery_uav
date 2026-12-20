"use client";

import { memo, useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, WifiOff } from "lucide-react";
import { cx } from "@/lib/ui";
import {
  API_BASE,
  getBatteries,
  getBatteryHistory,
  getBatteryOverview,
  getBatteryPhysics,
  getModelPerformance,
  predictBattery,
  stopDaqStream,
} from "@/lib/api";
import type {
  BatteryHistoryResponse,
  BatteryListItem,
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  DaqStatusResponse,
  ModelPerformanceResponse,
  PackEvaluateResponse,
  PredictionResponse,
} from "@/lib/types";
import { BatteryOverview } from "@/components/BatteryOverview";
import { CellDetailDrawer } from "@/components/CellDetailDrawer";
import { CellHealthGrid } from "@/components/CellHealthGrid";
import { ChatbotDrawer } from "@/components/ChatbotDrawer";
import { ControlBar } from "@/components/ControlBar";
import { Header } from "@/components/Header";
import { InspectionReport } from "@/components/InspectionReport";
import { type FaultLogEntry, PackMatrixView } from "@/components/PackMatrixView";

type EndpointKey = "batteries" | "overview" | "pred";

const MemoControlBar = memo(ControlBar);
const MemoBatteryOverview = memo(BatteryOverview);
const MemoCellHealthGrid = memo(CellHealthGrid);
const MemoCellDetailDrawer = memo(CellDetailDrawer);
const MemoPackMatrixView = memo(PackMatrixView);
const MemoChatbotDrawer = memo(ChatbotDrawer);
const MemoInspectionReport = memo(InspectionReport);

export default function Page() {
  const [batteries, setBatteries] = useState<BatteryListItem[]>([]);
  const [selectedId, setSelectedId] = useState("B0007");
  const [selectedLiveCellId, setSelectedLiveCellId] = useState<string>("C1");
  const [detailOpen, setDetailOpen] = useState(false);

  const [cycleIdx, setCycleIdx] = useState<number | undefined>(undefined);
  const [playing, setPlaying] = useState(false);
  const [playStep, setPlayStep] = useState(1);
  const [overviewLoading, setOverviewLoading] = useState(false);
  const [predLoading, setPredLoading] = useState(false);
  const cycleLoading = overviewLoading || predLoading;
  const [historyLoading, setHistoryLoading] = useState(false);
  const [physicsLoading, setPhysicsLoading] = useState(false);
  const horizonCycles = 10;

  const [overview, setOverview] = useState<BatteryOverviewResponse | null>(null);
  const [history, setHistory] = useState<BatteryHistoryResponse | null>(null);
  const [pred, setPred] = useState<PredictionResponse | null>(null);
  const [physics, setPhysics] = useState<BatteryPhysicsResponse | null>(null);
  const [pack, setPack] = useState<PackEvaluateResponse | null>(null);
  const [perf, setPerf] = useState<ModelPerformanceResponse | null>(null);
  const [daq, setDaq] = useState<DaqStatusResponse | null>(null);
  const [faultLog, setFaultLog] = useState<FaultLogEntry[]>([]);

  const [endpointErrors, setEndpointErrors] = useState<Partial<Record<EndpointKey, string>>>({});
  const [retries, setRetries] = useState<Record<EndpointKey, number>>({
    batteries: 0,
    overview: 0,
    pred: 0,
  });
  const [online, setOnline] = useState(true);
  const [reportTime, setReportTime] = useState<string | null>(null);
  const perfInFlightRef = useRef<Promise<ModelPerformanceResponse | null> | null>(null);

  const setEndpointError = useCallback((key: EndpointKey, msg: string | null) => {
    setEndpointErrors((prev) => {
      if (msg === null) {
        if (!(key in prev)) return prev;
        const next = { ...prev };
        delete next[key];
        return next;
      }
      if (prev[key] === msg) return prev;
      return { ...prev, [key]: msg };
    });
  }, []);

  // 1. Initial essential request: monitored battery list (also checks backend reachability)
  useEffect(() => {
    const ctrl = new AbortController();
    getBatteries(ctrl.signal)
      .then((list) => {
        setBatteries(list);
        setOnline(true);
        setEndpointError("batteries", null);
        if (list.length > 0 && !list.some((b) => b.battery_id === selectedId)) {
          setSelectedId(list[0].battery_id);
        }
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setOnline(false);
        setEndpointError("batteries", e instanceof Error ? e.message : String(e));
      });
    return () => ctrl.abort();
  }, [retries.batteries, setEndpointError]);

  // Subscribe to SSE real-time DAQ stream whenever an active DAQ session is running
  useEffect(() => {
    if (!daq || daq.source_mode === "disconnected") return;
    const es = new EventSource(`${API_BASE}/api/daq/stream`);
    es.onmessage = (ev) => {
      try {
        const next = JSON.parse(ev.data) as DaqStatusResponse;
        setDaq(next);
      } catch {
        /* ignore malformed frame */
      }
    };
    es.onerror = () => {
      es.close();
    };
    return () => es.close();
  }, [daq?.source_mode]);

  // Lazily load model performance only when print report or chatbot opens
  const ensureModelPerformance = useCallback((): Promise<ModelPerformanceResponse | null> => {
    if (perf) return Promise.resolve(perf);
    if (perfInFlightRef.current) return perfInFlightRef.current;
    const p = getModelPerformance()
      .then((data) => {
        setPerf(data);
        return data;
      })
      .catch(() => null)
      .finally(() => {
        perfInFlightRef.current = null;
      });
    perfInFlightRef.current = p;
    return p;
  }, [perf]);

  // 2a. Primary overview request for the active cell/cycle (independently retried on failure)
  useEffect(() => {
    if (!selectedId) return;
    const ctrl = new AbortController();
    setOverviewLoading(true);

    getBatteryOverview(selectedId, cycleIdx, ctrl.signal)
      .then((ov) => {
        setOverview(ov);
        setOnline(true);
        setEndpointError("overview", null);
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) {
          setOnline(false);
          setEndpointError("overview", e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setOverviewLoading(false);
      });

    return () => ctrl.abort();
  }, [selectedId, cycleIdx, retries.overview, setEndpointError]);

  // 2b. Primary prediction request for the active cell/cycle (independently retried on failure)
  useEffect(() => {
    if (!selectedId) return;
    const ctrl = new AbortController();

    setPredLoading(true);

    predictBattery({ battery_id: selectedId, horizon_cycles: horizonCycles, cycle_idx: cycleIdx }, ctrl.signal)
      .then((pr) => {
        setPred(pr);
        setOnline(true);
        setEndpointError("pred", null);
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) {
          setEndpointError("pred", e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setPredLoading(false);
      });

    return () => ctrl.abort();
  }, [selectedId, cycleIdx, horizonCycles, retries.pred, setEndpointError]);

  const liveActive = Boolean(daq?.health_state && daq.source_mode !== "disconnected");
  const liveState = liveActive ? daq?.health_state ?? null : null;

  // 3. Deferred detail-drawer requests: history & physics load only when the detail drawer is opened
  useEffect(() => {
    if (!detailOpen || liveState || !selectedId) return;
    const ctrl = new AbortController();

    setHistoryLoading(true);
    getBatteryHistory(selectedId, cycleIdx, ctrl.signal)
      .then((hi) => {
        setHistory(hi);
      })
      .catch(() => {
        /* non-blocking: skeleton stays visible */
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setHistoryLoading(false);
      });

    setPhysicsLoading(true);
    getBatteryPhysics(selectedId, cycleIdx, ctrl.signal)
      .then((ph) => {
        setPhysics(ph);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setPhysics(null);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setPhysicsLoading(false);
      });

    return () => ctrl.abort();
  }, [detailOpen, liveState, selectedId, cycleIdx]);

  const errorKeys = Object.keys(endpointErrors) as EndpointKey[];
  const hasError = errorKeys.length > 0;
  const errorMessage = errorKeys.length > 0 ? endpointErrors[errorKeys[0]] ?? null : null;

  const retryFailed = useCallback(() => {
    setRetries((prev) => {
      const next = { ...prev };
      for (const k of Object.keys(endpointErrors) as EndpointKey[]) {
        next[k] += 1;
      }
      return next;
    });
  }, [endpointErrors]);

  const exportReport = useCallback(() => {
    setReportTime(new Date().toLocaleString());
    void ensureModelPerformance().finally(() => {
      setTimeout(() => window.print(), 80);
    });
  }, [ensureModelPerformance]);

  const currentBatteryMeta = batteries.find((b) => b.battery_id === selectedId);
  const maxCycle = overview?.direct_measurements.total_valid_cycles ?? currentBatteryMeta?.valid_cycles ?? 100;

  useEffect(() => {
    if (!playing || cycleLoading) return;
    const cur = cycleIdx ?? maxCycle;
    if (cur >= maxCycle) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => {
      setCycleIdx((c) => Math.min(maxCycle, (c ?? 1) + playStep));
    }, 450);
    return () => clearTimeout(t);
  }, [playing, cycleLoading, cycleIdx, maxCycle, playStep]);

  const togglePlay = useCallback(() => {
    if (playing) {
      setPlaying(false);
      return;
    }
    const cur = cycleIdx ?? maxCycle;
    if (cur >= maxCycle) {
      setCycleIdx(1);
    }
    setPlaying(true);
  }, [playing, cycleIdx, maxCycle]);

  const handleSelectNasaCell = useCallback((id: string) => {
    setPlaying(false);
    setSelectedId(id);
    setCycleIdx(undefined);
  }, []);

  const handleCycleChange = useCallback((c: number | undefined) => {
    setPlaying(false);
    setCycleIdx(c);
  }, []);

  const handleMatrixCellClick = useCallback(
    (cellId: string) => {
      if (liveState) {
        setSelectedLiveCellId(cellId);
      } else {
        handleSelectNasaCell(cellId);
      }
      setDetailOpen(true);
    },
    [liveState, handleSelectNasaCell],
  );

  const handleSelectWeakestCell = useCallback(
    (cid: string) => {
      if (liveState && cid.startsWith("C")) {
        setSelectedLiveCellId(cid);
        setDetailOpen(true);
      } else if (pack?.pack_cell_mapping?.[cid]) {
        handleSelectNasaCell(pack.pack_cell_mapping[cid]);
        setDetailOpen(true);
      } else if (batteries.some((b) => b.battery_id === cid)) {
        handleSelectNasaCell(cid);
        setDetailOpen(true);
      }
    },
    [liveState, pack, batteries, handleSelectNasaCell],
  );

  const handleStopDaq = useCallback(async () => {
    const res = await stopDaqStream();
    setDaq(res);
  }, []);

  const handleFaultEntries = useCallback((entries: FaultLogEntry[]) => {
    setFaultLog((prev) => {
      const logged = new Set(prev.map((r) => r.id));
      const fresh = entries.filter((r) => !logged.has(r.id));
      return fresh.length ? [...fresh, ...prev].slice(0, 200) : prev;
    });
  }, []);

  const handleClearFaultLog = useCallback(() => {
    setFaultLog([]);
  }, []);

  const handleCloseDetail = useCallback(() => {
    setDetailOpen(false);
  }, []);

  const handleChatbotOpen = useCallback(() => {
    void ensureModelPerformance();
  }, [ensureModelPerformance]);

  useEffect(() => {
    if (!detailOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDetailOpen(false);
    };
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [detailOpen]);

  const activeMatrixCellId = liveState ? selectedLiveCellId : selectedId;
  const activeOverview = overview?.battery_id === selectedId ? overview : null;
  const activeHistory = history?.battery_id === selectedId ? history : null;
  const activePred = pred?.battery_id === selectedId ? pred : null;
  const activePhysics = physics?.battery_id === selectedId ? physics : null;

  return (
    <>
      <main
        className={cx(
          "mx-auto flex w-full max-w-[1680px] flex-col gap-4 px-4 py-4 sm:px-6 print:hidden transition-all duration-200",
          detailOpen && "pointer-events-none select-none blur-[3px] brightness-95",
        )}
        aria-hidden={detailOpen || undefined}
      >
        <Header maintStatus={pred?.maintenance.status ?? null} online={online} />

        {hasError ? (
          <div role="alert" className="card flex flex-wrap items-center gap-3 border-coral-line bg-coral-bg px-4 py-3 text-sm text-coral-fg">
            <WifiOff size={16} aria-hidden />
            <span className="flex-1">
              Backend request failed at <code className="font-mono text-[13px]">{API_BASE}</code>
              {errorMessage ? ` (${errorMessage})` : ""}. Automatic retries use bounded exponential backoff. Start locally with{" "}
              <code className="font-mono text-[13px]">uvicorn backend.main:app --port 8000</code> if needed.
            </span>
            <button
              type="button"
              onClick={retryFailed}
              className="flex items-center gap-1.5 rounded-[6px] border border-coral-line bg-surface px-3 py-1.5 text-[13px] font-medium text-coral-fg"
            >
              <RefreshCw size={14} aria-hidden /> Retry failed
            </button>
          </div>
        ) : null}

        {/* VIEW 1: PACK OVERVIEW */}
        <section id="section-overview" className="flex flex-col gap-3 scroll-mt-4">
          <MemoControlBar
            batteries={batteries}
            selectedId={selectedId}
            onSelectId={handleSelectNasaCell}
            cycleIdx={cycleIdx ?? null}
            maxCycle={maxCycle}
            onCycleIdx={handleCycleChange}
            playing={playing}
            onTogglePlay={togglePlay}
            playStep={playStep}
            onPlayStep={setPlayStep}
            onExport={exportReport}
          />
          <MemoBatteryOverview
            overview={activeOverview}
            pred={activePred}
            physics={activePhysics}
            pack={pack}
            daq={daq}
            onSelectWeakestCell={handleSelectWeakestCell}
          />
        </section>

        {/* VIEW 2: INTERACTIVE BATTERY CELL MATRIX (PRIMARY HUB) */}
        <section id="section-matrix" className="flex flex-col gap-3 scroll-mt-4">
          <MemoCellHealthGrid
            batteries={batteries}
            liveState={liveState}
            selectedCellId={activeMatrixCellId}
            detailOpen={detailOpen}
            onSelectCell={handleMatrixCellClick}
            onShowNasaCells={handleStopDaq}
          />
        </section>

        {/* VIEW 4: SIMULATION & EXPORTABLE FAULT LOG */}
        <section id="section-simulation" className="flex flex-col gap-3 scroll-mt-4">
          <MemoPackMatrixView
            batteries={batteries}
            selectedId={selectedId}
            onSelectId={handleSelectNasaCell}
            cycleIdx={cycleIdx}
            maxCycle={maxCycle}
            onCycleIdx={handleCycleChange}
            onPackEvaluated={setPack}
            onFaultEntries={handleFaultEntries}
            paused={detailOpen}
          />
        </section>
      </main>

      {detailOpen ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Cell details and diagnostics for ${activeMatrixCellId}`}
          onClick={handleCloseDetail}
          className="fixed inset-0 z-40 overflow-y-auto bg-ink/25 p-3 backdrop-blur-[2px] sm:p-6 print:hidden"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="mx-auto w-full max-w-[1520px]"
          >
            <MemoCellDetailDrawer
              cellId={activeMatrixCellId}
              liveState={liveState}
              overview={activeOverview}
              history={activeHistory}
              pred={activePred}
              physics={activePhysics}
              historyLoading={historyLoading}
              physicsLoading={physicsLoading}
              onClose={handleCloseDetail}
            />
          </div>
        </div>
      ) : null}

      <MemoChatbotDrawer
        overview={activeOverview}
        pred={activePred}
        physics={activePhysics}
        pack={pack}
        batteries={batteries}
        perf={perf}
        daq={daq}
        faultLog={faultLog}
        onClearFaultLog={handleClearFaultLog}
        onOpen={handleChatbotOpen}
      />
      <MemoInspectionReport overview={activeOverview} pred={activePred} perf={perf} generatedAt={reportTime} />
    </>
  );
}
