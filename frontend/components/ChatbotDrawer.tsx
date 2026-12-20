"use client";

import { useEffect, useRef, useState } from "react";
import { Bot, Download, Send, Trash2, X } from "lucide-react";
import { answerBatteryQuestion } from "@/lib/chatbotEngine";
import type {
  BatteryListItem,
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  DaqStatusResponse,
  ModelPerformanceResponse,
  PackEvaluateResponse,
  PredictionResponse,
} from "@/lib/types";
import type { FaultLogEntry } from "./PackMatrixView";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
}

const QUICK_PROMPTS = [
  { id: "summary", label: "Overall Summary" },
  { id: "health", label: "Health & Useful Life" },
  { id: "shap", label: "Why This Forecast?" },
  { id: "action", label: "What Can Be Done?" },
  { id: "readiness", label: "Safe to Fly?" },
] as const;

export function ChatbotDrawer({
  overview,
  pred,
  physics,
  pack,
  batteries = [],
  perf = null,
  daq = null,
  faultLog = [],
  onClearFaultLog,
  onOpen,
}: {
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
  physics: BatteryPhysicsResponse | null;
  pack: PackEvaluateResponse | null;
  batteries?: BatteryListItem[];
  perf?: ModelPerformanceResponse | null;
  daq?: DaqStatusResponse | null;
  faultLog?: FaultLogEntry[];
  onClearFaultLog?: () => void;
  onOpen?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const exportLog = (format: "csv" | "json") => {
    const payload =
      format === "json"
        ? JSON.stringify(
            {
              exported_at: new Date().toISOString(),
              pack_cell_mapping: pack?.pack_cell_mapping ?? {},
              events: faultLog,
            },
            null,
            2,
          )
        : [
            "timestamp,mode,elapsed_s,scenario,severity,code,detail",
            ...faultLog.map(
              (r) =>
                `"${r.timestamp}","${r.mode}",${r.t_s ?? ""},"${r.fault_scenario}","${r.severity}","${r.code}","${r.detail.replace(/"/g, '""')}"`,
            ),
          ].join("\n");

    const blob = new Blob([payload], { type: format === "json" ? "application/json" : "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `uav_ivhm_fault_log_${overview?.battery_id ?? "pack"}.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, open]);

  const sendQuery = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const reply = answerBatteryQuestion(trimmed, {
      overview,
      pred,
      physics,
      pack,
      batteries,
      perf,
      daq,
      faultLogCount: faultLog.length,
    });
    setMessages((prev) => [
      ...prev,
      { id: `${Date.now()}-u`, role: "user", text: trimmed },
      { id: `${Date.now()}-a`, role: "assistant", text: reply },
    ]);
    setInput("");
  };

  return (
    <div className="fixed bottom-5 right-5 z-40 flex flex-col items-end gap-2 print:hidden">
      {open ? (
        <div
          role="dialog"
          aria-label="UAV Battery Dashboard Assistant"
          className="flex w-[440px] max-w-[94vw] flex-col overflow-hidden rounded-[14px] border-2 border-ink/20 bg-surface shadow-2xl"
        >
          <div className="flex items-center justify-between bg-ink px-4 py-3 text-white">
            <div className="flex items-center gap-2.5">
              <Bot size={20} aria-hidden />
              <div>
                <div className="text-[15.5px] font-bold leading-tight">UAV Battery Assistant</div>
                <div className="mt-0.5 text-[12.5px] font-medium text-white/85">
                  Cell {overview?.battery_id ?? "—"} · Dashboard Data Only
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close assistant"
              className="rounded-[6px] p-1.5 hover:bg-white/15"
            >
              <X size={18} aria-hidden />
            </button>
          </div>

          <div ref={scrollRef} className="max-h-[320px] space-y-2.5 overflow-y-auto bg-canvas/60 p-3.5 text-[14px]">
            <div className="rounded-[9px] border border-line bg-surface p-3 text-[13.5px] font-medium leading-relaxed text-ink">
              Ask about <b className="font-extrabold text-ink">{overview?.battery_id ?? "the selected cell"}</b> in simple words: overall summary, battery health, flights left, why the forecast looks this way, what to do next, or whether it is safe to fly.
            </div>
            {messages.map((m) => (
              <div
                key={m.id}
                className={
                  m.role === "user"
                    ? "ml-8 rounded-[9px] bg-ink px-3.5 py-2.5 text-[13.5px] font-semibold text-white"
                    : "mr-4 whitespace-pre-line rounded-[9px] border border-line bg-surface px-3.5 py-2.5 text-[13.5px] font-medium leading-relaxed text-ink"
                }
              >
                {m.text}
              </div>
            ))}
          </div>

          <div className="space-y-2.5 border-t border-line bg-surface p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-line bg-canvas/75 px-3 py-2">
              <span className="text-[13px] font-bold text-ink">Fault Log</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={faultLog.length === 0}
                  onClick={() => exportLog("csv")}
                  className="flex items-center gap-1.5 rounded-[6px] border border-line bg-surface px-2.5 py-1.5 text-[12.5px] font-bold text-ink hover:bg-canvas disabled:opacity-40"
                  title={`Export ${faultLog.length} logged fault events as CSV`}
                >
                  <Download size={14} aria-hidden /> CSV · {faultLog.length}
                </button>
                <button
                  type="button"
                  disabled={faultLog.length === 0}
                  onClick={() => exportLog("json")}
                  className="flex items-center gap-1.5 rounded-[6px] border border-line bg-surface px-2.5 py-1.5 text-[12.5px] font-bold text-ink hover:bg-canvas disabled:opacity-40"
                  title={`Export ${faultLog.length} logged fault events as JSON`}
                >
                  <Download size={14} aria-hidden /> JSON
                </button>
                <button
                  type="button"
                  disabled={faultLog.length === 0}
                  onClick={() => onClearFaultLog?.()}
                  className="flex items-center gap-1 rounded-[6px] border border-line bg-surface px-2 py-1.5 text-[12.5px] text-ink-2 hover:bg-canvas disabled:opacity-40"
                  title="Clear fault log"
                  aria-label="Clear fault log"
                >
                  <Trash2 size={14} aria-hidden />
                </button>
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {QUICK_PROMPTS.map((qp) => (
                <button
                  key={qp.id}
                  type="button"
                  onClick={() => sendQuery(qp.label)}
                  className="rounded-full border border-sky-fg/25 bg-sky-bg/45 px-3 py-1.5 text-[12.5px] font-bold text-sky-fg transition hover:bg-sky-bg"
                >
                  {qp.label}
                </button>
              ))}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendQuery(input);
              }}
              className="flex items-center gap-2"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about this battery or pack..."
                className="h-10 flex-1 rounded-[8px] border border-line bg-canvas px-3 text-[14px] font-medium text-ink outline-none focus:border-ink"
              />
              <button
                type="submit"
                aria-label="Send question"
                className="flex h-10 w-10 items-center justify-center rounded-[8px] bg-ink text-white hover:opacity-90"
              >
                <Send size={16} aria-hidden />
              </button>
            </form>
          </div>
        </div>
      ) : null}

      <button
        type="button"
        onClick={() => {
          setOpen((v) => {
            const next = !v;
            if (next) onOpen?.();
            return next;
          });
        }}
        aria-expanded={open}
        className="flex items-center gap-2.5 rounded-full bg-ink px-5 py-3 text-[14px] font-bold text-white shadow-xl transition hover:opacity-95"
      >
        <Bot size={18} aria-hidden />
        Battery Summary &amp; Readiness Bot
      </button>
    </div>
  );
}
