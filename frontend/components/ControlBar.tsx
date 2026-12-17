"use client";

import { Pause, Play, Printer, RotateCcw } from "lucide-react";
import type { BatteryListItem } from "@/lib/types";
import { TONE_CLASSES, cx, fmt, resolveEffectiveSoh, type Tone } from "@/lib/ui";

export function ControlBar({
  batteries,
  selectedId,
  onSelectId,
  cycleIdx,
  maxCycle,
  onCycleIdx,
  playing,
  onTogglePlay,
  playStep,
  onPlayStep,
  onExport,
}: {
  batteries: BatteryListItem[];
  selectedId: string;
  onSelectId: (id: string) => void;
  cycleIdx: number | null;
  maxCycle: number;
  onCycleIdx: (c: number | undefined) => void;
  playing: boolean;
  onTogglePlay: () => void;
  playStep: number;
  onPlayStep: (s: number) => void;
  onExport: () => void;
}) {
  const currentCycle = cycleIdx ?? maxCycle;
  const activeBat = batteries.find((b) => b.battery_id === selectedId);
  const { value: activeSoh } = resolveEffectiveSoh(
    activeBat?.latest_soh_initial_pct ?? null,
    activeBat?.latest_soh_nominal_pct ?? null,
  );
  const selectTone: Tone = !activeBat
    ? "neutral"
    : activeBat.is_crashed_cohort || (activeSoh !== null && activeSoh < 75)
      ? "coral"
      : activeSoh !== null && activeSoh < 85
        ? "amber"
        : "sage";
  const toneCls = TONE_CLASSES[selectTone];

  return (
    <div className="card flex flex-wrap items-center justify-between gap-4 px-4 py-3">
      {/* Left: Prominent Colored Battery Cell Selector */}
      <div className={cx("flex flex-col gap-1.5 rounded-[10px] border px-3.5 py-2.5", toneCls.bg, toneCls.line)}>
        <label htmlFor="nasa-battery-select" className={cx("text-[13px] font-bold uppercase tracking-[0.04em]", toneCls.fg)}>
          Battery Cell · {batteries.length} Monitored
        </label>
        <select
          id="nasa-battery-select"
          value={selectedId}
          onChange={(e) => {
            onSelectId(e.target.value);
            onCycleIdx(undefined);
          }}
          className={cx(
            "h-11 rounded-[8px] border-2 bg-surface px-3.5 font-mono text-[15px] font-bold shadow-2xs outline-none transition focus:ring-2 focus:ring-ink/20 sm:text-[16px]",
            toneCls.line,
            toneCls.fg,
          )}
        >
          {batteries.map((b) => (
            <option key={b.battery_id} value={b.battery_id} className="text-ink">
              {b.battery_id} · {b.ambient_temperature}°C · Health {fmt(b.latest_soh_initial_pct, 1)}% · {b.valid_cycles} cycles
              {b.is_crashed_cohort ? " · Crash Cohort" : ""}
            </option>
          ))}
        </select>
      </div>

      {/* Right: Play, Reset, Speed, Aging Cycle & Print Report */}
      <div className="flex flex-1 flex-wrap items-center justify-end gap-3">
        <button
          type="button"
          onClick={onTogglePlay}
          disabled={maxCycle <= 1}
          aria-label={playing ? "Pause cycle replay" : "Play cycle replay"}
          className="flex h-10 shrink-0 items-center gap-1.5 rounded-[7px] border border-line bg-ink px-3.5 text-xs font-semibold text-white transition hover:opacity-90 disabled:opacity-40"
        >
          {playing ? <Pause size={13} aria-hidden /> : <Play size={13} aria-hidden />}
          {playing ? "Pause" : "Play"}
        </button>

        <button
          type="button"
          onClick={() => onCycleIdx(1)}
          disabled={maxCycle <= 1}
          title="Jump to Cycle 1"
          aria-label="Reset to Cycle 1"
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[7px] border border-line bg-surface text-ink-2 transition hover:bg-canvas disabled:opacity-40"
        >
          <RotateCcw size={14} aria-hidden />
        </button>

        <div className="flex shrink-0 rounded-[7px] border border-line bg-canvas p-0.5 text-[11.5px]">
          {[1, 5].map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => onPlayStep(s)}
              className={`rounded-[5px] px-2 py-1 font-semibold ${
                playStep === s ? "bg-surface text-ink shadow-sm" : "text-ink-mute hover:text-ink"
              }`}
              title={`Advance ${s} cycle${s > 1 ? "s" : ""} per frame`}
            >
              {s}×
            </button>
          ))}
        </div>

        <div className="min-w-[220px] max-w-[340px] flex-1">
          <div className="flex items-baseline justify-between gap-2">
            <label htmlFor="cycle-scrubber" className="eyebrow">
              Aging Cycle {playing ? "· Replaying" : ""}
            </label>
            <span className="num text-[13px] font-semibold text-ink">
              Cycle {currentCycle} <span className="text-ink-faint">/ {maxCycle}</span>
            </span>
          </div>
          <input
            id="cycle-scrubber"
            type="range"
            min={1}
            max={Math.max(1, maxCycle)}
            step={1}
            value={currentCycle}
            onChange={(e) => onCycleIdx(Number(e.target.value))}
            className="scrubber"
            style={{ ["--fill" as string]: `${maxCycle > 1 ? ((currentCycle - 1) / (maxCycle - 1)) * 100 : 100}%` }}
          />
        </div>

        <button
          type="button"
          onClick={onExport}
          className="flex h-11 shrink-0 items-center gap-2 rounded-[8px] border border-line bg-surface px-5 text-[15.5px] font-semibold text-ink transition hover:bg-canvas"
        >
          <Printer size={18} aria-hidden />
          Print Report
        </button>
      </div>
    </div>
  );
}
