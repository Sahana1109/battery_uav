"use client";

import type { BatteryListItem, DaqHealthState } from "@/lib/types";
import { TONE_CLASSES, cx, resolveEffectiveSoh, type Tone } from "@/lib/ui";
import { Card, Dot } from "./primitives";

export function classifyCellHealth(b: BatteryListItem): { tone: Tone; label: "Safe" | "Medium" | "Unsafe" } {
  if (b.is_crashed_cohort) {
    return { tone: "coral", label: "Unsafe" };
  }
  const { value: soh } = resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct);
  if (soh === null || soh === undefined) {
    return { tone: "neutral", label: "Medium" };
  }
  if (soh >= 85) {
    return { tone: "sage", label: "Safe" };
  }
  if (soh >= 75) {
    return { tone: "amber", label: "Medium" };
  }
  return { tone: "coral", label: "Unsafe" };
}

export interface MatrixCellItem {
  id: string;
  tier: "Green" | "Amber" | "Red";
  tone: Tone;
  statusLabel: string;
}

export function CellHealthGrid({
  batteries,
  liveState,
  selectedCellId,
  detailOpen,
  onSelectCell,
  onShowNasaCells,
}: {
  batteries: BatteryListItem[];
  liveState?: DaqHealthState | null;
  selectedCellId: string;
  detailOpen: boolean;
  onSelectCell: (id: string) => void;
  onShowNasaCells?: () => void;
}) {
  // Use live/replay pack cells when a DAQ stream is active; otherwise show all 34 monitored NASA cells
  const items: MatrixCellItem[] = liveState
    ? liveState.cells.map((c) => ({
        id: c.cell_id,
        tier: c.status === "red" ? "Red" : c.status === "amber" ? "Amber" : "Green",
        tone: c.status === "red" ? "coral" : c.status === "amber" ? "amber" : "sage",
        statusLabel: c.status === "red" ? "Critical" : c.status === "amber" ? "Warning" : "Safe",
      }))
    : batteries.map((b) => {
        const cls = classifyCellHealth(b);
        return {
          id: b.battery_id,
          tier: cls.label === "Unsafe" ? "Red" : cls.label === "Medium" ? "Amber" : "Green",
          tone: cls.tone,
          statusLabel: cls.label === "Unsafe" ? "Critical" : cls.label === "Medium" ? "Warning" : "Safe",
        };
      });

  if (!items.length) {
    return <div className="card h-[180px] animate-pulseDot" aria-hidden />;
  }

  const grouped: Record<"Green" | "Amber" | "Red", MatrixCellItem[]> = {
    Green: [],
    Amber: [],
    Red: [],
  };
  for (const item of items) {
    grouped[item.tier].push(item);
  }

  const TIERS: {
    key: "Green" | "Amber" | "Red";
    title: string;
    countLabel: string;
    subtitle: string;
    tone: Tone;
  }[] = [
    { key: "Green", title: "Green · Good / Safe", countLabel: "Good", subtitle: "Normal operating limits", tone: "sage" },
    { key: "Amber", title: "Amber · Average / Warning", countLabel: "Average", subtitle: "Monitor or derate power", tone: "amber" },
    { key: "Red", title: "Red · Bad / Critical", countLabel: "Bad", subtitle: "Immediate action required", tone: "coral" },
  ];

  return (
    <Card>
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
        <div>
          <h2 className="text-[20px] font-bold uppercase tracking-[0.03em] text-ink">
            Interactive Battery Cell Matrix · {items.length} {liveState ? "Series Pack Cells" : "Cells"}
          </h2>
          <p className="mt-0.5 text-[14px] font-medium text-ink-mute">Click cell</p>
        </div>
        {liveState && onShowNasaCells ? (
          <button
            type="button"
            onClick={onShowNasaCells}
            className="rounded-[7px] border border-line bg-canvas px-3 py-1.5 text-xs font-semibold text-ink hover:bg-surface"
          >
            Show 34 NASA Cells
          </button>
        ) : null}
      </header>
      <div className="grid grid-cols-1 gap-4 p-4 lg:grid-cols-3">
        {TIERS.map(({ key, title, countLabel, subtitle, tone }) => {
          const cells = grouped[key];
          const cls = TONE_CLASSES[tone];
          return (
            <div key={key} className={cx("flex flex-col rounded-[12px] border p-4 shadow-xs", cls.bg, cls.line)}>
              <div className="mb-3.5 flex items-center justify-between gap-3 border-b border-black/5 pb-3">
                <div>
                  <div className={cx("inline-flex items-center gap-2 text-[17px] font-bold leading-tight", cls.fg)}>
                    <span aria-hidden className={cx("inline-block h-2.5 w-2.5 rounded-full", cls.solid)} />
                    {title}
                  </div>
                  <p className="mt-1 text-[13.5px] font-medium text-ink-2">{subtitle}</p>
                </div>
                <div className={cx("flex flex-col items-center justify-center rounded-[10px] border bg-surface px-3.5 py-1.5 shadow-2xs", cls.line)}>
                  <span className={cx("num text-[30px] font-extrabold leading-none", cls.fg)}>
                    {cells.length}
                  </span>
                  <span className={cx("mt-0.5 text-[11px] font-bold uppercase tracking-[0.05em]", cls.fg)}>
                    {countLabel}
                  </span>
                </div>
              </div>

              {cells.length === 0 ? (
                <p className="py-3 text-[15px] font-medium text-ink-mute">No cells in this category.</p>
              ) : (
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-4">
                  {cells.map((cell) => {
                    const isSelected = detailOpen && cell.id === selectedCellId;
                    return (
                      <button
                        key={cell.id}
                        type="button"
                        onClick={() => onSelectCell(cell.id)}
                        aria-pressed={isSelected}
                        className={cx(
                          "inline-flex items-center justify-center gap-2 rounded-[8px] border bg-surface px-2.5 py-2.5 text-[15px] font-bold text-ink transition hover:-translate-y-[1px] hover:shadow-sm",
                          cls.line,
                          isSelected ? "ring-2 ring-ink ring-offset-1 shadow-sm" : "hover:bg-canvas",
                        )}
                      >
                        <Dot tone={tone} />
                        <span className="num">{cell.id}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </Card>
  );
}
