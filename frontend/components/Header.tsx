"use client";

import { Activity } from "lucide-react";

export function Header({
  maintStatus: _maintStatus,
  online: _online,
}: {
  maintStatus?: string | null;
  online?: boolean;
} = {}) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2.5">
      <div className="flex items-center gap-3">
        <div className="flex h-9 w-9 items-center justify-center rounded-[8px] bg-ink text-white">
          <Activity size={18} strokeWidth={2.25} aria-hidden />
        </div>
        <h1 className="text-[17px] font-semibold leading-5 tracking-[0.04em] text-ink">
          UAV BATTERY IVHM DASHBOARD
        </h1>
      </div>
    </header>
  );
}
