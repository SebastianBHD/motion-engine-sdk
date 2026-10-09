"use client";
import type { ReactNode } from "react";

export type TabDef<T extends string> = { id: T; label: ReactNode; disabled?: boolean };

/** Accessible tab list; the caller owns the selected id and renders only the active panel. */
export function Tabs<T extends string>({ tabs, value, onChange, label, size = "md" }: {
  tabs: readonly TabDef<T>[]; value: T; onChange: (id: T) => void; label: string; size?: "sm" | "md";
}) {
  return <div className={`tabs tabs-${size}`} role="tablist" aria-label={label}>
    {tabs.map(t => <button key={t.id} type="button" role="tab" aria-selected={t.id === value} disabled={t.disabled}
      className={t.id === value ? "active" : ""} onClick={() => onChange(t.id)}>{t.label}</button>)}
  </div>;
}
