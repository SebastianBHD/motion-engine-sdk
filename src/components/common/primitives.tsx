"use client";
/** Small, dependency-free presentation primitives shared by every surface (cards, badges, rows, controls). */
import { memo, useId, type ReactNode } from "react";
import type { Tone } from "@/ui/viewModels/tone";

/** Small text button that drills into a deeper surface (e.g. diagnostics). */
export function LinkButton({ children, onClick, label }: { children: ReactNode; onClick: () => void; label?: string }) {
  return <button type="button" className="link-button" aria-label={label} onClick={onClick}>{children}</button>;
}

export function StatusBadge({ tone = "neutral", children, title }: { tone?: Tone; children: ReactNode; title?: string }) {
  return <span className={`badge tone-${tone}`} title={title}>{children}</span>;
}

export function Progress({ value, max, label, tone = "info" }: { value: number; max: number; label: string; tone?: Tone }) {
  return <div className={`progress tone-${tone}`} role="progressbar" aria-valuemin={0} aria-valuemax={max} aria-valuenow={value} aria-label={label}>
    <span style={{ width: `${Math.max(0, Math.min(1, value / max)) * 100}%` }} /><em>{label}</em>
  </div>;
}

export const MetricRow = memo(function MetricRow({ label, value, tone }: { label: string; value: ReactNode; tone?: Tone }) {
  return <div className="metric-row"><span>{label}</span><strong className={tone ? `text-${tone}` : undefined}>{value}</strong></div>;
});

export function Toggle({ label, checked, onChange, hint }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return <label className="field toggle" title={hint}>
    <input type="checkbox" checked={checked} onChange={e => onChange(e.target.checked)} />
    <span>{label}</span>
  </label>;
}

export function Slider({ label, value, min, max, step, onChange, format = v => v.toFixed(2), hint }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format?: (v: number) => string; hint?: string;
}) {
  const id = useId();
  return <div className="field slider" title={hint}>
    <span className="field-label"><label htmlFor={id}>{label}</label><output htmlFor={id}>{format(value)}</output></span>
    <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(Number(e.target.value))} />
    {hint && <small>{hint}</small>}
  </div>;
}

export function SelectField<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; options: readonly { value: T; label: string }[]; onChange: (v: T) => void;
}) {
  return <label className="field">
    <span className="field-label">{label}</span>
    <select aria-label={label} value={value} onChange={e => onChange(e.target.value as T)}>
      {options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  </label>;
}
