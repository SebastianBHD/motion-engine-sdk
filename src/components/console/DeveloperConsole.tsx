"use client";
/**
 * Developer Console (bottom drawer): structured, bounded, pausable, clearable, filterable runtime events.
 * Supersedes the old Body "Prediction History" list: Body prediction rows carry the same per-inference details
 * (top-5, decision explanation, exact model-input window). Verbose mode logs every inference.
 */
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { CONSOLE_CATEGORIES, CONSOLE_SOURCE_LABEL, CONSOLE_SOURCES, type ConsoleCategory, type ConsoleSource, type ConsoleStore } from "@/ui/console/ConsoleStore";
import { Sheet } from "../common/Sheet";
import { ConsoleRow } from "./ConsoleRow";
import { useStore } from "@/ui/useStoreSelector";

export type ConsoleFilters = { categories: Record<ConsoleCategory, boolean>; sources: Record<ConsoleSource, boolean>; text: string };
export const DEFAULT_CONSOLE_FILTERS: ConsoleFilters = {
  categories: { prediction: true, tracking: true, readiness: true, model: true, performance: false, warning: true, error: true },
  sources: { body: true, handA: true, handB: true, pair: true, tracking: true, runtime: true },
  text: "",
};

function Chips<K extends string>({ label, keys, names, value, onChange }: { label: string; keys: readonly K[]; names: (k: K) => string; value: Record<K, boolean>; onChange: (v: Record<K, boolean>) => void }) {
  return <div className="chips" role="group" aria-label={label}>
    <span className="chips-label">{label}</span>
    {keys.map(k => <button key={k} type="button" aria-pressed={value[k]} className={`chip-toggle ${value[k] ? "on" : ""}`}
      onClick={() => onChange({ ...value, [k]: !value[k] })}>{names(k)}</button>)}
  </div>;
}

export function DeveloperConsole({ open, onClose, store, filters, onFilters }: {
  open: boolean; onClose: () => void; store: ConsoleStore; filters: ConsoleFilters; onFilters: (f: ConsoleFilters) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  return <Sheet open={open} onClose={onClose} title="Developer console" side="bottom" className={`console-sheet ${expanded ? "expanded" : ""}`}
    actions={<button type="button" onClick={() => setExpanded(x => !x)} aria-pressed={expanded}>{expanded ? "Shrink" : "Expand"}</button>}>
    <ConsoleBody store={store} filters={filters} onFilters={onFilters} />
  </Sheet>;
}

function ConsoleBody({ store, filters, onFilters }: { store: ConsoleStore; filters: ConsoleFilters; onFilters: (f: ConsoleFilters) => void }) {
  const s = useStore(store);
  const [follow, setFollow] = useState(true);
  const list = useRef<HTMLDivElement | null>(null);
  const text = filters.text.trim().toLowerCase();
  const visible = useMemo(() => s.entries.filter(e => filters.categories[e.category] && filters.sources[e.source] && (!text || e.summary.toLowerCase().includes(text))),
    [s.entries, filters, text]);
  useLayoutEffect(() => { if (follow && list.current) list.current.scrollTop = list.current.scrollHeight; }, [visible, follow]);
  useEffect(() => {
    const el = list.current;
    if (!el) return;
    const onScroll = () => setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 24);
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, []);
  return <div className="console">
    <div className="console-toolbar">
      <Chips label="Types" keys={CONSOLE_CATEGORIES} names={k => k} value={filters.categories} onChange={categories => onFilters({ ...filters, categories })} />
      <Chips label="Sources" keys={CONSOLE_SOURCES} names={k => CONSOLE_SOURCE_LABEL[k].toLowerCase()} value={filters.sources} onChange={sources => onFilters({ ...filters, sources })} />
      <input type="search" className="console-search" placeholder="Filter text…" aria-label="Filter console text" value={filters.text} onChange={e => onFilters({ ...filters, text: e.target.value })} />
      <div className="console-actions">
        <label className="field toggle" title="Log every Body inference and Hand cycle instead of changes only">
          <input type="checkbox" checked={s.verbose} onChange={e => store.setVerbose(e.target.checked)} /><span>Verbose</span>
        </label>
        <button type="button" aria-pressed={s.paused} onClick={() => store.setPaused(!s.paused)}>{s.paused ? "▶ Resume" : "❚❚ Pause"}</button>
        <button type="button" onClick={() => store.clear()}>Clear</button>
        {!follow && <button type="button" onClick={() => setFollow(true)}>↓ Newest</button>}
      </div>
    </div>
    <div className="console-status" aria-live="polite">
      {visible.length} shown · {s.entries.length}/{s.capacity} kept{s.evicted ? ` · ${s.evicted} oldest dropped` : ""}
      {s.paused && <strong> · PAUSED{s.droppedWhilePaused ? ` (${s.droppedWhilePaused} events not recorded)` : ""}</strong>}
    </div>
    <div className="console-list" ref={list} role="list" aria-label="Console events">
      {visible.length ? visible.map(e => <ConsoleRow key={e.id} e={e} />) : <p className="empty-state">{s.entries.length ? "No events match the filters." : "No events yet. Start the camera — predictions, readiness and tracking changes appear here."}</p>}
    </div>
  </div>;
}
