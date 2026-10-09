/**
 * Developer console event store: bounded (oldest entries dropped), pausable (paused = not recording; dropped
 * events are counted), clearable. Pure observer data — nothing here can influence a runtime.
 */
import type { PredictionHistoryEntry } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { HandGesturePrediction } from "@/perception/handGestures/model/prediction";

export const CONSOLE_CATEGORIES = ["prediction", "tracking", "readiness", "model", "performance", "warning", "error"] as const;
export type ConsoleCategory = (typeof CONSOLE_CATEGORIES)[number];
export const CONSOLE_SOURCES = ["body", "handA", "handB", "pair", "tracking", "runtime"] as const;
export type ConsoleSource = (typeof CONSOLE_SOURCES)[number];
export const CONSOLE_SOURCE_LABEL: Record<ConsoleSource, string> = { body: "BODY", handA: "HAND A", handB: "HAND B", pair: "PAIR", tracking: "TRACKING", runtime: "RUNTIME" };

export type ConsoleDetails =
  | { kind: "fields"; fields: [string, string][] }
  | { kind: "bodyPrediction"; entry: PredictionHistoryEntry }
  | { kind: "handPrediction"; prediction: HandGesturePrediction; fields: [string, string][] };

export type ConsoleEntry = {
  id: number;
  /** Wall-clock time (ms since epoch) for display. */
  time: number;
  category: ConsoleCategory;
  source: ConsoleSource;
  summary: string;
  details?: ConsoleDetails;
};

export type ConsoleSnapshot = {
  entries: readonly ConsoleEntry[];
  paused: boolean;
  /** Events not recorded while paused. */
  droppedWhilePaused: number;
  /** Entries evicted by the capacity bound since the last clear. */
  evicted: number;
  /** Logging policy: every inference (true) or only meaningful changes (false). */
  verbose: boolean;
  capacity: number;
};

export const CONSOLE_CAPACITY = 1000;

export class ConsoleStore {
  private snapshot: ConsoleSnapshot;
  private listeners = new Set<() => void>();
  private nextId = 1;
  constructor(capacity = CONSOLE_CAPACITY, private readonly clock: () => number = () => Date.now()) {
    this.snapshot = { entries: [], paused: false, droppedWhilePaused: 0, evicted: 0, verbose: false, capacity };
  }
  getSnapshot = (): ConsoleSnapshot => this.snapshot;
  subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private set(patch: Partial<ConsoleSnapshot>) {
    this.snapshot = { ...this.snapshot, ...patch };
    this.listeners.forEach(l => l());
  }
  get verbose() { return this.snapshot.verbose; }
  append(e: Omit<ConsoleEntry, "id" | "time">): void {
    const s = this.snapshot;
    if (s.paused) { this.set({ droppedWhilePaused: s.droppedWhilePaused + 1 }); return; }
    const entry: ConsoleEntry = { ...e, id: this.nextId++, time: this.clock() };
    const over = s.entries.length + 1 - s.capacity;
    this.set({ entries: over > 0 ? [...s.entries.slice(over), entry] : [...s.entries, entry], evicted: s.evicted + Math.max(0, over) });
  }
  clear(): void { this.set({ entries: [], droppedWhilePaused: 0, evicted: 0 }); }
  setPaused(paused: boolean): void { if (paused !== this.snapshot.paused) this.set({ paused }); }
  setVerbose(verbose: boolean): void { if (verbose !== this.snapshot.verbose) this.set({ verbose }); }
}
