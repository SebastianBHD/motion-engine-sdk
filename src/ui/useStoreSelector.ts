"use client";
/**
 * Subscribe to an external store but re-render only when the SELECTED view-model changes (structural equality).
 * Runtimes publish snapshots at up to ~30 Hz; most UI pieces only care about a small derived state.
 */
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { structurallyEqual } from "./viewModels/equality";

/** A store whose `subscribe` / `getSnapshot` are stable, bound functions (TrackingModeStore, ConsoleStore, …). */
export interface ExternalStore<S> {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => S;
}

/** Subscribe to a store's whole snapshot (for small, rarely changing snapshots such as the tracking mode). */
export function useStore<S>(store: ExternalStore<S>): S {
  return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
}

export function useStoreSelector<S, T>(
  subscribe: (listener: () => void) => () => void,
  getSnapshot: () => S,
  selector: (snapshot: S) => T,
  isEqual: (a: T, b: T) => boolean = structurallyEqual,
): T {
  const cache = useRef<{ snapshot: S; selector: (s: S) => T; value: T } | null>(null);
  const get = useCallback(() => {
    const snapshot = getSnapshot();
    const c = cache.current;
    if (c && c.snapshot === snapshot && c.selector === selector) return c.value;
    const value = selector(snapshot);
    const kept = c && isEqual(c.value, value) ? c.value : value;
    cache.current = { snapshot, selector, value: kept };
    return kept;
  }, [getSnapshot, selector, isEqual]);
  return useSyncExternalStore(subscribe, get, get);
}

/** Poll a cheap getter at a fixed low rate (for values without a store, e.g. tracker FPS meters). */
export function usePolled<T>(read: () => T, intervalMs: number, isEqual: (a: T, b: T) => boolean = structurallyEqual): T | null {
  const [value, setValue] = useState<T | null>(null);
  const readRef = useRef(read);
  useEffect(() => { readRef.current = read; });
  useEffect(() => {
    const tick = () => setValue(prev => { const next = readRef.current(); return prev !== null && isEqual(prev, next) ? prev : next; });
    tick();
    const id = setInterval(tick, intervalMs);
    return () => clearInterval(id);
  }, [intervalMs, isEqual]);
  return value;
}
