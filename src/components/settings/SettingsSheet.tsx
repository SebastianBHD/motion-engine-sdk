"use client";
/**
 * CONFIGURATION — the one location of every tunable control (one control → one place). Changes go to the same
 * runtime state as before: TrackingModeStore, React visual settings, BodyActionRuntime.configure,
 * HandGestureRuntime.configure. Opening/closing the sheet never touches the camera or inference.
 */
import { TRACKING_MODES, TRACKING_MODE_LABEL, type TrackingMode } from "@/motion/trackingMode";
import { CHARACTERS } from "@/puppet/characters/characters";
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import { WINDOW_STEP_RANGE } from "@/perception/bodyActions/runtime/windowSchedule";
import { HAND_GESTURE_HZ_RANGE, type HandGestureRuntime } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { TrackingModeStore } from "@/runtime/TrackingModeStore";
import type { DecisionSettings } from "@/perception/bodyActions/model/decision";
import { useStoreSelector, useStore } from "@/ui/useStoreSelector";
import { SelectField, Slider, Toggle } from "../common/primitives";
import { Sheet } from "../common/Sheet";

export type VisualSettings = {
  mirrored: boolean; showBody: boolean; showHands: boolean; showGrid: boolean;
  smoothing: number; responsiveness: number; rootMotion: boolean; handIk: boolean; characterId: string;
};

const MODE_OPTIONS = TRACKING_MODES.map(m => ({ value: m, label: TRACKING_MODE_LABEL[m] }));
const CHARACTER_OPTIONS = CHARACTERS.map(c => ({ value: c.id, label: c.name }));

function Group({ title, children, note }: { title: string; children: React.ReactNode; note?: string }) {
  return <fieldset className="settings-group"><legend>{title}</legend>{children}{note && <p className="field-note">{note}</p>}</fieldset>;
}

function BodySettings({ body }: { body: BodyActionRuntime }) {
  const s = useStoreSelector(body.subscribe, body.getSnapshot, x => ({ settings: x.settings, windowStep: x.windowStep, hz: x.inferenceHz }));
  const set = (patch: Partial<DecisionSettings>) => body.configure(patch);
  const pctFmt = (v: number) => `${Math.round(v * 100)}%`;
  return <Group title="Body actions" note="Acceptance policy shapes only the ACCEPTED action; the raw model output is never thresholded. Cadence selects every k-th unique 15 Hz window — it never changes a window's tensor.">
    <Slider label="Enter confidence" min={s.settings.retainConfidence} max={1} step={0.01} value={s.settings.enterConfidence} format={pctFmt} onChange={v => set({ enterConfidence: v })} />
    <Slider label="Retain confidence" min={0} max={s.settings.enterConfidence} step={0.01} value={s.settings.retainConfidence} format={pctFmt} onChange={v => set({ retainConfidence: v })} />
    <Slider label="Consecutive predictions" min={1} max={10} step={1} value={s.settings.confirmationCount} format={v => String(v)} onChange={v => set({ confirmationCount: v })} />
    <Slider label="Release delay" min={0} max={2000} step={100} value={s.settings.releaseMs} format={v => `${v} ms`} onChange={v => set({ releaseMs: v })} />
    <Slider label="Cooldown" min={0} max={2000} step={100} value={s.settings.cooldownMs} format={v => `${v} ms`} onChange={v => set({ cooldownMs: v })} />
    <Slider label="Body inference cadence" min={WINDOW_STEP_RANGE[0]} max={WINDOW_STEP_RANGE[1]} step={1} value={s.windowStep}
      format={k => `every ${k === 1 ? "" : `${k}th `}window · ${(15 / k).toFixed(2)} Hz`} onChange={k => body.configure({}, 15 / k)} />
  </Group>;
}

function HandSettings({ hands }: { hands: HandGestureRuntime }) {
  const hz = useStoreSelector(hands.subscribe, hands.getSnapshot, x => x.requestedHz);
  return <Group title="Hand gestures" note="Raw model output — no smoothing, thresholds or routing.">
    <Slider label="Hand inference cadence" min={HAND_GESTURE_HZ_RANGE[0]} max={HAND_GESTURE_HZ_RANGE[1]} step={1} value={hz} format={v => `${v} Hz`} onChange={v => hands.configure(v)} />
  </Group>;
}

export function SettingsSheet({ open, onClose, settings, onSettings, trackingMode, body, hands, onResetMannequin }: {
  open: boolean; onClose: () => void; settings: VisualSettings; onSettings: (patch: Partial<VisualSettings>) => void;
  trackingMode: TrackingModeStore; body: BodyActionRuntime; hands: HandGestureRuntime; onResetMannequin: () => void;
}) {
  const mode = useStore(trackingMode);
  return <Sheet open={open} onClose={onClose} title="Settings" side="right" className="settings-sheet">
    <Group title="Tracking" note="One authoritative mode: puppet imitation, 3D camera framing and which models may run. Never restarts the camera.">
      <SelectField<TrackingMode> label="Tracking Mode" value={mode} options={MODE_OPTIONS} onChange={m => trackingMode.set(m)} />
    </Group>
    <Group title="Puppet">
      <SelectField label="Character" value={settings.characterId} options={CHARACTER_OPTIONS} onChange={v => onSettings({ characterId: v })} />
      <Slider label="Smoothing" min={0} max={1} step={0.01} value={settings.smoothing} onChange={v => onSettings({ smoothing: v })} hint="One Euro min cutoff: more = steadier at rest" />
      <Slider label="Responsiveness" min={0} max={1} step={0.01} value={settings.responsiveness} onChange={v => onSettings({ responsiveness: v })} hint="One Euro beta: more = less lag on fast moves" />
      <button type="button" onClick={onResetMannequin}>Reset mannequin</button>
    </Group>
    <Group title="Visualization">
      <div className="toggle-grid">
        <Toggle label="Mirror preview" checked={settings.mirrored} onChange={v => onSettings({ mirrored: v })} />
        <Toggle label="Body skeleton" checked={settings.showBody} onChange={v => onSettings({ showBody: v })} />
        <Toggle label="Hand landmarks" checked={settings.showHands} onChange={v => onSettings({ showHands: v })} />
        <Toggle label="3D grid" checked={settings.showGrid} onChange={v => onSettings({ showGrid: v })} />
        <Toggle label="Root motion" checked={settings.rootMotion} onChange={v => onSettings({ rootMotion: v })} />
        <Toggle label="Hand IK (contact)" checked={settings.handIk} onChange={v => onSettings({ handIk: v })} />
      </div>
    </Group>
    <BodySettings body={body} />
    <HandSettings hands={hands} />
  </Sheet>;
}
