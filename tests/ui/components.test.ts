/**
 * Server-rendered UI surfaces fed by REAL runtime snapshots: all four model outputs visible at once, Body
 * raw vs accepted, probability views, one Tracking Mode selector, closed sheets render nothing.
 */
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { LivePredictions } from "@/components/live/LivePredictions";
import { ProbabilityPanel } from "@/components/live/ProbabilityPanel";
import { SettingsSheet } from "@/components/settings/SettingsSheet";
import { DeveloperConsole, DEFAULT_CONSOLE_FILTERS } from "@/components/console/DeveloperConsole";
import { DiagnosticsSheet } from "@/components/diagnostics/DiagnosticsSheet";
import { ConsoleStore } from "@/ui/console/ConsoleStore";
import { TrackingModeStore } from "@/runtime/TrackingModeStore";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import { BodyDiagnosticRecorder } from "@/perception/bodyActions/diagnostics/BodyDiagnosticRecorder";
import { MotionStore } from "@/runtime/MotionStore";
import { TrackingDiagnostics } from "@/runtime/TrackingDiagnostics";
import { bodyStream } from "../fixtures/bodyStream";
import { simulate } from "../bodyActions/bodySimulation";

const FULL = { flickeringLegs: false, dropoutRate: 0 } as const;
const confident = (cls: number, p: number): BodyActionBackend => ({
  initialize: async () => {}, dispose() {},
  run: async () => ({ logits: Float32Array.from({ length: 17 }, (_, i) => (i === cls ? Math.log(p) : Math.log((1 - p) / 16))), dims: [1, 17], latencyMs: 1 }),
});
/** Visible text, lower-cased: labels are upper-cased by CSS only. */
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").toLowerCase();
async function live(p = 0.92, cls = 9) {
  const r = await simulate(bodyStream({ seed: 7, durationMs: 4000, hands: true, ...FULL }), { withHands: true, backend: confident(cls, p) });
  return { body: r.runtime, hands: r.hands!, mode: r.runtime.trackingMode };
}

describe("LivePredictions (primary live state)", () => {
  it("shows Tracking, Body raw + accepted, Hand A, Hand B and Pair hypothesis simultaneously", async () => {
    const { body, hands, mode } = await live();
    const c = hands.getSnapshot().cycle!;
    const html = renderToStaticMarkup(createElement(LivePredictions, { body, hands, trackingMode: mode, health: null, onOpenDiagnostics: () => {} }));
    const t = text(html);
    for (const label of ['aria-label="Tracking"', 'aria-label="Body"', 'aria-label="HAND A"', 'aria-label="HAND B"', 'aria-label="Pair hypothesis"']) expect(html).toContain(label);
    expect(t).toContain("full body");
    expect(t).toContain("jump up");
    expect(t).toContain("accepted: jump up");
    expect(t).toContain("ready");
    for (const p of [c.handA, c.handB!, c.pair!]) expect(t).toContain(p.className.toLowerCase());
    expect(t).toContain("hypothesis");
  });
  it("raw ≠ accepted is shown explicitly; Upper Body shows Body OFF while hands stay visible", async () => {
    const { body, hands, mode } = await live(0.45, 4);
    let t = text(renderToStaticMarkup(createElement(LivePredictions, { body, hands, trackingMode: mode, health: null, onOpenDiagnostics: () => {} })));
    expect(t).toContain("clapping");
    expect(t).toContain("accepted: none");
    const upper = new TrackingModeStore("upperBody");
    t = text(renderToStaticMarkup(createElement(LivePredictions, { body, hands, trackingMode: upper, health: null, onOpenDiagnostics: () => {} })));
    expect(t).toContain("upper body");
    expect(t).toContain("off full body required");
    expect(t).toContain(hands.getSnapshot().cycle!.handA.className.toLowerCase());
  });
});

describe("ProbabilityPanel", () => {
  it("default view shows all four distributions with every class (17 rows each), top-1 marked", async () => {
    const { body, hands, mode } = await live();
    const html = renderToStaticMarkup(createElement(ProbabilityPanel, { body, hands, trackingMode: mode }));
    for (const t of ["Body probabilities", "Hand A probabilities", "Hand B probabilities", "Pair hypothesis probabilities"]) expect(html).toContain(`aria-label="${t}"`);
    expect(html.match(/class="prob-row/g)).toHaveLength(68);
    expect(html.match(/class="prob-row top1/g)!.length).toBe(4);
    expect(html).toContain('aria-selected="true"');
    expect(html).toMatch(/aria-label="jump up [^"]*" class="prob-row top1 accepted/);
  });
});

describe("sheets", () => {
  it("Settings: closed renders nothing; open has exactly ONE Tracking Mode selector and every control group", async () => {
    const { body, hands, mode } = await live();
    const props = { onClose: () => {}, settings: { mirrored: true, showBody: true, showHands: true, showGrid: true, smoothing: 0.5, responsiveness: 0.5, rootMotion: true, handIk: true, characterId: "xbot" }, onSettings: () => {}, trackingMode: mode, body, hands, onResetMannequin: () => {} };
    expect(renderToStaticMarkup(createElement(SettingsSheet, { ...props, open: false }))).toBe("");
    const html = renderToStaticMarkup(createElement(SettingsSheet, { ...props, open: true }));
    expect(html.match(/aria-label="Tracking Mode"/g)).toHaveLength(1);
    for (const g of ["Tracking", "Puppet", "Visualization", "Body actions", "Hand gestures"]) expect(html).toContain(`<legend>${g}</legend>`);
    for (const c of ["Enter confidence", "Retain confidence", "Consecutive predictions", "Release delay", "Cooldown", "Body inference cadence", "Hand inference cadence", "Smoothing", "Responsiveness"]) expect(html).toMatch(new RegExp(`<label for="[^"]+">${c}</label>`));
    expect(html).toContain('aria-label="Character"');
    for (const c of ["Mirror preview", "Body skeleton", "Hand landmarks", "3D grid", "Root motion", "Hand IK (contact)", "Reset mannequin"]) expect(html).toContain(c);
  });
  it("Console and Diagnostics: closed render nothing; open render their tools", async () => {
    const { body, hands, mode } = await live();
    const store = new ConsoleStore();
    expect(renderToStaticMarkup(createElement(DeveloperConsole, { open: false, onClose: () => {}, store, filters: DEFAULT_CONSOLE_FILTERS, onFilters: () => {} }))).toBe("");
    const c = renderToStaticMarkup(createElement(DeveloperConsole, { open: true, onClose: () => {}, store, filters: DEFAULT_CONSOLE_FILTERS, onFilters: () => {} }));
    for (const s of ["Pause", "Clear", "Verbose", 'aria-label="Types"', 'aria-label="Sources"', "No events yet"]) expect(c).toContain(s);
    const motion = new MotionStore();
    const dprops = { onClose: () => {}, tab: "overview" as const, onTab: () => {}, store: motion, trackingDiagnostics: new TrackingDiagnostics(), trackingMode: mode, body, hands, recorder: new BodyDiagnosticRecorder(body), health: null, onCopyFrame: () => {}, copyStatus: null };
    expect(renderToStaticMarkup(createElement(DiagnosticsSheet, { ...dprops, open: false }))).toBe("");
    const d = renderToStaticMarkup(createElement(DiagnosticsSheet, { ...dprops, open: true }));
    for (const t of ["Overview", "Tracking", "Body model", "Hand model", "ML foundation", "Recorder"]) expect(d).toContain(`>${t}</button>`);
    const rec = renderToStaticMarkup(createElement(DiagnosticsSheet, { ...dprops, open: true, tab: "recorder" }));
    expect(rec).toContain('aria-label="Body diagnostic recorder"');
  });
});
