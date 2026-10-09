"use client";
/**
 * ADVANCED DIAGNOSTICS — investigate the low-level pipeline. Each tab mounts only while visible (the ML foundation
 * inspector even feeds its own buffer only while open), so closed tabs cost nothing.
 */
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { HandGestureRuntime } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { MotionStore } from "@/runtime/MotionStore";
import type { TrackingDiagnostics } from "@/runtime/TrackingDiagnostics";
import type { TrackingModeStore } from "@/runtime/TrackingModeStore";
import type { TrackingHealthVM } from "@/ui/viewModels/tracking";
import type { DiagnosticsTarget } from "../live/LivePredictions";
import { Sheet } from "../common/Sheet";
import { Tabs } from "../common/Tabs";
import type { BodyDiagnosticRecorder } from "@/perception/bodyActions/diagnostics/BodyDiagnosticRecorder";
import { BodyDiagnosticRecorderPanel } from "./BodyDiagnosticRecorderPanel";
import { BodyModelTab } from "./BodyModelTab";
import { HandModelTab } from "./HandModelTab";
import { MLFoundationInspector } from "./MLFoundationInspector";
import { OverviewTab } from "./OverviewTab";
import { TrackingInspector } from "./TrackingInspector";
import { useStore } from "@/ui/useStoreSelector";

const TABS: { id: DiagnosticsTarget; label: string }[] = [
  { id: "overview", label: "Overview" }, { id: "tracking", label: "Tracking" }, { id: "body", label: "Body model" },
  { id: "hands", label: "Hand model" }, { id: "foundation", label: "ML foundation" }, { id: "recorder", label: "Recorder" },
];

export function DiagnosticsSheet({ open, onClose, tab, onTab, store, trackingDiagnostics, trackingMode, body, hands, recorder, health, onCopyFrame, copyStatus }: {
  open: boolean; onClose: () => void; tab: DiagnosticsTarget; onTab: (t: DiagnosticsTarget) => void;
  store: MotionStore; trackingDiagnostics: TrackingDiagnostics; trackingMode: TrackingModeStore; body: BodyActionRuntime; hands: HandGestureRuntime; recorder: BodyDiagnosticRecorder;
  health: TrackingHealthVM | null; onCopyFrame: () => void; copyStatus: string | null;
}) {
  const mode = useStore(trackingMode);
  return <Sheet open={open} onClose={onClose} title="Advanced diagnostics" side="right" className="diagnostics-sheet">
    <Tabs label="Diagnostics sections" tabs={TABS} value={tab} onChange={onTab} />
    <div className="diagnostics-panel" role="tabpanel" aria-label={TABS.find(t => t.id === tab)!.label}>
      {tab === "overview" && <OverviewTab health={health} body={body} hands={hands} onCopyFrame={onCopyFrame} copyStatus={copyStatus} />}
      {tab === "tracking" && <TrackingInspector store={store} diagnostics={trackingDiagnostics} />}
      {tab === "body" && <BodyModelTab body={body} mode={mode} />}
      {tab === "hands" && <HandModelTab hands={hands} />}
      {tab === "foundation" && <MLFoundationInspector store={store} />}
      {tab === "recorder" && <BodyDiagnosticRecorderPanel recorder={recorder} />}
    </div>
  </Sheet>;
}
