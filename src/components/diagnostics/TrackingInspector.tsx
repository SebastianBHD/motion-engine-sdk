"use client";

import { useEffect, useState } from "react";
import { isReliableBodyJoint, KEY_BODY_JOINTS, RELIABLE_BODY_VISIBILITY } from "@/motion/observationValidity";
import type { HandObservation, MotionObservation } from "@/motion/types";
import type { MotionStore } from "@/runtime/MotionStore";
import type { TrackingDiagnostics, TrackingDiagnosticsSnapshot } from "@/runtime/TrackingDiagnostics";
import { HAND_SIDE_LOGIC_VERSION } from "@/tracking/HandSideTracker";

type Props = { store: MotionStore; diagnostics: TrackingDiagnostics };

type Snapshot = { obs: MotionObservation | null; diag: TrackingDiagnosticsSnapshot };

const f = (v: number | null | undefined, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
const yes = (b: boolean | null | undefined) => (b === null || b === undefined ? "–" : b ? "✓" : "✗");

/**
 * Developer inspection of the UNSMOOTHED observation stream (MotionObservation)
 * and tracking diagnostics. Polls at 4 Hz; never touches the puppet branch.
 */
export function TrackingInspector({ store, diagnostics }: Props) {
  const [snap, setSnap] = useState<Snapshot | null>(null);

  useEffect(() => {
    const id = setInterval(() => setSnap({ obs: store.observation, diag: diagnostics.snapshot() }), 250);
    return () => clearInterval(id);
  }, [store, diagnostics]);

  const obs = snap?.obs ?? null;
  const d = snap?.diag;
  const body = obs?.body ?? null;
  const a = obs?.handAssignment;

  return (
    <section className="inspector">
      <div className="inspector-title">Tracking inspector · MotionObservation (unsmoothed)</div>
      <div className="inspector-grid">
        <div className="inspector-card">
          <h3>Timing</h3>
          <Row k="session" v={obs?.sessionId ?? "–"} />
          <Row k="frameIndex" v={obs ? String(obs.frameIndex) : "–"} />
          <Row k="timestamp" v={obs ? `${f(obs.timestamp, 1)} ms` : "–"} />
          <Row k="processed FPS" v={f(d?.processedFps, 1)} />
          <Row k="step ms (mean)" v={`${f(d?.stepMs, 1)} (${f(d?.meanStepMs, 1)})`} />
          <Row k="pose / hand ms" v={`${f(d?.poseMs, 1)} / ${f(d?.handMs, 1)}`} />
          <Row k="capture ms" v={f(d?.captureMs, 2)} />
          <Row k="same image for pose+hands" v={yes(d?.sharedImage)} />
          <Row
            k="hand-side logic (running)"
            v={
              !d?.frames
                ? "–"
                : d.sideLogicVersion === HAND_SIDE_LOGIC_VERSION
                  ? `v${HAND_SIDE_LOGIC_VERSION} ✓`
                  : `STALE (v${d.sideLogicVersion ?? "?"}) — reload the page`
            }
          />
        </div>

        <div className="inspector-card">
          <h3>Body</h3>
          <Row k="detected" v={yes(obs ? !!body : null)} />
          <Row k={`reliable key joints (≥ ${RELIABLE_BODY_VISIBILITY})`} v={`${f((d?.bodyValidRatio ?? 0) * 100, 0)}% (avg ${f((d?.meanBodyValidRatio ?? 0) * 100, 0)}%)`} />
          <Row k="root confidence" v={f(obs?.root?.confidence)} />
          <div className="joint-table">
            {KEY_BODY_JOINTS.map((name) => {
              const j = body?.[name];
              const ok = j ? isReliableBodyJoint(j) : false;
              return (
                <span key={name} className={ok ? "joint ok" : "joint bad"} title={name}>
                  {name.replace("left", "L·").replace("right", "R·")} {j ? f(j.confidence) : "–"}
                </span>
              );
            })}
          </div>
        </div>

        <div className="inspector-card">
          <h3>Hands</h3>
          <div className="hand-count">
            {obs ? (obs.leftHand ? 1 : 0) + (obs.rightHand ? 1 : 0) : "–"}
            <span className="muted"> hands</span>
            {obs?.leftHand && <span className="chip left">L #{obs.leftHand.meta.track.trackId}</span>}
            {obs?.rightHand && <span className="chip right">R #{obs.rightHand.meta.track.trackId}</span>}
          </div>
          <Row k="provider detections" v={a ? String(a.detections) : "–"} />
          <Row k="duplicates removed (frame / session)" v={a ? `${a.duplicatesRemoved} / ${d?.assignment.duplicatesRemoved ?? 0}` : "–"} />
          <Row k="overlapping pairs kept (frame)" v={a ? String(a.overlappingKept) : "–"} />
          <Row
            k="body evidence for sides"
            v={a ? (a.body.plausible ? "used ✓" : `disabled — ${a.body.reason}`) : "–"}
          />
          <Row k="shoulder width (× height)" v={f(a?.body.shoulderWidth)} />
          <Row
            k="frames: overlap kept / body disabled"
            v={d ? `${d.assignment.framesWithOverlappingHandsKept} / ${d.assignment.framesBodyEvidenceDisabled}` : "–"}
          />
        </div>

        <HandCard title="Left hand (anatomical)" hand={obs?.leftHand ?? null} stats={d?.hands.left} />
        <HandCard title="Right hand (anatomical)" hand={obs?.rightHand ?? null} stats={d?.hands.right} />
      </div>
    </section>
  );
}

function HandCard({
  title,
  hand,
  stats,
}: {
  title: string;
  hand: HandObservation | null;
  stats: TrackingDiagnosticsSnapshot["hands"]["left"] | undefined;
}) {
  const m = hand?.meta;
  const q = m?.quality;
  return (
    <div className="inspector-card">
      <h3>{title}</h3>
      <Row k="present" v={yes(!!hand)} />
      <Row k="side / method" v={m ? `${m.side} · ${m.track.sideMethod}` : "–"} />
      <Row
        k="classifier (anatomical)"
        v={m ? (m.detection.classifierSide ? `${m.detection.classifierSide} ${f(m.detection.classifierScore)}` : "none") : "–"}
      />
      <Row k="track # / age" v={m ? `#${m.track.trackId} · ${m.track.trackAgeFrames} frames` : "–"} />
      <Row
        k="evidence cost L / R (lower wins)"
        v={m?.track.sideCost ? `${f(m.track.sideCost.left)} / ${f(m.track.sideCost.right)}` : "–"}
      />
      <Row k="valid" v={q ? (q.valid ? "✓" : `✗ ${q.issues.join(", ")}`) : "–"} />
      <Row k="geometryOk" v={yes(q?.geometryOk)} />
      <Row k="truncated (outside pts)" v={q ? `${yes(q.truncated)} (${q.outsideCount})` : "–"} />
      <Row k="image size (× height)" v={q ? `${f(q.imageSize)}${q.tooSmall ? " small" : ""}` : "–"} />
      <Row k="palm scale" v={q ? `${f(q.palmScale * 100, 1)} cm` : "–"} />
      <Row k="anchor" v={m?.anchor ?? "–"} />
      <Row k="per-landmark confidence" v={m ? (m.detection.landmarkConfidenceAvailable ? "measured" : "not provided") : "–"} />
      <Row k="presence (last 60 f)" v={stats ? `${f(stats.presentRatio * 100, 0)}%` : "–"} />
      <Row k="side switches / truncated / invalid" v={stats ? `${stats.sideSwitches} / ${stats.truncatedFrames} / ${stats.invalidGeometryFrames}` : "–"} />
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="row">
      <span className="muted">{k}</span>
      <span className="value">{v}</span>
    </div>
  );
}
