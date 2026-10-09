"use client";

import { useEffect, useState } from "react";
import { BODY_JOINT_INDEX, CANONICAL_BODY_JOINT_COUNT } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalSide } from "@/perception/canonical/types";
import { CanonicalObservationBuffer } from "@/perception/adapters/CanonicalObservationBuffer";
import { modelRateHz, windowDurationMs, type WindowSpec } from "@/perception/temporal/windowing";
import type { MotionStore } from "@/runtime/MotionStore";

/** Foundation-only view: 30 timesteps at stride 2 = 15 Hz, 2 s. */
const SPEC: WindowSpec = { length: 30, stride: 2 };

type HandSnap = { valid: boolean; placed: boolean; fill: number; wristFill: number; palmScale: number | null };
type Snap = {
  validJoints: number;
  originValid: boolean;
  rejected: string | null;
  translationValid: boolean;
  window: null | { usable: boolean; reason: string; fill: number; scale: number; yawDeg: number; yawEstimated: boolean; rootFill: number };
  hands: Record<CanonicalSide, HandSnap>;
};

const f = (v: number | null | undefined, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
const pct = (v: number) => `${Math.round(v * 100)}%`;
const mean = (a: Float32Array) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);

/**
 * Developer view of the ML foundation on live data: canonical validity, window
 * normalization (origin/scale/yaw/root) and hand canonicalization. No predictions.
 * Mounted only while open; feeds its own buffer from MotionStore observations.
 */
export function MLFoundationInspector({ store }: { store: MotionStore }) {
  const [snap, setSnap] = useState<Snap | null>(null);

  useEffect(() => {
    const buffer = new CanonicalObservationBuffer();
    const unsubscribe = store.subscribe((_motion, _raw, observation) => buffer.push(observation));
    const id = setInterval(() => {
      const latest = buffer.latest();
      if (!latest.body) return setSnap(null);
      const body = buffer.bodyWindow(SPEC);
      const hand = (side: CanonicalSide): HandSnap => {
        const frame = latest[side];
        const w = buffer.handWindow(side, SPEC, body);
        return {
          valid: !!frame?.valid,
          placed: !!frame?.placedInBodyFrame,
          fill: w?.fill ?? 0,
          wristFill: w ? mean(w.tensors.wristMask) : 0,
          palmScale: w && w.tensors.handMask[w.tensors.handMask.length - 1] ? w.palmScale[w.palmScale.length - 1] : null,
        };
      };
      const n = body?.normalization;
      setSnap({
        validJoints: latest.body.joints.filter((j) => j.valid).length,
        originValid: latest.body.joints[BODY_JOINT_INDEX.shoulderCenter].valid,
        rejected: latest.body.rejectedReason,
        translationValid: latest.body.translation.valid,
        window:
          body && n
            ? {
                usable: n.usable,
                reason: n.reason,
                fill: body.fill,
                scale: n.scale,
                yawDeg: (n.yawRad * 180) / Math.PI,
                yawEstimated: n.yawEstimated,
                rootFill: mean(body.tensors.rootMask),
              }
            : null,
        hands: { left: hand("left"), right: hand("right") },
      });
    }, 250);
    return () => {
      clearInterval(id);
      unsubscribe();
    };
  }, [store]);

  const w = snap?.window;
  return (
    <section className="inspector">
      <div className="inspector-title">
        ML foundation · canonical v1 · window {SPEC.length}×{SPEC.stride} ({modelRateHz(SPEC)} Hz, {windowDurationMs(SPEC)} ms) · preprocessing only
      </div>
      <div className="inspector-grid">
        <div className="inspector-card">
          <h3>Canonical body (latest)</h3>
          <Row k="valid joints" v={snap ? `${snap.validJoints} / ${CANONICAL_BODY_JOINT_COUNT}` : "–"} />
          <Row k="origin (shoulderCenter)" v={snap ? (snap.originValid ? "✓" : "✗") : "–"} />
          <Row k="rejected" v={snap ? (snap.rejected ?? "no") : "–"} />
          <Row k="root translation" v={snap ? (snap.translationValid ? "✓" : "✗ (hips not visible)") : "–"} />
        </div>
        <div className="inspector-card">
          <h3>Body window</h3>
          <Row k="status" v={!snap ? "–" : !w ? "collecting history…" : w.usable ? "usable" : `unusable — ${w.reason}`} />
          <Row k="fill (valid origin)" v={w ? pct(w.fill) : "–"} />
          <Row k="scale (shoulder width)" v={w?.usable ? `${f(w.scale * 100, 1)} cm` : "–"} />
          <Row k="yaw" v={w?.usable ? (w.yawEstimated ? `${f(w.yawDeg, 1)}°` : "undefined → 0") : "–"} />
          <Row k="root valid" v={w ? pct(w.rootFill) : "–"} />
        </div>
        {(["left", "right"] as const).map((side) => {
          const h = snap?.hands[side];
          return (
            <div className="inspector-card" key={side}>
              <h3>Canonical {side} hand (→ right-handed)</h3>
              <Row k="valid / placed in body" v={h ? `${h.valid ? "✓" : "✗"} / ${h.placed ? "✓" : "✗"}` : "–"} />
              <Row k="window hand fill" v={h ? pct(h.fill) : "–"} />
              <Row k="window wrist↔body fill" v={h ? pct(h.wristFill) : "–"} />
              <Row k="palm scale" v={h?.palmScale ? `${f(h.palmScale * 100, 1)} cm` : "–"} />
            </div>
          );
        })}
      </div>
    </section>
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
