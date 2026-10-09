"use client";
/** Full per-joint Body readiness (the compact summary lives in the Body card). */
import type { CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { ActionSnapshot } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import { BODY_REGIONS, jointLabel, type JointPresence } from "@/perception/bodyActions/runtime/bodyReadiness";
import type { ReadinessVM } from "@/ui/viewModels/body";
import { StatusBadge } from "../common/primitives";

const MARK: Record<JointPresence, string> = { visible: "✓", temporarily_missing: "~", missing: "✗" };

export function ReadinessDetail({ s, vm }: { s: ActionSnapshot; vm: ReadinessVM }) {
  const r = s.readiness;
  const outside = (j: CanonicalBodyJoint) => (s.bodySource?.joints as Record<string, { inFrame: boolean | null }> | undefined)?.[j]?.inFrame === false;
  if (!vm.applies) return <p className="muted">Body Actions V1 requires Full Body — readiness is not evaluated in this tracking mode. Tracking itself may be fine.</p>;
  return <div className="readiness-detail" aria-label="Body readiness">
    <p><StatusBadge tone={vm.tone}>{vm.label}</StatusBadge> {vm.detail} {vm.progress && <span className="muted">· {vm.progress.label}</span>}</p>
    {vm.guidance && <p className="readiness-guidance">{vm.guidance}</p>}
    <table className="readiness-grid" aria-label="Required joints"><tbody>
      {BODY_REGIONS.map(({ region, joints }) => <tr key={region}>
        <th scope="row">{region}</th>
        <td>{region === "root"
          ? <span className={`presence-${r.root}`} title={`root translation: ${r.root}`}>{MARK[r.root]}</span>
          : joints.map(j => <span key={j} className={`presence-${r.joints[j]}`} title={`${jointLabel(j)}: ${r.joints[j].replace("_", " ")}${outside(j) ? " (outside image)" : ""}`}>{MARK[r.joints[j]]}</span>)}</td>
      </tr>)}
    </tbody></table>
    <p className="muted">Missing now: {r.missingJoints.length ? r.missingJoints.map(j => `${jointLabel(j)}${outside(j) ? " (outside image)" : ""}`).join(", ") : "none"}{r.rootValid ? "" : " · root invalid"}.
      ✓ visible · ~ missing &lt; {r.exitMs} ms · ✗ missing. READY after {r.enterMs} ms of complete frames; lost after {r.exitMs} ms incomplete.
      Inference additionally needs a clean window: every joint and the root valid in all 30 timesteps (1.93 s).</p>
  </div>;
}
