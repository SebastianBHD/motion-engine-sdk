"use client";
/** All-class probability bars in FIXED class order (no reordering → no layout shift). Top-1/top-2/accepted marked. */
import { memo } from "react";
import type { DistributionVM } from "@/ui/viewModels/distributions";

export const ProbabilityBars = memo(function ProbabilityBars({ vm, label, dense = false }: { vm: DistributionVM; label: string; dense?: boolean }) {
  return <div className={`prob-bars ${dense ? "dense" : ""} state-${vm.state}`} role="list" aria-label={label}>
    {vm.rows.map(r => <div key={r.index} role="listitem" aria-label={`${r.label} ${(100 * r.probability).toFixed(1)}%`}
      className={`prob-row ${r.rank === 1 ? "top1" : r.rank === 2 ? "top2" : ""} ${r.accepted ? "accepted" : ""}`}>
      <span className="prob-label" title={r.label}>{r.label}{r.accepted && <em className="prob-tag">accepted</em>}</span>
      <span className="prob-track"><span className="prob-fill" style={{ transform: `scaleX(${r.probability})` }} /></span>
      <span className="prob-value">{vm.state === "empty" ? "–" : `${(100 * r.probability).toFixed(1)}%`}</span>
    </div>)}
  </div>;
});
