import { ACTION_DIAGNOSTIC_JOINT_GROUPS, MODEL_INPUT_JOINT_GROUPS, type BodyWindowDiagnostics, type JointWindowDiagnostics } from "@/perception/bodyActions/model/windowDiagnostics";
import { SOURCE_DIAGNOSTIC_JOINTS, type BodySourceDiagnostics } from "@/perception/bodyActions/runtime/sourceDiagnostics";

const label = (name: string) => name.replace(/([A-Z])/g, " $1").replace(/^./, c => c.toUpperCase());
function Validity({ count, total }: { count: number; total: number }) {
  const status = count === total ? "all valid" : count === 0 ? "all missing" : "partially valid";
  return <span className={`input-validity ${count === total ? "complete" : count === 0 ? "missing" : "partial"}`}>
    {count}/{total} <span aria-label={status}>{count === total ? "✓" : count === 0 ? "✕" : "⚠"}</span>
  </span>;
}
function JointTable({ title, rows, total }: { title: string; rows: { name: string; values: JointWindowDiagnostics }[]; total: number }) {
  return <table className="model-input-table" aria-label={title}>
    <caption>{title}</caption>
    <thead><tr><th scope="col">Joint</th><th scope="col">Valid</th><th scope="col">Motion (SW)</th><th scope="col">Pairs</th></tr></thead>
    <tbody>{rows.map(({ name, values }) => <tr key={name}>
      <th scope="row">{label(name)}</th>
      <td><Validity count={values.validTimesteps} total={total} /></td>
      <td>{values.movement === null ? <span title="No consecutive valid pairs">—</span> : values.movement.toFixed(3)}</td>
      <td>{values.adjacentValidPairs}/{Math.max(0, total - 1)}</td>
    </tr>)}</tbody>
  </table>;
}
export function ModelInputDiagnostics({ input, source }: { input: BodyWindowDiagnostics; source: BodySourceDiagnostics | null }) {
  const rows = (joints: readonly (keyof BodyWindowDiagnostics["joints"])[]) => joints.map(name => ({ name, values: input.joints[name] }));
  return <section className="model-input-diagnostics" aria-label="Tracking / Model Input">
    <h3>Tracking / Model Input</h3>
    <p>Exact model window: {(input.startMs / 1000).toFixed(2)}–{(input.endMs / 1000).toFixed(2)}s · {input.timestepCount} timesteps.<br />
      Valid means model mask = 1, not necessarily visible or inside the camera image. ✓ all valid · ⚠ some missing · ✕ all missing. Indicators are diagnostic only.</p>
    <div className="model-input-groups">
      {MODEL_INPUT_JOINT_GROUPS.map(group => <JointTable key={group.label} title={group.label} rows={rows(group.joints)} total={input.timestepCount} />)}
      <JointTable title="Root" rows={[{ name: "root", values: input.root }]} total={input.timestepCount} />
    </div>
    <p className="muted">Motion = accumulated 3D displacement across adjacent valid timesteps, before training standardization. SW = this window’s shoulder width ({input.shoulderWidthMeters.toFixed(3)} m).
      Joint motion is relative to the shoulder center; root motion is separate. Gaps are excluded; Pairs shows coverage. — means no valid pair, not zero motion. Motion can reflect movement or tracking jitter.</p>
    <h3>Action-related diagnostic groups</h3>
    <p className="muted">Body joints only; the model does not consume the 21 hand/finger landmarks. These groups do not affect recognition.</p>
    <div className="model-input-groups">
      {ACTION_DIAGNOSTIC_JOINT_GROUPS.map(group => <JointTable key={group.label} title={group.label} rows={rows(group.joints)} total={input.timestepCount} />)}
    </div>
    <h3>Latest source image positions at inference submission</h3>
    {source ? <>
      <p className="muted">Source time: {(source.timestampMs / 1000).toFixed(2)}s. Inside = estimated x and y within [0,1]. This is one source frame, not 30-timestep coverage or proof of visibility. Confidence is the source body-landmark value.</p>
      <table className="model-input-table" aria-label="Source image bounds">
        <thead><tr><th scope="col">Joint</th><th scope="col">Image bounds</th><th scope="col">Confidence</th></tr></thead>
        <tbody>{SOURCE_DIAGNOSTIC_JOINTS.map(name => {
          const value = source.joints[name];
          return <tr key={name}><th scope="row">{label(name)}</th><td>{value.inFrame === null ? "Unavailable" : value.inFrame ? "Inside" : "Outside"}</td><td>{value.confidence === null ? "—" : `${(value.confidence * 100).toFixed(1)}%`}</td></tr>;
        })}</tbody>
      </table>
    </> : <p className="muted">Source image coordinates unavailable for this inference.</p>}
  </section>;
}
