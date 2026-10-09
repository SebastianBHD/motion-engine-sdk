/**
 * Hand Gestures V1 dataset build over a HaGRIDv2 annotation root (`<root>/{train,val,test}/<source>.json`).
 *
 *  pass 1  val + test files (ALL sources): collect every user id (authoritative splits) and build V1 rows
 *  pass 2  train files: drop missing-user records, drop records of users seen in val/test (leakage), build rows
 *  rows    production adapter (adaptHagridSample → CanonicalHand2D) + production R1
 *          (buildHandGestureStaticFeatures) → F = 92 float32; nothing geometric is computed here
 *  order   per split: classId, sourceFile, imageId, provenance, boxIndices (never filesystem order)
 *  select  all gesture rows + deterministic no_gesture sampling (noGestureSampler.ts)
 *
 * Memory: input is streamed one record at a time (jsonObjectStream.ts); retained state is the eligible
 * rows themselves (metadata + 368 B of features each), counters and user-id sets. Peak RSS is checked
 * against a ceiling.
 */
import { createHash } from "node:crypto";
import { readdirSync, statSync } from "node:fs";
import path from "node:path";
import { HAND_GESTURES_V1_CLASSES } from "@/perception/handGestures/model/contract";
import { buildHandGestureStaticFeatures, HAND_GESTURE_FEATURE_LAYOUT, HAND_GESTURE_FEATURE_SIZE } from "@/perception/handGestures/model/hand2DFeatures";
import { iterateJsonObjectEntries } from "./jsonObjectStream";
import {
  candidateCount,
  HAGRID_SPLITS,
  type HagridSplit,
  processRecord,
  PROVENANCE_CODE,
  type Provenance,
  type RejectReason,
  sourceRole,
} from "./hagridV1Policy";
import { type NoGestureCandidate, type NoGestureSamplingConfig, selectNoGesture } from "./noGestureSampler";

const F = HAND_GESTURE_FEATURE_SIZE;

export type ManifestRow = {
  row: number;
  sampleId: string;
  split: HagridSplit;
  classId: number;
  className: string;
  provenance: Provenance;
  sourceClass: string;
  sourceFile: string;
  imageId: string;
  userId: string;
  boxIndices: number[];
  landmarkSetIndices: number[];
  handCount: 1 | 2;
};

export type SplitData = {
  rows: ManifestRow[];
  /** [N × 92] float32, row-major, aligned with `rows`. */
  X: Float32Array;
  selected: number[];
};

type ClassStats = {
  candidates: number;
  removedMissingUser: number;
  removedLeakage: number;
  rejected: Partial<Record<RejectReason, number>>;
  twoHandIncomplete: number;
  eligible: number;
  eligibleByProvenance: Partial<Record<Provenance, number>>;
  eligibleUsers: Set<string>;
  handCount: { 1: number; 2: number };
};

export type BuildOptions = {
  sampling: NoGestureSamplingConfig;
  maxRssMb?: number;
  log?: (msg: string) => void;
};

export type SourceFileInfo = { file: string; bytes: number; sha256: string; records: number; role: string };

export type BuildResult = {
  splits: Record<HagridSplit, SplitData>;
  sources: SourceFileInfo[];
  report: Record<string, unknown>;
};

class GrowableF32 {
  data = new Float32Array(F * 1024);
  length = 0;
  push(v: Float32Array) {
    if ((this.length + 1) * F > this.data.length) {
      const next = new Float32Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data.set(v, this.length * F);
    this.length++;
  }
}

const newClassStats = (): ClassStats => ({
  candidates: 0,
  removedMissingUser: 0,
  removedLeakage: 0,
  rejected: {},
  twoHandIncomplete: 0,
  eligible: 0,
  eligibleByProvenance: {},
  eligibleUsers: new Set(),
  handCount: { 1: 0, 2: 0 },
});

function peakRssMb(): number {
  return process.resourceUsage().maxRSS / 1024; // maxRSS is in kilobytes
}

export function discoverHagridFiles(root: string): { split: HagridSplit; sourceClass: string; rel: string }[] {
  const out: { split: HagridSplit; sourceClass: string; rel: string }[] = [];
  for (const split of HAGRID_SPLITS) {
    const dir = path.join(root, split);
    const names = readdirSync(dir)
      .filter((n) => n.endsWith(".json") && !n.startsWith(".") && statSync(path.join(dir, n)).isFile())
      .sort();
    for (const n of names) out.push({ split, sourceClass: n.slice(0, -5), rel: `${split}/${n}` });
  }
  return out;
}

const cmp = (a: string | number, b: string | number) => (a < b ? -1 : a > b ? 1 : 0);
function rowOrder(a: ManifestRow, b: ManifestRow): number {
  return (
    a.classId - b.classId ||
    cmp(a.sourceFile, b.sourceFile) ||
    cmp(a.imageId, b.imageId) ||
    PROVENANCE_CODE[a.provenance] - PROVENANCE_CODE[b.provenance] ||
    cmp(a.boxIndices.join(","), b.boxIndices.join(","))
  );
}

export function buildHandGesturesV1(root: string, opts: BuildOptions): BuildResult {
  const log = opts.log ?? (() => {});
  const maxRss = opts.maxRssMb ?? 2048;
  const files = discoverHagridFiles(root);
  const order = [...files.filter((f) => f.split !== "train"), ...files.filter((f) => f.split === "train")];

  const classStats = Object.fromEntries(HAGRID_SPLITS.map((s) => [s, Object.fromEntries(HAND_GESTURES_V1_CLASSES.map((c) => [c.name, newClassStats()]))])) as Record<HagridSplit, Record<string, ClassStats>>;
  const excluded: Record<HagridSplit, Record<string, number>> = { train: {}, val: {}, test: {} };
  const missingUserRecords: Record<HagridSplit, Record<string, number>> = { train: {}, val: {}, test: {} };
  const leakageRecords: Record<string, number> = {};
  const leakageUsers = new Set<string>();
  const usersAll: Record<HagridSplit, Set<string>> = { train: new Set(), val: new Set(), test: new Set() };
  const usersKept: Record<HagridSplit, Set<string>> = { train: new Set(), val: new Set(), test: new Set() };
  let malformedRecords = 0;
  let foreignBoxes = 0;
  const buckets = Object.fromEntries(HAGRID_SPLITS.map((s) => [s, { rows: [] as ManifestRow[], X: new GrowableF32() }])) as Record<HagridSplit, { rows: ManifestRow[]; X: GrowableF32 }>;
  const sources: SourceFileInfo[] = [];
  let records = 0;

  for (const { split, sourceClass, rel } of order) {
    if (split === "train" && sources.every((s) => !s.file.startsWith("train/"))) {
      // all val/test files are done: the authoritative user sets are complete
      for (const u of usersAll.val) if (usersAll.test.has(u)) throw new Error(`val ∩ test user ${u}: official splits are not person-disjoint`);
    }
    const role = sourceRole(sourceClass);
    const full = path.join(root, rel);
    const hash = createHash("sha256");
    let fileRecords = 0;
    for (const [imageId, record] of iterateJsonObjectEntries(full, { onChunk: (b) => hash.update(b) })) {
      fileRecords++;
      records++;
      if (records % 20000 === 0 && peakRssMb() > maxRss) throw new Error(`peak RSS ${peakRssMb().toFixed(0)} MiB exceeds ${maxRss} MiB`);
      const uidRaw = (record as { user_id?: unknown } | null)?.user_id;
      const uid = typeof uidRaw === "string" && uidRaw.length > 0 ? uidRaw : null;
      if (uid && split !== "train") usersAll[split].add(uid);
      if (role === "excluded") {
        excluded[split][sourceClass] = (excluded[split][sourceClass] ?? 0) + 1;
        if (uid && split === "train") usersAll.train.add(uid);
        continue;
      }
      const leak = split === "train" && uid !== null && (usersAll.val.has(uid) || usersAll.test.has(uid));
      if (uid && split === "train") usersAll.train.add(uid);
      if (!uid || leak) {
        const { byClass, malformed } = candidateCount(sourceClass, record);
        if (malformed) malformedRecords++;
        for (const [cls, n] of byClass) {
          classStats[split][cls].candidates += n;
          if (!uid) classStats[split][cls].removedMissingUser += n;
          else classStats[split][cls].removedLeakage += n;
        }
        if (!uid) missingUserRecords[split][sourceClass] = (missingUserRecords[split][sourceClass] ?? 0) + 1;
        else {
          leakageRecords[sourceClass] = (leakageRecords[sourceClass] ?? 0) + 1;
          leakageUsers.add(uid);
        }
        continue;
      }
      usersKept[split].add(uid);
      const out = processRecord(sourceClass, imageId, record);
      if (out.malformed) malformedRecords++;
      foreignBoxes += out.foreignBoxes;
      for (const c of out.candidates) classStats[split][c.className].candidates++;
      for (const r of out.rejected) {
        const st = classStats[split][r.className];
        st.rejected[r.reason] = (st.rejected[r.reason] ?? 0) + 1;
        if (r.twoHandIncomplete) st.twoHandIncomplete++;
      }
      for (const e of out.eligible) {
        const { features } = buildHandGestureStaticFeatures(e.frame);
        const st = classStats[split][e.className];
        st.eligible++;
        st.eligibleByProvenance[e.provenance] = (st.eligibleByProvenance[e.provenance] ?? 0) + 1;
        st.eligibleUsers.add(uid);
        st.handCount[e.handCount]++;
        buckets[split].rows.push({
          row: -1,
          sampleId: `${split}/${sourceClass}/${imageId}/${e.boxIndices.join("+")}`,
          split,
          classId: e.classId,
          className: e.className,
          provenance: e.provenance,
          sourceClass,
          sourceFile: rel,
          imageId,
          userId: uid,
          boxIndices: e.boxIndices,
          landmarkSetIndices: e.landmarkSetIndices,
          handCount: e.handCount,
        });
        buckets[split].X.push(features);
      }
    }
    sources.push({ file: rel, bytes: statSync(full).size, sha256: hash.digest("hex"), records: fileRecords, role });
    log(`${rel}: ${fileRecords} records (${role}), peak RSS ${peakRssMb().toFixed(0)} MiB`);
  }

  // Post-filter integrity: fail loudly.
  const intersections = {
    "train&val": [...usersKept.train].filter((u) => usersAll.val.has(u)).length,
    "train&test": [...usersKept.train].filter((u) => usersAll.test.has(u)).length,
    "val&test": [...usersAll.val].filter((u) => usersAll.test.has(u)).length,
  };
  if (Object.values(intersections).some((n) => n !== 0)) throw new Error(`user intersections after filtering: ${JSON.stringify(intersections)}`);

  // Deterministic order, features permuted accordingly, then selection.
  const splits = {} as Record<HagridSplit, SplitData>;
  const selectionStats: Record<string, unknown> = {};
  for (const split of HAGRID_SPLITS) {
    const b = buckets[split];
    const idx = b.rows.map((_, i) => i).sort((i, j) => rowOrder(b.rows[i], b.rows[j]));
    const rows = idx.map((i, k) => ({ ...b.rows[i], row: k }));
    const X = new Float32Array(rows.length * F);
    idx.forEach((i, k) => X.set(b.X.data.subarray(i * F, (i + 1) * F), k * F));
    const gestureCounts = HAND_GESTURES_V1_CLASSES.filter((c) => c.id !== 0).map((c) => classStats[split][c.name].eligible);
    const ngCandidates: NoGestureCandidate[] = rows
      .filter((r) => r.classId === 0)
      .map((r) => ({ row: r.row, sampleId: r.sampleId, userId: r.userId, sourceClass: r.sourceClass, provenance: r.provenance }));
    const ng = selectNoGesture(opts.sampling, split, ngCandidates, gestureCounts);
    const selected = [...rows.filter((r) => r.classId !== 0).map((r) => r.row), ...ng.rows].sort((a, c) => a - c);
    splits[split] = { rows, X, selected };
    selectionStats[split] = { budget: ng.budget, dedicatedSelected: ng.dedicatedSelected, secondaryBudget: ng.secondaryBudget, secondarySelected: ng.secondarySelected };
  }

  const report: Record<string, unknown> = buildReport({ splits, classStats, excluded, missingUserRecords, leakageRecords, leakageUsers, usersAll, usersKept, intersections, malformedRecords, foreignBoxes, selectionStats, sampling: opts.sampling });
  const validity = report.featureValidity as Record<string, { eligible: ReturnType<typeof featureValidity> }>;
  for (const [split, v] of Object.entries(validity)) {
    const e = v.eligible;
    if (e.nan || e.inf || e.allZero || e.maskViolations) throw new Error(`invalid exported features in ${split}: ${JSON.stringify(e)}`);
  }
  return { splits, sources, report };
}

// ---------------------------------------------------------------------------------------------------- report

function featureValidity(d: SplitData, rows: readonly number[]) {
  const L = HAND_GESTURE_FEATURE_LAYOUT;
  let nan = 0;
  let inf = 0;
  let allZero = 0;
  let maskViolations = 0;
  const masks = { slotA: 0, slotB: 0, pair: 0 };
  for (const r of rows) {
    const v = d.X.subarray(r * F, (r + 1) * F);
    let zero = true;
    for (const x of v) {
      if (Number.isNaN(x)) nan++;
      else if (!Number.isFinite(x)) inf++;
      if (x !== 0) zero = false;
    }
    if (zero) allZero++;
    const a = v[L.slotA.mask];
    const b = v[L.slotB.mask];
    const p = v[L.pair.mask];
    masks.slotA += a;
    masks.slotB += b;
    masks.pair += p;
    const expected = d.rows[r].handCount === 2 ? [1, 1, 1] : [1, 0, 0];
    if (a !== expected[0] || b !== expected[1] || p !== expected[2]) maskViolations++;
  }
  return { rows: rows.length, nan, inf, allZero, maskViolations, maskSums: masks };
}

function distribution(values: number[]) {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.round(p * (s.length - 1)))];
  return { n: s.length, min: s[0], p50: q(0.5), p90: q(0.9), p99: q(0.99), max: s[s.length - 1], mean: Math.round((s.reduce((a, b) => a + b, 0) / s.length) * 1000) / 1000 };
}

function buildReport(a: {
  splits: Record<HagridSplit, SplitData>;
  classStats: Record<HagridSplit, Record<string, ClassStats>>;
  excluded: Record<HagridSplit, Record<string, number>>;
  missingUserRecords: Record<HagridSplit, Record<string, number>>;
  leakageRecords: Record<string, number>;
  leakageUsers: Set<string>;
  usersAll: Record<HagridSplit, Set<string>>;
  usersKept: Record<HagridSplit, Set<string>>;
  intersections: Record<string, number>;
  malformedRecords: number;
  foreignBoxes: number;
  selectionStats: Record<string, unknown>;
  sampling: NoGestureSamplingConfig;
}) {
  const perClass: Record<string, Record<string, unknown>> = {};
  const rejectedTotals: Record<string, Record<string, number>> = { train: {}, val: {}, test: {}, all: {} };
  for (const c of HAND_GESTURES_V1_CLASSES) {
    perClass[c.name] = { id: c.id, kind: c.kind };
    for (const split of HAGRID_SPLITS) {
      const st = a.classStats[split][c.name];
      const d = a.splits[split];
      const sel = d.selected.filter((r) => d.rows[r].classId === c.id);
      const selUsers = new Set(sel.map((r) => d.rows[r].userId));
      const selProv: Record<string, number> = {};
      for (const r of sel) selProv[d.rows[r].provenance] = (selProv[d.rows[r].provenance] ?? 0) + 1;
      const rejected = Object.values(st.rejected).reduce((x, y) => x + (y ?? 0), 0);
      perClass[c.name][split] = {
        candidates: st.candidates,
        removedMissingUser: st.removedMissingUser,
        removedLeakage: st.removedLeakage,
        rejected,
        rejectedByReason: Object.fromEntries(Object.entries(st.rejected).sort()),
        twoHandIncomplete: st.twoHandIncomplete,
        eligible: st.eligible,
        eligibleByProvenance: st.eligibleByProvenance,
        eligibleUsers: st.eligibleUsers.size,
        handCount: st.handCount,
        selected: sel.length,
        selectedByProvenance: selProv,
        selectedUsers: selUsers.size,
      };
      if (st.candidates !== st.removedMissingUser + st.removedLeakage + rejected + st.eligible) {
        throw new Error(`accounting mismatch for ${split}/${c.name}`);
      }
      for (const [reason, n] of Object.entries(st.rejected)) {
        rejectedTotals[split][reason] = (rejectedTotals[split][reason] ?? 0) + (n ?? 0);
        rejectedTotals.all[reason] = (rejectedTotals.all[reason] ?? 0) + (n ?? 0);
      }
    }
  }
  const ngDetail: Record<string, unknown> = {};
  for (const split of HAGRID_SPLITS) {
    const d = a.splits[split];
    const sel = new Set(d.selected);
    const ngRows = d.rows.filter((r) => r.classId === 0);
    const bySource = (rows: ManifestRow[]) => {
      const m: Record<string, number> = {};
      for (const r of rows) m[r.sourceClass] = (m[r.sourceClass] ?? 0) + 1;
      return Object.fromEntries(Object.entries(m).sort());
    };
    const perUser = (rows: ManifestRow[]) => {
      const m = new Map<string, number>();
      for (const r of rows) m.set(r.userId, (m.get(r.userId) ?? 0) + 1);
      return distribution([...m.values()]);
    };
    const selected = ngRows.filter((r) => sel.has(r.row));
    ngDetail[split] = {
      eligible: { dedicated: ngRows.filter((r) => r.provenance === "dedicated_no_gesture").length, secondary: ngRows.filter((r) => r.provenance === "secondary_no_gesture").length },
      selected: { dedicated: selected.filter((r) => r.provenance === "dedicated_no_gesture").length, secondary: selected.filter((r) => r.provenance === "secondary_no_gesture").length },
      eligibleBySourceClass: bySource(ngRows),
      selectedBySourceClass: bySource(selected),
      eligibleRowsPerUser: perUser(ngRows),
      selectedRowsPerUser: perUser(selected),
      sampling: a.selectionStats[split],
    };
  }
  const totals = Object.fromEntries(HAGRID_SPLITS.map((s) => [s, { eligible: a.splits[s].rows.length, selected: a.splits[s].selected.length, eligibleUsers: new Set(a.splits[s].rows.map((r) => r.userId)).size, selectedUsers: new Set(a.splits[s].selected.map((r) => a.splits[s].rows[r].userId)).size }]));
  return {
    totals,
    perClass,
    rejectedTotals: Object.fromEntries(Object.entries(rejectedTotals).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).sort())])),
    excludedRecordsBySource: Object.fromEntries(HAGRID_SPLITS.map((s) => [s, Object.fromEntries(Object.entries(a.excluded[s]).sort())])),
    missingUserRecordsBySource: Object.fromEntries(HAGRID_SPLITS.map((s) => [s, Object.fromEntries(Object.entries(a.missingUserRecords[s]).sort())])),
    leakage: { removedTrainRecordsBySource: Object.fromEntries(Object.entries(a.leakageRecords).sort()), users: [...a.leakageUsers].sort() },
    users: {
      allRecords: Object.fromEntries(HAGRID_SPLITS.map((s) => [s, a.usersAll[s].size])),
      keptRecords: Object.fromEntries(HAGRID_SPLITS.map((s) => [s, a.usersKept[s].size])),
      intersectionsAfterFiltering: a.intersections,
    },
    malformedRecords: a.malformedRecords,
    foreignBoxes: a.foreignBoxes,
    noGesture: ngDetail,
    samplingConfig: a.sampling,
    featureValidity: Object.fromEntries(HAGRID_SPLITS.map((s) => [s, { eligible: featureValidity(a.splits[s], a.splits[s].rows.map((r) => r.row)), selected: featureValidity(a.splits[s], a.splits[s].selected) }])),
  };
}
