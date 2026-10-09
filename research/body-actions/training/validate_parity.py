"""Full-dataset TS ⇄ Python Preprocessing V1 parity on real NTU windows (Body Actions V1).

Reads the canonical export (<DATASET_ROOT>) and the TS digests written by research/body-actions/dataset/export-parity.ts
(every deterministic evaluation window + 2 crop plans per recording). For each window, Python Preprocessing V1 output
bytes must have the SAME CRC-32 as TypeScript's (i.e. bit-identical float32 tensors and the same usable flag).

Usage: python3 research/body-actions/training/validate_parity.py <DATASET_ROOT> <parity_digests.jsonl.gz>
"""
import gzip
import json
import sys
import time
import zlib

import numpy as np

import canonical_store as cs
import preprocessing_v1 as pp


def digest(n, pos, mask, root, root_mask):
    data = b"".join(a.astype("<f4").tobytes() for a in (pos, mask, root, root_mask)) + bytes([1 if n["usable"] else 0])
    return zlib.crc32(data)


def main(root, digests):
    store = cs.CanonicalStore(f"{root}/canonical")
    t0 = time.time()
    windows = mismatches = usable = recordings = 0
    for line in gzip.open(digests, "rt"):
        r = json.loads(line)
        rec = store.get_recording(r["name"])
        recordings += 1
        for w in r["windows"]:
            plan = [k if k >= 0 else None for k in w["plan"]]
            out = pp.normalize_body_window(*rec.window_arrays(plan))
            windows += 1
            usable += out[0]["usable"]
            if digest(*out) != w["crc"] or out[0]["usable"] != w["usable"]:
                mismatches += 1
                if mismatches <= 5:
                    print("MISMATCH", r["name"], w["kind"], w["plan"][:4])
    print(f"{recordings} recordings, {windows} windows ({usable} usable): {mismatches} mismatches "
          f"({time.time() - t0:.1f} s)")
    return mismatches == 0 and recordings == len(store.recordings)


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
