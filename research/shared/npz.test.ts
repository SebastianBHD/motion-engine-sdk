/** Deterministic .npy/.npz writer used by the Body Actions V1 canonical export (research/shared/npz.ts). */
import { readFileSync } from "node:fs";
import path from "node:path";
import { crc32, inflateRawSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { encodeNpy, encodeNpz } from "./npz";

/** Minimal ZIP reader: name → uncompressed bytes (verifies CRC-32 and sizes). */
function unzip(buf: Buffer): Map<string, Buffer> {
  const end = buf.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
  const count = buf.readUInt16LE(end + 10);
  let p = buf.readUInt32LE(end + 16);
  const out = new Map<string, Buffer>();
  for (let i = 0; i < count; i++) {
    expect(buf.readUInt32LE(p)).toBe(0x02014b50);
    const crc = buf.readUInt32LE(p + 16);
    const csize = buf.readUInt32LE(p + 20);
    const usize = buf.readUInt32LE(p + 24);
    const nlen = buf.readUInt16LE(p + 28);
    const local = buf.readUInt32LE(p + 42);
    const name = buf.subarray(p + 46, p + 46 + nlen).toString("ascii");
    const dataStart = local + 30 + buf.readUInt16LE(local + 26) + buf.readUInt16LE(local + 28);
    const data = inflateRawSync(buf.subarray(dataStart, dataStart + csize));
    expect(data.length).toBe(usize);
    expect(crc32(data)).toBe(crc);
    out.set(name, data);
    p += 46 + nlen;
  }
  return out;
}

function parseNpy(b: Buffer) {
  expect(b.subarray(0, 6).toString("latin1")).toBe("\x93NUMPY");
  expect([b[6], b[7]]).toEqual([1, 0]);
  const hlen = b.readUInt16LE(8);
  expect((10 + hlen) % 64).toBe(0);
  return { header: b.subarray(10, 10 + hlen).toString("latin1"), data: b.subarray(10 + hlen) };
}

describe("npy / npz writer", () => {
  it("writes NPY v1.0 headers aligned to 64 bytes with little-endian C-order data", () => {
    const { header, data } = parseNpy(encodeNpy({ dtype: "<f8", shape: [2, 3], data: new Float64Array([1, 2, 3, 4, 5, -0.5]) }));
    expect(header).toMatch(/^\{'descr': '<f8', 'fortran_order': False, 'shape': \(2, 3\), \} *\n$/);
    expect(Array.from(new Float64Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.length)))).toEqual([1, 2, 3, 4, 5, -0.5]);
    expect(parseNpy(encodeNpy({ dtype: "|u1", shape: [4], data: new Uint8Array([0, 1, 2, 3]) })).header).toContain("'shape': (4,)");
  });

  it("writes fixed-width unicode strings as UTF-32LE", () => {
    const { header, data } = parseNpy(encodeNpy({ dtype: "<U", shape: [2], strings: ["S001", "AB"], width: 4 }));
    expect(header).toContain("'descr': '<U4'");
    expect(data.length).toBe(2 * 4 * 4);
    expect(data.readUInt32LE(0)).toBe("S".charCodeAt(0));
    expect(data.readUInt32LE(4 * 4 + 4)).toBe("B".charCodeAt(0));
    expect(data.readUInt32LE(4 * 4 + 8)).toBe(0);
    expect(() => encodeNpy({ dtype: "<U", shape: [1], strings: ["TOO_LONG"], width: 4 })).toThrow();
  });

  it("rejects data/shape mismatches", () => {
    expect(() => encodeNpy({ dtype: "<f8", shape: [3], data: new Float64Array(2) })).toThrow();
  });

  it("npz: valid ZIP with deflate entries, exact round trip, byte-identical on re-encoding", () => {
    const entries: Parameters<typeof encodeNpz>[0] = [
      ["a", { dtype: "<f8", shape: [3], data: new Float64Array([0.1, -2, 1e-300]) }],
      ["b", { dtype: "<i8", shape: [2], data: new BigInt64Array([BigInt(0), BigInt("123456789012")]) }],
    ];
    const z1 = encodeNpz(entries);
    expect(z1.equals(encodeNpz(entries))).toBe(true);
    const files = unzip(z1);
    expect([...files.keys()]).toEqual(["a.npy", "b.npy"]);
    expect(files.get("a.npy")!.equals(encodeNpy(entries[0][1]))).toBe(true);
    expect(files.get("b.npy")!.equals(encodeNpy(entries[1][1]))).toBe(true);
  });

  it("the committed sample export shards are valid NPZ with the documented arrays", () => {
    const dir = path.join(__dirname, "../body-actions/fixtures/body-actions-v1-sample/canonical");
    const exp = JSON.parse(readFileSync(path.join(dir, "export.json"), "utf8"));
    expect(exp).toMatchObject({ format: "body-actions-v1-canonical", formatVersion: 1, dataset: { version: "1.0.0" } });
    for (const shard of exp.shards) {
      const files = unzip(readFileSync(path.join(dir, shard.file)));
      expect([...files.keys()]).toEqual([
        "recording_ids.npy", "frame_offsets.npy", "positions.npy", "joint_state.npy", "translation.npy", "translation_valid.npy", "frame_status.npy",
      ]);
      expect(parseNpy(files.get("positions.npy")!).header).toContain(`'shape': (${shard.frames}, 15, 3)`);
    }
  });
});
