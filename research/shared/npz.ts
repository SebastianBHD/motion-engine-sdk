/**
 * Minimal, deterministic NumPy .npy / .npz writer (dev tooling; no dependencies).
 * .npy = format version 1.0 (header padded to 64 bytes, little-endian data, C order).
 * .npz = ZIP of .npy entries, DEFLATE, fixed DOS timestamp (1980-01-01) and entry order → byte-identical
 * output for identical input. Readable with numpy.load(path) (allow_pickle not needed).
 */
import { crc32, deflateRawSync } from "node:zlib";

export type NpyArray =
  | { dtype: "<f8"; shape: number[]; data: Float64Array }
  | { dtype: "<f4"; shape: number[]; data: Float32Array }
  | { dtype: "<i8"; shape: number[]; data: BigInt64Array }
  | { dtype: "|u1"; shape: number[]; data: Uint8Array }
  | { dtype: "<U"; shape: [number]; strings: string[]; width: number };

export function encodeNpy(a: NpyArray): Buffer {
  const shape = a.shape.length === 1 ? `(${a.shape[0]},)` : `(${a.shape.join(", ")})`;
  const descr = a.dtype === "<U" ? `<U${a.width}` : a.dtype;
  let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${shape}, }`;
  const total = 10 + header.length + 1;
  header += " ".repeat((64 - (total % 64)) % 64) + "\n";
  const pre = Buffer.alloc(10);
  pre.write("\x93NUMPY", 0, "latin1");
  pre[6] = 1;
  pre[7] = 0;
  pre.writeUInt16LE(header.length, 8);
  let body: Buffer;
  if (a.dtype === "<U") {
    body = Buffer.alloc(a.strings.length * a.width * 4);
    a.strings.forEach((s, i) => {
      if (s.length > a.width || /[^\x20-\x7e]/.test(s)) throw new Error(`npy <U${a.width}: bad string ${s}`);
      for (let k = 0; k < s.length; k++) body.writeUInt32LE(s.charCodeAt(k), (i * a.width + k) * 4);
    });
  } else {
    const n = a.shape.reduce((x, y) => x * y, 1);
    if (a.data.length !== n) throw new Error(`npy: data length ${a.data.length} ≠ shape ${shape}`);
    body = Buffer.from(a.data.buffer, a.data.byteOffset, a.data.byteLength); // host is little-endian (checked below)
  }
  return Buffer.concat([pre, Buffer.from(header, "latin1"), body]);
}

if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) throw new Error("npz writer requires a little-endian host");

/** ZIP (PKWARE APPNOTE) with DEFLATE entries; no zip64 (each entry and the archive must stay < 4 GiB). */
export function encodeNpz(entries: [string, NpyArray][], level = 6): Buffer {
  const DOS_TIME = 0;
  const DOS_DATE = (0 << 9) | (1 << 5) | 1; // 1980-01-01
  const locals: Buffer[] = [];
  const centrals: Buffer[] = [];
  let offset = 0;
  for (const [name, arr] of entries) {
    const file = `${name}.npy`;
    const raw = encodeNpy(arr);
    const comp = deflateRawSync(raw, { level });
    const crc = crc32(raw);
    if (raw.length >= 0xffffffff || offset >= 0xffffffff) throw new Error("npz: entry too large for non-zip64 archive");
    const nameBuf = Buffer.from(file, "ascii");
    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0);
    lh.writeUInt16LE(20, 4);
    lh.writeUInt16LE(0, 6);
    lh.writeUInt16LE(8, 8);
    lh.writeUInt16LE(DOS_TIME, 10);
    lh.writeUInt16LE(DOS_DATE, 12);
    lh.writeUInt32LE(crc, 14);
    lh.writeUInt32LE(comp.length, 18);
    lh.writeUInt32LE(raw.length, 22);
    lh.writeUInt16LE(nameBuf.length, 26);
    lh.writeUInt16LE(0, 28);
    const ch = Buffer.alloc(46);
    ch.writeUInt32LE(0x02014b50, 0);
    ch.writeUInt16LE(20, 4);
    ch.writeUInt16LE(20, 6);
    ch.writeUInt16LE(0, 8);
    ch.writeUInt16LE(8, 10);
    ch.writeUInt16LE(DOS_TIME, 12);
    ch.writeUInt16LE(DOS_DATE, 14);
    ch.writeUInt32LE(crc, 16);
    ch.writeUInt32LE(comp.length, 20);
    ch.writeUInt32LE(raw.length, 24);
    ch.writeUInt16LE(nameBuf.length, 28);
    ch.writeUInt32LE(offset, 42);
    locals.push(lh, nameBuf, comp);
    centrals.push(ch, nameBuf);
    offset += lh.length + nameBuf.length + comp.length;
  }
  const cd = Buffer.concat(centrals);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(cd.length, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, cd, end]);
}
