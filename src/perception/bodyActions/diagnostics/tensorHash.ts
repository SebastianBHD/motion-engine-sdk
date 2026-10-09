/**
 * Diagnostic-only tensor fingerprint: FNV-1a (32 bit) over the little-endian float32 bytes.
 * Lets a model input be compared with a reproduction (tests) without storing the whole tensor.
 * Never used by preprocessing or inference.
 */
export function fnv1aFloat32(data: Float32Array): string {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let h = 0x811c9dc5;
  for (let i = 0; i < data.byteLength; i++) {
    h ^= view.getUint8(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}
