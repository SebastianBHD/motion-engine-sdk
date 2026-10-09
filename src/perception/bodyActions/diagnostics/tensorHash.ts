/**
 * Diagnostic-only tensor fingerprint: FNV-1a (32 bit) over the little-endian float32 bytes.
 * Identical in Python (`research/body-actions/training/body_recording.py::fnv1a_float32`), so a recorded
 * model input can be checked against an offline reproduction without storing the whole tensor.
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
