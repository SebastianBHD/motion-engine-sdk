import { describe, expect, it } from "vitest";
import { frameFromDirections } from "@/math/basis";
import {
  angleBetweenQuats,
  fromAxisAngle,
  fromUnitVectors,
  IDENTITY,
  invert,
  mul,
  rotate,
  rotateTowards,
  slerp,
  twistAbout,
} from "@/math/quat";
import { normalize, UNIT_X, UNIT_Y, UNIT_Z } from "@/math/vec3";
import type { Vec3 } from "@/math/types";

const expectVec = (a: Vec3, b: Vec3, digits = 6) => {
  expect(a.x).toBeCloseTo(b.x, digits);
  expect(a.y).toBeCloseTo(b.y, digits);
  expect(a.z).toBeCloseTo(b.z, digits);
};

describe("quaternions", () => {
  it("rotates +X by 90° about +Y onto −Z (right-handed)", () => {
    expectVec(rotate(fromAxisAngle(UNIT_Y, Math.PI / 2), UNIT_X), { x: 0, y: 0, z: -1 });
  });

  it("mul(a, b) applies b first, then a", () => {
    const a = fromAxisAngle(UNIT_Z, Math.PI / 2); // X → Y
    const b = fromAxisAngle(UNIT_Y, Math.PI / 2); // X → −Z
    // b first: X → −Z, then a (about Z) leaves −Z unchanged.
    expectVec(rotate(mul(a, b), UNIT_X), { x: 0, y: 0, z: -1 });
    // a first: X → Y, then b (about Y) leaves Y unchanged.
    expectVec(rotate(mul(b, a), UNIT_X), { x: 0, y: 1, z: 0 });
  });

  it("fromUnitVectors maps from onto to, including opposite vectors", () => {
    const from = normalize({ x: 1, y: 2, z: 3 })!;
    const to = normalize({ x: -2, y: 0.5, z: 1 })!;
    expectVec(rotate(fromUnitVectors(from, to), from), to);
    expectVec(rotate(fromUnitVectors(UNIT_X, { x: -1, y: 0, z: 0 }), UNIT_X), { x: -1, y: 0, z: 0 });
  });

  it("slerp hits endpoints and the midpoint angle", () => {
    const q = fromAxisAngle(UNIT_Z, 1);
    expect(angleBetweenQuats(slerp(IDENTITY, q, 0), IDENTITY)).toBeCloseTo(0);
    expect(angleBetweenQuats(slerp(IDENTITY, q, 1), q)).toBeCloseTo(0);
    expect(angleBetweenQuats(slerp(IDENTITY, q, 0.5), IDENTITY)).toBeCloseTo(0.5);
  });

  it("rotateTowards limits the step", () => {
    const q = fromAxisAngle(UNIT_X, 2);
    expect(angleBetweenQuats(IDENTITY, rotateTowards(IDENTITY, q, 0.3))).toBeCloseTo(0.3);
  });

  it("twistAbout extracts the rotation around an axis", () => {
    const twist = fromAxisAngle(UNIT_X, 0.7);
    const swing = fromAxisAngle(UNIT_Z, 0.4);
    const t = twistAbout(mul(swing, twist), UNIT_X);
    expect(angleBetweenQuats(t, twist)).toBeCloseTo(0, 5);
  });
});

describe("frameFromDirections", () => {
  it("maps the reference axes onto (primary, secondary, primary×secondary)", () => {
    // The secondary is only made orthogonal to the primary: its +Z part is removed.
    const f = frameFromDirections({ x: 0, y: 0, z: 2 }, { x: 0, y: 1, z: 0.7 })!;
    expectVec(rotate(f, UNIT_X), UNIT_Z);
    expectVec(rotate(f, UNIT_Y), UNIT_Y);
    expectVec(rotate(f, UNIT_Z), { x: -1, y: 0, z: 0 });
  });

  it("delta between two frames built with the same recipe carries one onto the other", () => {
    const rest = frameFromDirections(UNIT_X, UNIT_Z)!;
    const q = fromAxisAngle({ x: 1, y: 1, z: 0 }, 0.9);
    const target = frameFromDirections(rotate(q, UNIT_X), rotate(q, UNIT_Z))!;
    expect(angleBetweenQuats(mul(target, invert(rest)), q)).toBeCloseTo(0, 5);
  });

  it("returns null for degenerate input", () => {
    expect(frameFromDirections(UNIT_X, UNIT_X)).toBeNull();
    expect(frameFromDirections({ x: 0, y: 0, z: 0 }, UNIT_Y)).toBeNull();
  });
});
