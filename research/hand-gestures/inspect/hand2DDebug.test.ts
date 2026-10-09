import { describe, expect, it } from "vitest";
import { frameOf, imageHand } from "../../../tests/handGestures/hand2DBuilders";
import { hand2DDebugReport } from "./hand2DDebug";

describe("Hand2D debug view (inspect-hand2d)", () => {
  it("renders raw and normalized shapes and the pair block", () => {
    const report = hand2DDebugReport(frameOf(imageHand({ wrist: { x: 0.3, y: 0.5 } }), imageHand({ wrist: { x: 0.6, y: 0.5 } })));
    expect(report).toContain("slot A: wrist (0.3000, 0.5000)");
    expect(report).toContain("RAW (image space, y down)");
    expect(report).toContain("R1 LOCAL");
    expect(report).toMatch(/pair: relWrist \(\d/);
    expect(report).toMatch(/W/);
  });
});
