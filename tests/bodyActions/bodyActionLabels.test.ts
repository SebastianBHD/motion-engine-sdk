import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { BODY_ACTIONS_V1_LABELS } from "@/perception/bodyActions/model/labels";

describe("Body Actions V1 label table", () => {
  it("is exactly the shipped model's output labels and class table, in order", () => {
    const meta = JSON.parse(readFileSync("assets/models/body-actions-v1/body_action_lstm_v1.metadata.json", "utf8"));
    expect([...BODY_ACTIONS_V1_LABELS]).toEqual(meta.outputLabels);
    expect(meta.classes.map((c: { name: string }) => c.name)).toEqual([...BODY_ACTIONS_V1_LABELS]);
  });
});
