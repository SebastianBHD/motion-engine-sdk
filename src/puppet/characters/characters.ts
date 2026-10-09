/**
 * Available puppet characters. Pure data: which asset, which rig convention,
 * and who made it. Adding a character = adding an entry here (and its file to
 * scripts/setup-assets.mjs). Nothing in tracking / motion / retargeting changes.
 */

export type RigConvention =
  /** Mixamo skeleton; `prefix` is prepended to every bone name ("mixamorig:" or ""). */
  | { kind: "mixamo"; prefix: string }
  /** VRM avatar: humanoid bones are declared inside the file. */
  | { kind: "vrm" };

export type CharacterDefinition = {
  id: string;
  name: string;
  /** Served path, prepared by scripts/setup-assets.mjs. */
  url: string;
  rig: RigConvention;
  style: string;
  credit: string;
  license: string;
};

export const CHARACTERS: CharacterDefinition[] = [
  {
    id: "xbot",
    name: "X Bot (mannequin)",
    url: "/models/characters/xbot.glb",
    rig: { kind: "mixamo", prefix: "mixamorig:" },
    style: "Neutral jointed mannequin — best for inspecting joints",
    credit: "Mixamo (Adobe), via three.js examples",
    license: "Mixamo terms: free, royalty-free use in projects; no standalone redistribution",
  },
  {
    id: "michelle",
    name: "Michelle",
    url: "/models/characters/michelle.glb",
    rig: { kind: "mixamo", prefix: "mixamorig:" },
    style: "Realistic stylized human",
    credit: "Mixamo (Adobe), via three.js examples",
    license: "Mixamo terms: free, royalty-free use in projects; no standalone redistribution",
  },
  {
    id: "readyplayerme",
    name: "Ready Player Me avatar",
    url: "/models/characters/readyplayerme.glb",
    rig: { kind: "mixamo", prefix: "" },
    style: "Semi-realistic avatar",
    credit: "Ready Player Me, via three.js examples",
    license: "© Ready Player Me — use for development/experimentation",
  },
  {
    id: "seed-san",
    name: "Seed-san (VRM)",
    url: "/models/characters/seed-san.vrm",
    rig: { kind: "vrm" },
    style: "Anime (VRM)",
    credit: "Seed-san model by VirtualCast, Inc.",
    license: "VRM Public License 1.0 — everyone, commercial use and redistribution allowed; credit required",
  },
  {
    id: "vrm-sample",
    name: "VRM sample (pixiv)",
    url: "/models/characters/vrm-sample.vrm",
    rig: { kind: "vrm" },
    style: "Anime (VRM)",
    credit: "VRM1_Constraint_Twist_Sample by pixiv Inc.",
    license: "VRM Public License 1.0 — everyone, commercial use and redistribution allowed",
  },
];

export const DEFAULT_CHARACTER_ID = "xbot";

export const characterById = (id: string): CharacterDefinition =>
  CHARACTERS.find((c) => c.id === id) ?? CHARACTERS[0];
