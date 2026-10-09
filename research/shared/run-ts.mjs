// Run a TypeScript NTU tooling script (with the "@/…" alias) under plain Node.
// Bundles the entry with rolldown (already present as Vite's bundler) into the OS temp
// dir and executes it; worker threads re-use the same bundle. Dev tooling only.
//
//   node research/shared/run-ts.mjs research/body-actions/ntu/validate-adapter.ts [args…]
import { spawnSync } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "rolldown";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const [entry, ...args] = process.argv.slice(2);
if (!entry) {
  console.error("usage: node research/shared/run-ts.mjs <entry.ts> [args…]");
  process.exit(2);
}
const out = path.join(os.tmpdir(), "ntu-ts-run", `${path.basename(entry, ".ts")}.mjs`);
await build({
  input: path.resolve(entry),
  platform: "node",
  resolve: { alias: { "@": path.join(root, "src") } },
  output: { file: out, format: "esm" },
  logLevel: "warn",
});
const r = spawnSync(process.execPath, ["--max-old-space-size=2048", out, ...args], { stdio: "inherit", cwd: root });
process.exit(r.status ?? 1);
