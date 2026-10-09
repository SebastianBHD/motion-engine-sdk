/**
 * Bounded-memory parallel pass over NTU `.skeleton` files: each worker thread reads,
 * processes and discards ONE file at a time and returns a small result; the main
 * thread aggregates results as they arrive. Read-only.
 */
import { readdirSync, readFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { Worker, isMainThread, parentPort } from "node:worker_threads";

export type FileJob<R> = (text: string, fileName: string) => R;

export function listSkeletonFiles(dir: string, limit = 0): string[] {
  const all = readdirSync(dir)
    .filter((n) => n.endsWith(".skeleton"))
    .sort();
  if (!limit || limit >= all.length) return all.map((n) => path.join(dir, n));
  const step = all.length / limit; // evenly spread subset (deterministic)
  return Array.from({ length: limit }, (_, i) => path.join(dir, all[Math.floor(i * step)]));
}

/**
 * Call from the entry module's top level. In a worker thread it serves `job`; in the main
 * thread it runs `job` over `files` in `workers` threads and calls `onResult` per file.
 */
export async function runDatasetPool<R>(
  entryUrl: string,
  job: FileJob<R>,
  files: () => string[],
  onResult: (result: R, file: string, done: number, total: number) => void,
  workers = Math.max(1, os.cpus().length - 1),
): Promise<void> {
  if (!isMainThread) {
    parentPort!.on("message", (file: string) => {
      let result: R | { __error: string };
      try {
        result = job(readFileSync(file, "latin1"), path.basename(file));
      } catch (e) {
        result = { __error: String(e) };
      }
      parentPort!.postMessage({ file, result });
    });
    return;
  }
  const queue = files();
  const total = queue.length;
  let done = 0;
  await new Promise<void>((resolve, reject) => {
    let active = 0;
    const n = Math.min(workers, total);
    if (!n) resolve();
    for (let i = 0; i < n; i++) {
      const w = new Worker(new URL(entryUrl));
      active++;
      const feed = () => {
        const next = queue.shift();
        if (next === undefined) {
          void w.terminate().then(() => {
            if (--active === 0) resolve();
          });
          return;
        }
        w.postMessage(next);
      };
      w.on("message", ({ file, result }: { file: string; result: R }) => {
        done++;
        try {
          onResult(result, file, done, total);
        } catch (e) {
          reject(e);
        }
        feed();
      });
      w.on("error", reject);
      feed();
    }
  });
}
