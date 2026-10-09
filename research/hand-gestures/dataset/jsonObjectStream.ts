/**
 * Bounded-memory streaming reader for one top-level JSON object `{ "<key>": <value>, … }` (the HaGRID
 * annotation file layout). Yields (key, parsed value) one entry at a time; memory = one read chunk
 * + one entry (+ the unconsumed tail), never the whole file. Read-only.
 */
import { closeSync, openSync, readSync } from "node:fs";
import { StringDecoder } from "node:string_decoder";

export type JsonStreamStats = {
  entries: number;
  /** Largest number of characters ever held in the text buffer. */
  maxBufferChars: number;
};

export type JsonStreamOptions = {
  chunkBytes?: number;
  /** An entry longer than this (malformed input) throws instead of buffering the rest of the file. */
  maxEntryChars?: number;
  stats?: JsonStreamStats;
  /** Called with every raw chunk read (e.g. to hash the source file while streaming it). */
  onChunk?: (bytes: Buffer) => void;
};

const WS = new Set([" ", "\t", "\n", "\r"]);

/** Index just past the end of the JSON string starting at `i` (buf[i] === '"'), or -1 if incomplete. */
function stringEnd(buf: string, i: number): number {
  for (let k = i + 1; k < buf.length; k++) {
    const c = buf[k];
    if (c === "\\") k++;
    else if (c === '"') return k + 1;
  }
  return -1;
}

/** Index just past the JSON value starting at `i`, or -1 if the buffer ends first. */
function valueEnd(buf: string, i: number): number {
  const c = buf[i];
  if (c === '"') return stringEnd(buf, i);
  if (c === "{" || c === "[") {
    let depth = 0;
    for (let k = i; k < buf.length; k++) {
      const ch = buf[k];
      if (ch === '"') {
        const e = stringEnd(buf, k);
        if (e < 0) return -1;
        k = e - 1;
      } else if (ch === "{" || ch === "[") depth++;
      else if (ch === "}" || ch === "]") {
        depth--;
        if (depth === 0) return k + 1;
      }
    }
    return -1;
  }
  // number / true / false / null: ends at a delimiter (which must be present to be sure the token is complete)
  for (let k = i; k < buf.length; k++) if (buf[k] === "," || buf[k] === "}" || buf[k] === "]" || WS.has(buf[k])) return k;
  return -1;
}

const skipWs = (buf: string, i: number) => {
  while (i < buf.length && WS.has(buf[i])) i++;
  return i;
};

export function* iterateJsonObjectEntries(path: string, opts: JsonStreamOptions = {}): Generator<[string, unknown]> {
  const chunkBytes = opts.chunkBytes ?? 1 << 20;
  const maxEntryChars = opts.maxEntryChars ?? 64 << 20;
  const stats = opts.stats;
  const fd = openSync(path, "r");
  const decoder = new StringDecoder("utf8");
  const chunk = Buffer.alloc(chunkBytes);
  let buf = "";
  let eof = false;
  const more = (): boolean => {
    if (eof) return false;
    const n = readSync(fd, chunk, 0, chunkBytes, null);
    if (n === 0) {
      eof = true;
      buf += decoder.end();
      return buf.length > 0;
    }
    opts.onChunk?.(chunk.subarray(0, n));
    buf += decoder.write(chunk.subarray(0, n));
    if (stats) stats.maxBufferChars = Math.max(stats.maxBufferChars, buf.length);
    return true;
  };
  const fail = (msg: string): never => {
    throw new Error(`${path}: ${msg}`);
  };
  try {
    let pos = 0;
    // opening brace
    for (;;) {
      pos = skipWs(buf, pos);
      if (pos < buf.length) break;
      if (!more()) fail("empty file");
    }
    if (buf[pos] !== "{") fail("top-level value is not an object");
    pos++;
    let first = true;
    for (;;) {
      // parse one `[,] "key" : value` starting at pos; on running out of text, read more and retry
      const start = pos;
      let p = skipWs(buf, start);
      if (p < buf.length && buf[p] === "}") return;
      let entry: [string, unknown] | null = null;
      if (p < buf.length) {
        let ok = true;
        if (!first) {
          if (buf[p] !== ",") ok = p >= buf.length ? false : fail(`expected ',' at char ${p}`);
          p = skipWs(buf, p + 1);
        }
        if (ok && p < buf.length) {
          if (buf[p] !== '"') fail(`expected a key at char ${p}`);
          const ke = stringEnd(buf, p);
          if (ke > 0) {
            const colon = skipWs(buf, ke);
            if (colon < buf.length) {
              if (buf[colon] !== ":") fail(`expected ':' at char ${colon}`);
              const vs = skipWs(buf, colon + 1);
              if (vs < buf.length) {
                const ve = valueEnd(buf, vs);
                if (ve > 0) {
                  entry = [JSON.parse(buf.slice(p, ke)) as string, JSON.parse(buf.slice(vs, ve)) as unknown];
                  pos = ve;
                }
              }
            }
          }
        }
      }
      if (!entry) {
        if (buf.length - start > maxEntryChars) fail(`entry longer than ${maxEntryChars} characters (malformed?)`);
        if (!more()) fail("truncated JSON");
        continue;
      }
      first = false;
      if (stats) stats.entries++;
      yield entry;
      if (pos > chunkBytes) {
        buf = buf.slice(pos);
        pos = 0;
      }
    }
  } finally {
    closeSync(fd);
  }
}
