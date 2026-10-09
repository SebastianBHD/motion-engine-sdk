/** Display formatters shared by the UI surfaces and the console logger. */
export const pct = (x: number, digits = 0) => `${(100 * x).toFixed(digits)}%`;
export const ms = (x: number | null | undefined, digits = 1) => (x === null || x === undefined ? "–" : `${x.toFixed(digits)} ms`);
