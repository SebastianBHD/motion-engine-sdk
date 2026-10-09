import { defineConfig } from "@playwright/test";
const baseURL = process.env.PLAYWRIGHT_BASE_URL ?? "http://localhost:3000";
export default defineConfig({
  testDir: "./tests/browser",
  timeout: 60_000,
  workers: 1,
  use: { baseURL, browserName: "chromium", channel: "chrome", headless: true,
    launchOptions: { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] } },
  webServer: { command: `npm run dev -- --port ${new URL(baseURL).port || 3000}`, url: baseURL, reuseExistingServer: !process.env.CI, timeout: 60_000 },
});
