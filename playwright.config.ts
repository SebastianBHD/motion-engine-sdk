import { defineConfig } from "@playwright/test";

const port = Number(process.env.HARNESS_PORT ?? 4173);
export default defineConfig({
  testDir: "./tests/browser",
  timeout: 90_000,
  workers: 1,
  use: {
    baseURL: `http://localhost:${port}`,
    browserName: "chromium",
    channel: "chrome",
    headless: true,
    launchOptions: { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] },
  },
  webServer: {
    // Stage the packaged assets, install them with the real CLI (as a consumer would), serve the vanilla example.
    command: `npm run build:assets && node bin/motion-engine-sdk.mjs copy-assets examples/vanilla/public/motion-engine && npx vite --config examples/vanilla/vite.config.ts --port ${port}`,
    url: `http://localhost:${port}`,
    reuseExistingServer: !process.env.CI,
    timeout: 180_000,
  },
});
