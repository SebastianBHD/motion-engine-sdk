"use client";

import dynamic from "next/dynamic";

/** Camera, tracking and WebGL only exist in the browser: never server-render them. */
const MotionCaptureApp = dynamic(() => import("./MotionCaptureApp"), {
  ssr: false,
  loading: () => <main className="app loading">Loading…</main>,
});

export default function ClientOnlyApp() {
  return <MotionCaptureApp />;
}
