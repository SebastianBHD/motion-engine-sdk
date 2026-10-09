"use client";

import { useEffect, useRef, type RefObject } from "react";
import { drawOverlay, type OverlayOptions } from "@/overlay/OverlayRenderer";
import { videoPresentationTransform } from "@/overlay/presentation";
import type { MotionStore } from "@/runtime/MotionStore";

type Props = {
  videoRef: RefObject<HTMLVideoElement | null>;
  store: MotionStore;
  overlay: OverlayOptions;
  resolution: { width: number; height: number } | null;
  placeholder: string | null;
};

/**
 * Webcam preview + 2D tracking overlay. The overlay canvas uses the video's
 * intrinsic resolution and the same CSS box as the video, so normalized image
 * coordinates line up exactly. Drawing happens on each tracking frame via a
 * store subscription — never through React state.
 */
export function CameraView({ videoRef, store, overlay, resolution, placeholder }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef(overlay);

  useEffect(() => {
    overlayRef.current = overlay;
    const ctx = canvasRef.current?.getContext("2d");
    if (ctx) drawOverlay(ctx, store.raw, overlay); // redraw immediately on toggle
  }, [overlay, store]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !resolution) return;
    canvas.width = resolution.width;
    canvas.height = resolution.height;
  }, [resolution]);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;
    const unsubscribe = store.subscribe((_motion, raw) => drawOverlay(ctx, raw, overlayRef.current));
    return () => {
      unsubscribe();
      ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    };
  }, [store]);

  const aspect = resolution ? `${resolution.width} / ${resolution.height}` : "16 / 9";

  return (
    <div className="camera-frame" style={{ aspectRatio: aspect }}>
      <video
        ref={videoRef}
        className="camera-video"
        style={{ transform: videoPresentationTransform(overlay.mirrored) }}
        playsInline
        muted
      />
      <canvas ref={canvasRef} className="camera-overlay" />
      {placeholder && <div className="camera-placeholder">{placeholder}</div>}
    </div>
  );
}
