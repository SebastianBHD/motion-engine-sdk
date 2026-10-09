"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Vector3 } from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { CharacterDefinition } from "@/puppet/characters/characters";
import type { MotionStore } from "@/runtime/MotionStore";
import type { RetargetOptions } from "@/puppet/retargeting/MotionRetargeter";
import type { RateMeter } from "@/utils/RateMeter";
import type { TrackingMode } from "@/motion/trackingMode";
import { Mannequin, type PuppetHandle } from "./Mannequin";

const STATIC_VIEWS: Record<"fullBody" | "upperBody", { position: [number, number, number]; target: [number, number, number] }> = {
  fullBody: { position: [0, 1.25, 3.4], target: [0, 1.0, 0] },
  upperBody: { position: [0, 1.45, 1.55], target: [0, 1.3, 0] },
};

/**
 * OrbitControls framed by the TrackingMode. In Hands Only the orbit target follows the hands (midpoint when both
 * are presented), keeping the user's orbit angle, so fingers stay large on screen while the arms move.
 */
function CameraRig({ mode, handleRef }: { mode: TrackingMode; handleRef: { current: PuppetHandle | null } }) {
  const camera = useThree((s) => s.camera);
  const domElement = useThree((s) => s.gl.domElement);
  const controls = useRef<OrbitControls | null>(null);
  const [hand] = useState(() => new Vector3());
  const [other] = useState(() => new Vector3());
  const [delta] = useState(() => new Vector3());
  /** Midpoint of the presented hands (either one if only one is available). */
  const handsTarget = (): Vector3 | null => {
    const l = handleRef.current?.handPosition("left", hand) ?? null;
    const r = handleRef.current?.handPosition("right", other) ?? null;
    return l && r ? l.add(r).multiplyScalar(0.5) : l ?? r;
  };

  useEffect(() => {
    const c = new OrbitControls(camera, domElement);
    c.enableDamping = true;
    controls.current = c;
    return () => c.dispose();
  }, [camera, domElement]);

  useEffect(() => {
    const c = controls.current;
    if (!c) return;
    if (mode !== "handsOnly") {
      camera.position.set(...STATIC_VIEWS[mode].position);
      c.target.set(...STATIC_VIEWS[mode].target);
    } else {
      const p = handsTarget();
      if (p) {
        c.target.copy(p);
        camera.position.set(p.x, p.y + 0.15, p.z + 0.9);
      }
    }
    c.update();
    // handsTarget only reads refs/stable vectors
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, camera, handleRef, hand]);

  useFrame(() => {
    const c = controls.current;
    if (!c) return;
    if (mode === "handsOnly") {
      const p = handsTarget();
      if (p) {
        delta.copy(p).sub(c.target).multiplyScalar(0.5);
        c.target.add(delta);
        camera.position.add(delta);
      }
    }
    c.update();
  });
  return null;
}

type Props = {
  character: CharacterDefinition;
  store: MotionStore;
  showGrid: boolean;
  /** From the single authoritative TrackingModeStore (read by the parent). */
  trackingMode: TrackingMode;
  retargetOptions: Partial<RetargetOptions>;
  renderMeter: RateMeter;
  handleRef: { current: PuppetHandle | null };
};

export default function PuppetViewport({ character, store, showGrid, trackingMode, retargetOptions, renderMeter, handleRef }: Props) {
  return (
    <Canvas shadows="percentage" camera={{ position: [0, 1.25, 3.4], fov: 38, near: 0.05, far: 50 }} dpr={[1, 2]}>
      <color attach="background" args={["#15171c"]} />
      <hemisphereLight args={["#dfe7ff", "#2a2a30", 1.2]} />
      <directionalLight position={[2, 4, 3]} intensity={2.2} castShadow shadow-mapSize={[1024, 1024]} />
      <directionalLight position={[-3, 2, -2]} intensity={0.6} />
      <mesh rotation-x={-Math.PI / 2} receiveShadow>
        <circleGeometry args={[3, 48]} />
        <meshStandardMaterial color="#23262d" />
      </mesh>
      {showGrid && <gridHelper args={[6, 24, "#4b5563", "#30343c"]} position={[0, 0.002, 0]} />}
      <axesHelper args={[0.3]} position={[-1.4, 0.003, -1]} />
      <Suspense fallback={null}>
        <Mannequin key={character.id} character={character} store={store} retargetOptions={retargetOptions} renderMeter={renderMeter} handleRef={handleRef} />
      </Suspense>
      <CameraRig mode={trackingMode} handleRef={handleRef} />
    </Canvas>
  );
}
