"use client";

import { useEffect, useMemo } from "react";
import { useFrame, useLoader } from "@react-three/fiber";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Mesh, Vector3, type Object3D } from "three";
import type { CharacterDefinition } from "@/puppet/characters/characters";
import { createCharacterRig } from "@/puppet/characters/createCharacterRig";
import { MotionRetargeter, type RetargetOptions } from "@/puppet/retargeting/MotionRetargeter";
import type { MotionStore } from "@/runtime/MotionStore";
import type { RateMeter } from "@/utils/RateMeter";

export type PuppetHandle = {
  reset: () => void;
  /** World position of the left/right hand bone (for the follow camera). */
  handPosition: (side: "left" | "right", target: Vector3) => Vector3 | null;
};

/** Readies a (possibly cached, previously used) character scene for display. */
function prepareScene(scene: Object3D): void {
  // useLoader caches the scene per URL, and Suspense hides the outgoing
  // character (visible = false) while a new one loads. A cached scene can be
  // unmounted while hidden, so re-selecting it must restore visibility.
  scene.visible = true;
  scene.traverse((o) => {
    if (o instanceof Mesh) {
      o.castShadow = true;
      o.frustumCulled = false; // skinned bounds do not follow the pose
    }
  });
}

type Props = {
  character: CharacterDefinition;
  store: MotionStore;
  retargetOptions: Partial<RetargetOptions>;
  renderMeter: RateMeter;
  handleRef: { current: PuppetHandle | null };
};

/**
 * The puppet character. Character-specific knowledge (asset + bone-map
 * convention) comes from the character registry; everything else goes through
 * HumanoidRig + MotionRetargeter. No animation clips exist or are played.
 */
export function Mannequin({ character, store, retargetOptions, renderMeter, handleRef }: Props) {
  const gltf = useLoader(GLTFLoader, character.url);

  const { rig, retargeter } = useMemo(() => {
    prepareScene(gltf.scene);
    const rig = createCharacterRig(character, gltf);
    return { rig, retargeter: new MotionRetargeter(rig.description) };
  }, [gltf, character]);

  useEffect(() => {
    retargeter.setOptions(retargetOptions);
  }, [retargeter, retargetOptions]);

  useEffect(() => {
    handleRef.current = {
      reset: () => {
        retargeter.reset();
        rig.resetToRest();
      },
      handPosition: (side, target) => rig.getBoneWorldPosition(side === "left" ? "leftHand" : "rightHand", target),
    };
    return () => {
      handleRef.current = null;
      rig.resetToRest();
    };
  }, [handleRef, retargeter, rig]);

  useFrame((_state, delta) => {
    renderMeter.tick(performance.now());
    rig.applyPose(retargeter.update(store.motion, delta));
  });

  return <primitive object={gltf.scene} />;
}
