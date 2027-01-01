import * as THREE from 'three';
import { keyDirection } from './lamps.js';

const BRIGHTEST = 4;
const POSES = ['closed', 'loose', 'open'];
const RELIEF = 0.45;
const SHEEN = { Patty: 1.1, Sauce: 1.9 };

/** Lights a food for having been loosened and drawn apart from the others that far; the first gap lets in the most light. */
export function showPose({ userData }, loosened, apart) {
  const opened = 1 - (1 - apart) ** 2.5;
  userData.poseWeights?.value.set((1 - loosened) * (1 - opened), loosened * (1 - opened), opened);
}

const keyInView = { value: new THREE.Vector3() };
export const aimRelief = (camera) => keyInView.value.copy(keyDirection).transformDirection(camera.matrixWorldInverse);

const lampsOnly = THREE.ShaderChunk.lights_fragment_begin.replaceAll('NUM_DIR_LIGHTS > 0', 'NUM_DIR_LIGHTS > 99');

const RELIGHT = /* glsl */ `
  #include <lights_fragment_end>
  vec3 closedLight = texture2D(lightClosed, vMapUv).rgb;
  vec3 looseLight = texture2D(lightLoose, vMapUv).rgb;
  vec3 openLight = texture2D(lightOpen, vMapUv).rgb;
  vec3 baked = ${BRIGHTEST.toFixed(1)} * (poseWeights.x * closedLight * closedLight + poseWeights.y * looseLight * looseLight + poseWeights.z * openLight * openLight);
  float smoothFacing = dot(normalize(vNormal) * faceDirection, keyInView);
  float relief = (1.0 + ${RELIEF} * dot(normal, keyInView)) / (1.0 + ${RELIEF} * smoothFacing);
  float reached = smoothstep(0.0, 0.45, dot(baked, vec3(0.2126, 0.7152, 0.0722)));
  reflectedLight.directDiffuse = vec3(0.0);
  reflectedLight.indirectDiffuse = diffuseColor.rgb * baked * relief;
  reflectedLight.directSpecular *= reached * reached;
  reflectedLight.indirectSpecular *= mix(0.04, 1.0, reached * reached);
`;

/** Lights a food with the glow, shadows and bounces Blender computed for it, leaving only its highlights to live lamps. */
export async function lightFromBlender(material, name, folder) {
  const loader = new THREE.TextureLoader();
  const maps = await Promise.all(POSES.map((pose) => loader.loadAsync(`${folder}/${name}_${pose}.webp`)));
  for (const map of maps) map.flipY = false;
  const lit = material.clone();
  const poseWeights = { value: new THREE.Vector3(1, 0, 0) };
  Object.assign(lit.userData, { lightMaps: maps, poseWeights });
  Object.assign(lit, { aoMap: null, transmission: 0, clearcoat: 0, roughness: SHEEN[name] ?? 0.75 });
  lit.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, {
      lightClosed: { value: maps[0] }, lightLoose: { value: maps[1] }, lightOpen: { value: maps[2] }, poseWeights, keyInView,
    });
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D lightClosed, lightLoose, lightOpen;\nuniform vec3 poseWeights, keyInView;')
      .replace('#include <lights_fragment_begin>', lampsOnly)
      .replace('#include <lights_fragment_end>', RELIGHT);
  };
  return lit;
}
