import * as THREE from 'three';

/** The studio lamps of modeling/build_hamburger.py: position and aim in cm with z up, width in cm, power in watts. */
const LAMPS = [
  { at: [-22, -26, 17], aim: [0, 0, 4], width: 13, power: 4300, color: [1.0, 0.95, 0.88] },
  { at: [-10, -30, 28], aim: [0, 0, 4], width: 17, power: 3600, color: [0.96, 0.97, 1.0] },
  { at: [18, 24, 18], aim: [0, 0, 5], width: 20, power: 2600, color: [1.0, 0.95, 0.88] },
  { at: [24, -22, 8], aim: [0, 0, 4], width: 26, power: 260, color: [1.0, 0.98, 0.96] },
];
const SQUARE_OF_SAME_AREA = Math.sqrt(Math.PI) / 2;

const toMetres = ([x, y, z]) => new THREE.Vector3(x, z, -y).multiplyScalar(0.01);
/** Blender's 115 degree spread gathers each lamp's power towards its aim. */
const FOCUS = 2.6;
const radiance = ({ power, width }) => (FOCUS * 4 * power) / (Math.PI * width) ** 2;

export const keyDirection = toMetres(LAMPS[0].at).sub(toMetres(LAMPS[0].aim)).normalize();

export function studioLamps({ isDisc }) {
  return LAMPS.map((lamp) => {
    const size = lamp.width * 0.01 * (isDisc ? 1 : SQUARE_OF_SAME_AREA);
    const light = new THREE.RectAreaLight(new THREE.Color(...lamp.color), radiance(lamp), size, size);
    light.position.copy(toMetres(lamp.at));
    light.lookAt(toMetres(lamp.aim));
    light.isCircular = isDisc;
    light.visibleToCameraRays = false;
    light.userData.height = light.position.y;
    return light;
  });
}

/** Hangs the lamps higher, so that they still look down on food that is stacked taller. */
export function raise(lamps, rise) {
  for (const lamp of lamps) lamp.position.y = lamp.userData.height + rise;
}
