import { MathUtils } from 'three';
import { peel } from './motion.js';

const GAPS_BELOW = {
  Bun_Bottom: { open: 0 },
  Sauce: { open: 0.023 },
  Lettuce_1: { open: 0.027, crumpled: 0.009, unsquished: 0.0014 },
  Lettuce_2: { open: 0.036, crumpled: 0.021 },
  Tomato: { open: 0.038, crumpled: 0.023 },
  Patty: { open: 0.024, unsquished: 0.0058 },
  Cheese: { open: 0.022, unsquished: 0.0016 },
  Pickle: { open: 0.02, unsquished: 0.0025 },
  Onion: { open: 0.024 },
  Bun_Top: { open: 0.03, unsquished: 0.0140 },
};
const MELTED_BY = 0.14;
const CRUSHED_BY = 0.4;
const PEELS_FROM = 0.06;
const PEELS_FOR = 0.56;
const LAMPS_RISE = 0.16;
const SAUCE_MOMENTS = ['Flow_0', 'Flow_1', 'Flow_2', 'Flow_3'];

const crumpleAt = (opening) => MathUtils.clamp((opening - MELTED_BY) / (CRUSHED_BY - MELTED_BY), 0, 1);
const unmeltedAt = (opening) => MathUtils.smoothstep(opening, 0, MELTED_BY);

const COLD_SLICE = { roughness: 1.9, clearcoat: 0, specularIntensity: 0.8 };
const COLD_RIPPLES = 0.15;

/** A cold slice of cheese is smooth and satin; melting makes it glossy and gives it the ripples of its flow. */
function chill({ material, userData }, coldness) {
  for (const surface of new Set([material, userData.studioMaterial])) {
    const { userData: memory } = surface;
    memory.melted ??= Object.fromEntries(Object.keys(COLD_SLICE).map((key) => [key, surface[key]]));
    for (const [key, cold] of Object.entries(COLD_SLICE)) surface[key] = MathUtils.lerp(memory.melted[key], cold, coldness);
    surface.normalScale.setScalar(MathUtils.lerp(1, COLD_RIPPLES, coldness));
  }
}

export const hamburger = {
  name: 'hamburger',
  title: 'Hamburger',
  language: 'en',
  layers: Object.keys(GAPS_BELOW),
  loosenedBy: CRUSHED_BY,
  unlit: ['Sesame', 'Crumbs'],
  opaque: [],
  middle: 0.044,
  narrowBelow: 1,
  eye: [0, 0.101, 0.64],
  steps: [
    'Toasting…', 'Smashing…', 'Sizzling…', 'Flipping…', 'Melting…', 'Pickling…', 'Slicing onions, crying…', 'Fluffing the lettuce…',
    'Counting sesame seeds…', 'Squishing the bun…', 'Dripping…', 'Stacking…', 'Asking if you want fries…', 'Resting the patty…', 'Hiding the gherkin…',
  ],
  journeysAt(opening) {
    return peel(opening, this.layers.length, PEELS_FROM, PEELS_FOR);
  },
  liftsAt(opening, journeys) {
    let height = 0;
    return Object.values(GAPS_BELOW).map(({ open, crumpled = 0, unsquished = 0 }, layer) => (
      height += MathUtils.lerp(crumpled * crumpleAt(opening) + unsquished * unmeltedAt(opening), open, journeys[layer])
    ));
  },
  lampsRise(opening) {
    return LAMPS_RISE * MathUtils.smootherstep(opening, 0, 1);
  },
  place(node, home, layer, journey, opening, lift) {
    node.position.y = home.y + lift;
  },
  shape(node, opening) {
    const { name, morphTargetDictionary, morphTargetInfluences } = node;
    if (name === 'Cheese') chill(node, unmeltedAt(opening));
    if (name === 'Sauce') {
      const moment = (1 - MathUtils.clamp(opening / MELTED_BY, 0, 1)) * SAUCE_MOMENTS.length;
      SAUCE_MOMENTS.forEach((key, i) => {
        morphTargetInfluences[morphTargetDictionary[key]] = Math.max(0, 1 - Math.abs(moment - i)) * (1 - crumpleAt(opening));
      });
      morphTargetInfluences[morphTargetDictionary.Relaxed] = crumpleAt(opening);
    } else {
      morphTargetInfluences[0] = name.startsWith('Lettuce') ? crumpleAt(opening) : unmeltedAt(opening);
    }
  },
};
