import { MathUtils } from 'three';
import { Follower, peel } from './motion.js';

const LIFTS = { Shell: 0, Beef: 0.079, Lettuce: 0.113, Tomato: 0.136, Cheese: 0.167, Cream: 0.183 };
const PEELS_FROM = 0.04;
const PEELS_FOR = 0.62;
const LOOSENED_BY = 0.5;
const LOOSENS_WHILE = { Beef: [0.55, 1], Lettuce: [0.35, 1], Tomato: [0.25, 0.95], Cheese: [0.15, 0.85] };
const LAMPS_RISE = 0.15;
const FREED_WHILE = [0.02, 0.5];
const SAGS_AT_REST = 0.35;
const SAGS_PER_SPEED = 1.3;

/** Path traced without light passing through it, lettuce needs a deeper green and a film of water to look fresh. */
function wetten(leaf) {
  leaf.color.setRGB(0.68, 0.80, 0.46);
  leaf.clearcoat = 0.7;
  leaf.clearcoatRoughness = 0.12;
}

export const taco = {
  name: 'taco',
  title: 'Taco',
  language: 'es',
  layers: Object.keys(LIFTS),
  loosenedBy: LOOSENED_BY,
  unlit: [],
  opaque: ['Lettuce', 'Tomato', 'Cheese', 'Cream'],
  middle: 0.038,
  narrowBelow: 1.25,
  eye: [0, 0.268, 0.55],
  steps: [
    'Calentando el comal…', 'Dorando la carne…', '¿Con todo?', 'Picando el jitomate…', 'Rallando el queso…', 'Buscando los limones…',
    'Una cucharada de crema…', '¿Pica? No, no pica…', 'Sí pica…', 'Friendo la tortilla…', 'Deshojando la lechuga…', 'Que no se rompa…',
    '¿Para aquí o para llevar?', 'Otro taquito…', 'Servilletas, muchas…',
  ],
  journeysAt(opening) {
    return [0, ...peel(opening, this.layers.length - 1, PEELS_FROM, PEELS_FOR)];
  },
  liftsAt(opening, journeys) {
    return Object.values(LIFTS).map((lift, layer) => lift * journeys[layer]);
  },
  lampsRise(opening) {
    return LAMPS_RISE * MathUtils.smootherstep(opening, 0, 1);
  },
  prepare(parts) {
    wetten(parts.find(({ node }) => node.name === 'Lettuce').node.userData.studioMaterial);
    return {
      freed: new Follower({ settleTime: 0.5, topSpeed: 1.8 }),
      sagging: new Follower({ settleTime: 0.45, topSpeed: 2.2 }),
    };
  },
  /** The cream lets go of the heap on its own slow time and sags further the faster it is lifted; tells whether it still moves. */
  flow(journeys, speed, seconds) {
    const { freed, sagging } = this;
    const before = [freed.value, sagging.value];
    const free = MathUtils.smoothstep(journeys.at(-1), ...FREED_WHILE);
    freed.follow(free, seconds);
    sagging.follow(free * MathUtils.clamp(SAGS_AT_REST + SAGS_PER_SPEED * speed, 0, 1), seconds);
    return Math.abs(freed.value - before[0]) + Math.abs(sagging.value - before[1]) > 1e-4;
  },
  place(node, home, layer, journey, opening, lift) {
    node.position.y = home.y + lift;
  },
  shape({ name, morphTargetDictionary: index, morphTargetInfluences: weights }, opening, journey) {
    if (name === 'Cream') {
      const sag = Math.min(this.sagging.value, this.freed.value);
      weights[index.Relaxed] = this.freed.value - sag;
      weights[index.Sagging] = sag;
    } else {
      weights[index.Relaxed] = MathUtils.smootherstep(journey, ...LOOSENS_WHILE[name]);
    }
  },
};
