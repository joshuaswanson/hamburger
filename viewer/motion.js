import { MathUtils } from 'three';

const ARRIVED = 4e-4;

/** Follows a moving goal like a heavy object on a spring that never overshoots, equally fast at any frame rate. */
export class Follower {
  constructor({ settleTime, topSpeed }) {
    Object.assign(this, { settleTime, topSpeed });
    this.reset();
  }

  reset() {
    this.value = this.speed = 0;
  }

  follow(goal, seconds) {
    const stiffness = 2 / this.settleTime;
    const decay = Math.exp(-stiffness * seconds);
    const reach = this.topSpeed * this.settleTime;
    const lag = MathUtils.clamp(this.value - goal, -reach, reach);
    const aim = this.value - lag;
    const push = (this.speed + stiffness * lag) * seconds;
    this.speed = (this.speed - stiffness * push) * decay;
    this.value = aim + (lag + push) * decay;
    if (Math.abs(this.value - goal) < ARRIVED && Math.abs(this.speed) < 0.01) {
      this.value = goal;
      this.speed = 0;
    }
    return this.value;
  }
}

/** How far each of `count` layers has travelled: the top one sets off at `from`, the others follow one after another. */
export function peel(opening, count, from, lasting) {
  const delay = (1 - from - lasting) / Math.max(count - 1, 1);
  return Array.from({ length: count }, (_, layer) => {
    const start = from + delay * (count - 1 - layer);
    return MathUtils.smootherstep(opening, start, start + lasting);
  });
}
