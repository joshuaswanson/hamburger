const STEP_MS = 1100;

const shuffled = (items) => items.map((item) => [Math.random(), item]).sort(([a], [b]) => a - b).map(([, item]) => item);

/** Names a new kitchen task under the loading bar every moment, until told how much is done and finally served. */
export function startCooking(steps) {
  const kitchen = document.querySelector('.cooking');
  const [bar, label] = kitchen.children;
  const order = shuffled(steps);
  let step = 0;
  const nameNext = () => {
    label.textContent = order[step++ % order.length];
  };
  nameNext();
  bar.removeAttribute('value');
  kitchen.hidden = false;
  const timer = setInterval(nameNext, STEP_MS);
  return {
    cooked(share) {
      bar.value = share;
    },
    serve() {
      clearInterval(timer);
      kitchen.hidden = true;
    },
  };
}
