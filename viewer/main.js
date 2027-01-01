import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';
import { aimRelief, showPose } from './bakedLight.js';
import { startCooking } from './cooking.js';
import { clearAway, cook } from './dish.js';
import { hamburger } from './hamburger.js';
import { raise, studioLamps } from './lamps.js';
import { Follower } from './motion.js';
import { PhotoRenderer } from './still.js';
import { StudioRenderer } from './studio.js';
import { TableShadow } from './tableShadow.js';
import { taco } from './taco.js';

const DISHES = { hamburger, taco };

/** Phones and tablets end a page that holds the full textures or the path tracer in memory. */
const isHandheld = matchMedia('(pointer: coarse)').matches;

const renderer = new THREE.WebGLRenderer({ alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 1.0;
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
const surroundings = await new EXRLoader().loadAsync(`${import.meta.env.BASE_URL}surroundings.exr`);
surroundings.mapping = THREE.EquirectangularReflectionMapping;
scene.environment = new THREE.PMREMGenerator(renderer).fromEquirectangular(surroundings).texture;
RectAreaLightUniformsLib.init();
const lamps = studioLamps({ isDisc: false });
scene.add(...lamps);

const key = new THREE.DirectionalLight('#fff3e4', 3.1);
key.position.set(-0.26, 0.5, 0.24);
scene.add(key);
const rim = new THREE.DirectionalLight('#fff0dc', 0.9);
rim.position.set(0.3, 0.25, -0.4);
scene.add(rim);

const tableShadow = new TableShadow(renderer, scene, isHandheld ? 3 : 6);

const camera = new THREE.PerspectiveCamera(16, 1, 0.005, 10);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 0.14;
controls.maxDistance = 2.3;
controls.zoomToCursor = true;

const LOWEST_VIEW = 0.004;

/** Lets the camera sink to the table's surface but not through it, however far it is zoomed or panned. */
function stayAboveTable() {
  controls.target.y = Math.max(controls.target.y, LOWEST_VIEW);
  const drop = (controls.target.y - LOWEST_VIEW) / camera.position.distanceTo(controls.target);
  controls.maxPolarAngle = Math.PI / 2 + Math.asin(Math.min(drop, 1));
}

const slider = document.querySelector('.separate input');
const menu = document.querySelector('.menu');
let dish = null;
const hand = new Follower({ settleTime: 0.17, topSpeed: 0.95 });
const clock = new THREE.Clock();
const LONGEST_FRAME = 0.05;
let stackHeight = 0;
const framing = (height) => 1 + height * 5.2;

const photo = new PhotoRenderer(renderer, scene, camera);
let studio = null;
const lastView = new THREE.Matrix4();
let lastOpening = -1;

let narrowBelow = 1;
const fullHeight = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(fullHeight * Math.max(1, narrowBelow / camera.aspect)));
  camera.updateProjectionMatrix();
  photo.resize();
  studio?.resize(innerWidth, innerHeight, renderer.getPixelRatio());
}
addEventListener('resize', resize);
resize();
if (!isHandheld) {
  StudioRenderer.create({ surroundings, liveCanvas: renderer.domElement }).then((created) => {
    created?.resize(innerWidth, innerHeight, renderer.getPixelRatio());
    studio = created;
    if (dish) studio?.serve(dish);
  }, console.warn);
}

function setTheTable({ title, language, name, eye, middle, narrowBelow: narrow }) {
  document.title = title;
  document.documentElement.lang = language;
  document.body.dataset.dish = name;
  slider.value = stackHeight = 0;
  hand.reset();
  camera.position.set(...eye);
  controls.target.set(0, middle, 0);
  narrowBelow = narrow;
  resize();
}

async function order(recipe) {
  menu.disabled = true;
  const kitchen = startCooking(recipe.steps);
  if (dish) clearAway(dish);
  dish = null;
  studio?.hide();
  setTheTable(recipe);
  dish = await cook(recipe, isHandheld, kitchen.cooked);
  scene.add(dish.model);
  studio?.serve(dish);
  lastOpening = -1;
  kitchen.serve();
  menu.disabled = false;
}
menu.addEventListener('change', ({ target }) => order(DISHES[target.value]));
order(DISHES[menu.querySelector(':checked').value]);

renderer.setAnimationLoop(() => {
  const seconds = Math.min(clock.getDelta(), LONGEST_FRAME);
  const opening = hand.follow(Number(slider.value), seconds);
  const loosened = THREE.MathUtils.smoothstep(opening, 0, dish?.loosenedBy ?? 1);
  const journeys = dish?.journeysAt(opening) ?? [];
  const lifts = dish?.liftsAt(opening, journeys) ?? [];
  const isFlowing = dish?.flow?.(journeys, hand.speed, seconds) ?? false;
  const lampsRise = dish?.lampsRise?.(opening) ?? 0;
  raise(lamps, lampsRise);
  const height = (lifts.at(-1) ?? 0) + (dish?.standsTallerBy?.(opening) ?? 0);
  const rise = (height - stackHeight) / 2;
  const pullBack = framing(height) / framing(stackHeight);
  stackHeight = height;
  for (const { node, layer, home } of dish?.parts ?? []) {
    dish.place(node, home, layer, journeys[layer], opening, lifts[layer]);
    if (node.morphTargetInfluences) dish.shape(node, opening, journeys[layer]);
    if (node.isMesh) showPose(node.material, loosened, Math.max(journeys[layer], journeys[layer + 1] ?? 0));
  }
  const offset = camera.position.clone().sub(controls.target).multiplyScalar(pullBack);
  controls.target.y += rise;
  camera.position.copy(controls.target).add(offset);
  tableShadow.mesh.visible = dish !== null;
  stayAboveTable();
  controls.update();
  camera.position.y = Math.max(camera.position.y, LOWEST_VIEW);
  camera.updateMatrixWorld();
  aimRelief(camera);
  const isReshaping = Math.abs(opening - lastOpening) > 1e-4 || isFlowing;
  if (isReshaping) tableShadow.invalidate();
  const drift = camera.matrixWorld.elements.reduce((sum, e, i) => sum + Math.abs(e - lastView.elements[i]), 0);
  const isMoving = drift > 1e-4 || isReshaping || tableShadow.outdated > 0;
  tableShadow.update();
  if (isMoving) {
    lastView.copy(camera.matrixWorld);
    lastOpening = opening;
  }
  const focusDistance = camera.position.distanceTo(controls.target) - 0.045;
  photo.render(isMoving, focusDistance);
  if (dish) studio?.update(isMoving, camera, focusDistance, opening, lampsRise);
});
