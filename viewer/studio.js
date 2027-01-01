import * as THREE from 'three/webgpu';
import { GenerateMeshBVHWorker } from 'three-mesh-bvh/worker';
import { PhysicalCamera } from 'three-gpu-pathtracer/src/objects/PhysicalCamera.js';
import { StudioDenoiser } from './denoise.js';
import { raise, studioLamps } from './lamps.js';
import { BlurredEnvMapGenerator, WebGPUPathTracer } from 'three-gpu-pathtracer/webgpu';

const SETTLE_MS = 350;
const DENOISED_AT = [8, 40, 200, 600];
const SHARPNESS = 1.25;
const APERTURE_MM = 3.2;

/** How much light enters each food, and how far in metres its red, green and blue travel before scattering. */
const FLESH = {
  Tomato: { share: 0.5, depth: [0.0022, 0.0004, 0.0002] },
  Onion: { share: 0.5, depth: [0.0018, 0.0012, 0.0014] },
  Pickle: { share: 0.45, depth: [0.0012, 0.0015, 0.0003] },
  Cheese: { share: 0.25, depth: [0.0024, 0.0015, 0.0005] },
  Lettuce: { share: 0.4, depth: [0.0006, 0.0010, 0.0002] },
  Sauce: { share: 0.3, depth: [0.0012, 0.0006, 0.0003] },
  Bun: { share: 0.2, depth: [0.0012, 0.0006, 0.0003] },
  Patty: { share: 0.15, depth: [0.0008, 0.0003, 0.0002] },
  Bread: { share: 0.2, depth: [0.0012, 0.0007, 0.0004] },
  Meat: { share: 0.2, depth: [0.0010, 0.0004, 0.0003] },
  Cabbage: { share: 0.3, depth: [0.0008, 0.0002, 0.0005] },
  Cucumber: { share: 0.45, depth: [0.0012, 0.0016, 0.0005] },
};

/** Light is tinted entering and again leaving, which would darken the food without a brighter surface. */
const TINTED_TWICE = 1.1;

function letLightIn(material) {
  const flesh = Object.entries(FLESH).find(([name]) => material.name.startsWith(name))?.[1];
  if (!flesh || !material.isMeshPhysicalMaterial) return;
  const deepest = Math.max(...flesh.depth);
  material.transmission = flesh.share;
  material.thickness = deepest;
  material.attenuationDistance = deepest;
  material.attenuationColor.setRGB(...flesh.depth.map((depth) => Math.exp(-deepest / depth)));
  material.scatterStrength = 1;
  material.multiscatterColor = new THREE.Color(0.995, 0.995, 0.995);
  material.color.setScalar(1 + TINTED_TWICE * flesh.share);
  material.scatterAnisotropy = 0;
}

function posedMesh(mesh) {
  const { attributes, index, morphAttributes } = mesh.geometry;
  const influences = mesh.morphTargetInfluences ?? [];
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(index.clone());
  geometry.setAttribute('uv', attributes.uv.clone());
  for (const name of ['position', 'normal']) {
    const posed = Float32Array.from(attributes[name].array);
    influences.forEach((influence, target) => {
      if (!influence) return;
      const change = morphAttributes[name][target].array;
      for (let i = 0; i < posed.length; i++) posed[i] += influence * change[i];
    });
    geometry.setAttribute(name, new THREE.BufferAttribute(posed, 3));
  }
  geometry.normalizeNormals();
  const posedCopy = new THREE.Mesh(geometry, mesh.userData.studioMaterial);
  mesh.updateWorldMatrix(true, false);
  posedCopy.applyMatrix4(mesh.matrixWorld);
  return posedCopy;
}

/** Bounces light onto the food while leaving the page's own backdrop and shadow on show. */
function unseenTable(color) {
  const table = new THREE.Mesh(new THREE.PlaneGeometry(1.8, 1.8).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color, roughness: 0.9 }));
  table.material.matte = true;
  return table;
}

/** Path traces the food on a canvas laid over the live view, revealed once the picture is clean. */
export class StudioRenderer {
  static async create(options) {
    if (!(await navigator.gpu?.requestAdapter())) return null;
    const studio = new StudioRenderer(options);
    await studio.renderer.init();
    studio.scene.environment = await new BlurredEnvMapGenerator(studio.renderer).generate(options.surroundings, 0.2, 512, 256);
    studio.tracer = new WebGPUPathTracer(studio.renderer);
    studio.tracer.setBVHWorker(GenerateMeshBVHWorker);
    Object.assign(studio.tracer, { maxBounces: 8, frameBudget: 5000000, dynamicLowRes: false, renderDelay: 0, fadeDuration: 0 });
    studio.denoiser = new StudioDenoiser(`${import.meta.env.BASE_URL}denoiser`);
    studio.tracer.setDenoiser(studio.denoiser);
    return studio;
  }

  constructor({ liveCanvas }) {
    this.renderer = new THREE.WebGPURenderer({ antialias: false, alpha: true });
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'studio';
    liveCanvas.after(this.canvas);
    this.camera = new PhysicalCamera();
    this.scene = new THREE.Scene();
    this.renderer.setClearColor('#000000', 0);
    this.table = unseenTable('#c6bab0');
    this.lamps = studioLamps({ isDisc: true });
    this.scene.add(this.table, ...this.lamps);
    this.posed = new THREE.Group();
    this.scene.add(this.posed);
    this.stillSince = performance.now();
    this.shot = null;
    this.posedAt = null;
    this.isGpuBusy = false;
  }

  serve({ model, opaque }) {
    model.traverse((node) => {
      if (!node.isMesh) return;
      const { studioMaterial } = node.userData;
      if (opaque.some((prefix) => node.name.startsWith(prefix))) studioMaterial.transmission = 0;
      else letLightIn(studioMaterial);
    });
    this.model = model;
    this.posedAt = null;
    this.hide();
  }

  resize(width, height, pixelRatio) {
    this.renderer.setPixelRatio(Math.min(pixelRatio, SHARPNESS));
    this.renderer.setSize(width, height);
    this.hide();
  }

  hide() {
    this.canvas.classList.remove('developed');
    this.stillSince = performance.now();
    if (!this.shot) return;
    this.dropUnfinishedScene();
    this.denoiser.reset();
    this.shot = null;
  }

  /** Taking in a scene blocks the page, so one that is still being built when the food moves is given up. */
  dropUnfinishedScene() {
    if (this.shot.isReady) return;
    this.tracer._sceneAbortController.abort();
    this.posedAt = null;
  }

  pose() {
    for (const mesh of this.posed.children) mesh.geometry.dispose();
    this.posed.clear();
    this.model.traverse((node) => node.isMesh && this.posed.add(posedMesh(node)));
  }

  async expose(liveCamera, focusDistance, opening, lampsRise) {
    const shot = {};
    this.shot = shot;
    const { camera, tracer } = this;
    camera.fov = liveCamera.fov;
    camera.aspect = liveCamera.aspect;
    camera.near = liveCamera.near;
    camera.far = liveCamera.far;
    camera.position.copy(liveCamera.position);
    camera.quaternion.copy(liveCamera.quaternion);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    camera.bokehSize = APERTURE_MM * focusDistance / 0.4;
    camera.focusDistance = focusDistance;
    if (this.posedAt !== opening) {
      this.pose();
      raise(this.lamps, lampsRise);
      this.posedAt = opening;
      this.scene.updateMatrixWorld(true);
      await tracer.setScene(this.scene, camera);
      if (this.shot !== shot) return;
    } else {
      tracer.updateCamera();
    }
    this.collectSamples(0);
    shot.isReady = true;
  }

  update(isMoving, liveCamera, focusDistance, opening, lampsRise) {
    if (isMoving) {
      this.hide();
      return;
    }
    if (!this.shot && performance.now() - this.stillSince > SETTLE_MS) this.expose(liveCamera, focusDistance, opening, lampsRise);
    const { shot } = this;
    if (!shot?.isReady || this.isGpuBusy) return;
    this.tracer.renderSample();
    this.waitForGpu();
    if (!this.denoiser.complete) return;
    this.canvas.classList.add('developed');
    this.collectSamples(shot.stage + 1);
  }

  /** Rays queued faster than they are traced would hold up the live view once the food moves again. */
  async waitForGpu() {
    this.isGpuBusy = true;
    await this.renderer.backend.device.queue.onSubmittedWorkDone();
    this.isGpuBusy = false;
  }

  /** Gathers samples up to the given stage's count, keeping the last clean picture on show meanwhile. */
  collectSamples(stage) {
    if (stage >= DENOISED_AT.length) return;
    this.shot.stage = stage;
    this.denoiser.isRefining = stage > 0;
    this.tracer.maxSamples = DENOISED_AT[stage];
    this.denoiser.isRefining = false;
  }
}
