import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

const LAMP_CENTER = new THREE.Vector3(-0.26, 0.5, 0.24);
const LAMP_RADIUS = 0.17;
const COLUMNS = 8, ROWS = 6;
const RAYS = COLUMNS * ROWS;
const TEXELS = 512;
const COVERED = { x: 0.2, z: -0.18, halfWidth: 0.46 };
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

const VERTEX = 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';

/** A camera that flattens the scene onto the table along the rays leaving one point of the lamp. */
function rayCamera(index) {
  const radius = LAMP_RADIUS * Math.sqrt((index + 0.5) / RAYS);
  const turn = index * GOLDEN_ANGLE;
  const x = LAMP_CENTER.x + radius * Math.cos(turn);
  const y = LAMP_CENTER.y - 0.25 * radius * Math.sin(turn);
  const z = LAMP_CENTER.z + radius * Math.sin(turn);
  const scale = 1 / COVERED.halfWidth;
  const camera = new THREE.Camera();
  camera.projectionMatrix.set(
    scale, -scale * x / y, 0, -scale * COVERED.x,
    0, -scale * z / y, scale, -scale * COVERED.z,
    0, 1, 0, 0,
    0, 0, 0, 1,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  return camera;
}

/**
 * The food's soft shadow on the table: the average of its outlines seen from points across the lamp.
 * Only a change of its shape redraws them, a few per frame.
 */
export class TableShadow {
  constructor(renderer, scene, redrawnPerFrame) {
    Object.assign(this, { renderer, scene, redrawnPerFrame });
    this.cameras = Array.from({ length: RAYS }, (_, i) => rayCamera(i));
    this.next = 0;
    this.outdated = RAYS;
    this.outlines = new THREE.WebGLRenderTarget(COLUMNS * TEXELS, ROWS * TEXELS, { format: THREE.RedFormat, depthBuffer: false });
    this.outlines.scissorTest = true;
    this.shade = new THREE.WebGLRenderTarget(TEXELS, TEXELS, { type: THREE.HalfFloatType, depthBuffer: false });
    this.solid = new THREE.MeshBasicMaterial({ color: '#ffffff', side: THREE.DoubleSide, toneMapped: false, depthTest: false });
    this.average = new FullScreenQuad(new THREE.ShaderMaterial({
      uniforms: { outlines: { value: this.outlines.texture } },
      vertexShader: VERTEX,
      fragmentShader: `uniform sampler2D outlines; varying vec2 vUv;
        void main() {
          float blocked = 0.0;
          for (int x = 0; x < ${COLUMNS}; x++) for (int y = 0; y < ${ROWS}; y++) {
            blocked += texture2D(outlines, (vec2(x, y) + vUv) / vec2(${COLUMNS}, ${ROWS})).r;
          }
          gl_FragColor = vec4(blocked / ${RAYS.toFixed(1)});
        }`,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    }));
    this.mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(2 * COVERED.halfWidth, 2 * COVERED.halfWidth).rotateX(-Math.PI / 2),
      new THREE.ShaderMaterial({
        uniforms: { shade: { value: this.shade.texture }, color: { value: new THREE.Color('#4a2f1c') }, opacity: { value: 0.42 } },
        vertexShader: 'varying vec2 vUv; void main() { vUv = vec2(uv.x, 1.0 - uv.y); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: `uniform sampler2D shade; uniform vec3 color; uniform float opacity; varying vec2 vUv;
          void main() {
            float blocked = 0.0;
            for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) {
              vec2 weight = 3.0 - abs(vec2(x, y));
              blocked += weight.x * weight.y / 81.0 * texture2D(shade, vUv + vec2(x, y) * 1.5 / ${TEXELS.toFixed(1)}).r;
            }
            gl_FragColor = vec4(color, opacity * (1.0 - pow(1.0 - min(blocked, 1.0), 1.7)));
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }`,
        transparent: true,
        depthWrite: false,
      }),
    );
    this.mesh.position.set(COVERED.x, 0, COVERED.z);
    scene.add(this.mesh);
  }

  /** Redraws every outline over the coming frames. */
  invalidate() {
    this.outdated = RAYS;
  }

  update() {
    if (this.outdated === 0) return;
    const { renderer, scene, mesh, outlines } = this;
    const wasVisible = mesh.visible;
    mesh.visible = false;
    scene.overrideMaterial = this.solid;
    for (let i = 0; i < this.redrawnPerFrame && this.outdated > 0; i++, this.outdated--) {
      const cell = [(this.next % COLUMNS) * TEXELS, Math.floor(this.next / COLUMNS) * TEXELS, TEXELS, TEXELS];
      outlines.viewport.set(...cell);
      outlines.scissor.set(...cell);
      renderer.setRenderTarget(outlines);
      renderer.render(scene, this.cameras[this.next]);
      this.next = (this.next + 1) % RAYS;
    }
    scene.overrideMaterial = null;
    mesh.visible = wasVisible;
    renderer.setRenderTarget(this.shade);
    this.average.render(renderer);
    renderer.setRenderTarget(null);
  }
}
