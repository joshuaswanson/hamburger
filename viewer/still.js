import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

const VERTEX = 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const SAMPLES = 96;
const LENS_RADIUS = 0.0016;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

const onDisc = (index, count) => {
  const radius = Math.sqrt((index + 0.5) / count);
  return [radius * Math.cos(index * GOLDEN_ANGLE), radius * Math.sin(index * GOLDEN_ANGLE)];
};

/** Averages many renders with a jittered lens while nothing moves, converging on a photographic still. */
export class PhotoRenderer {
  constructor(renderer, scene, camera) {
    Object.assign(this, { renderer, scene, camera });
    this.sample = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    const blendable = renderer.extensions.has('EXT_float_blend') ? THREE.FloatType : THREE.HalfFloatType;
    this.average = new THREE.WebGLRenderTarget(1, 1, { type: blendable, depthBuffer: false });
    this.count = 0;
    this.blend = new FullScreenQuad(new THREE.ShaderMaterial({
      uniforms: { image: { value: this.sample.texture } },
      vertexShader: VERTEX,
      fragmentShader: `uniform sampler2D image; varying vec2 vUv;
        void main() { gl_FragColor = min(texture2D(image, vUv), vec4(vec3(12.0), 1.0)); }`,
      blending: THREE.CustomBlending,
      blendSrc: THREE.ConstantAlphaFactor,
      blendDst: THREE.OneMinusConstantAlphaFactor,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    }));
    this.develop = new FullScreenQuad(new THREE.ShaderMaterial({
      uniforms: { image: { value: this.average.texture } },
      vertexShader: VERTEX,
      fragmentShader: `uniform sampler2D image; varying vec2 vUv;
        void main() {
          vec4 premultiplied = texture2D(image, vUv);
          gl_FragColor = vec4(premultiplied.rgb / max(premultiplied.a, 1e-4), premultiplied.a);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
          gl_FragColor.rgb *= gl_FragColor.a;
        }`,
      depthTest: false,
      depthWrite: false,
    }));
  }

  resize() {
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.sample.setSize(size.x, size.y);
    this.average.setSize(size.x, size.y);
    this.count = 0;
  }

  render(isMoving, focusDistance) {
    if (isMoving) this.count = 0;
    if (this.count >= SAMPLES) return;
    const { renderer, scene, camera } = this;
    const position = camera.position.clone();
    const rotation = camera.quaternion.clone();
    if (this.count > 0) {
      const [x, y] = onDisc(this.count, SAMPLES);
      const lens = LENS_RADIUS * focusDistance / 0.4;
      const focus = new THREE.Vector3(0, 0, -focusDistance).applyQuaternion(rotation).add(position);
      camera.position.add(new THREE.Vector3(x * lens, y * lens, 0).applyQuaternion(rotation));
      camera.lookAt(focus);
    }
    camera.updateMatrixWorld();
    const { width, height } = this.sample;
    if (this.count > 0) {
      const halton = (index, base) => {
        let result = 0;
        for (let f = 1 / base, i = index; i > 0; i = Math.floor(i / base), f /= base) result += f * (i % base);
        return result - 0.5;
      };
      camera.setViewOffset(width, height, halton(this.count, 2), halton(this.count, 3), width, height);
    }
    renderer.setRenderTarget(this.sample);
    renderer.render(scene, camera);
    if (this.count > 0) camera.clearViewOffset();
    camera.position.copy(position);
    camera.quaternion.copy(rotation);

    const autoClear = renderer.autoClear;
    renderer.autoClear = false;
    this.blend.material.blendAlpha = 1 / (this.count + 1);
    renderer.setRenderTarget(this.average);
    this.blend.render(renderer);
    renderer.setRenderTarget(null);
    this.develop.render(renderer);
    renderer.autoClear = autoClear;
    this.count += 1;
  }
}
