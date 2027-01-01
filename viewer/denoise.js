import { Denoiser } from 'denoiser';
import { ExternalTexture } from 'three/webgpu';
import { OIDNDenoiser } from 'three-gpu-pathtracer/webgpu';

const texelShader = (expression) => /* wgsl */ `
  @group(0) @binding(0) var a: texture_2d<f32>;
  @group(0) @binding(1) var b: texture_2d<f32>;
  @group(0) @binding(2) var result: texture_storage_2d<rgba16float, write>;
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(result))) { return; }
    let first = textureLoad(a, id.xy, 0);
    let second = textureLoad(b, id.xy, 0);
    textureStore(result, id.xy, ${expression});
  }`;

class GuidedDenoiser extends Denoiser {
  static async create(options) {
    const denoiser = new this(options);
    await denoiser.ensureEngine({ hdr: true, albedo: true, normal: true });
    return denoiser;
  }
}

const TILE_PIXELS = 512 * 512;

class Interrupted extends Error {}

/** Runs the denoiser package's guided network in the path tracer's denoising slot. */
export class StudioDenoiser extends OIDNDenoiser {
  constructor(weightsUrl) {
    super({ initUNetFromURL: () => {} });
    this.weightsUrl = weightsUrl;
    this.isRefining = false;
    this.run = 0;
    this.lastRun = Promise.resolve();
  }

  init(renderer) {
    super.init(renderer);
    const { device } = renderer.backend;
    this.network = GuidedDenoiser.create({ device, tzaUrl: this.weightsUrl, precision: 'fp16', quality: 'balanced', maxRunPixels: TILE_PIXELS, batch: 1 });
    const pipeline = (expression) => device.createComputePipeline({
      layout: 'auto', compute: { module: device.createShaderModule({ code: texelShader(expression) }), entryPoint: 'main' },
    });
    this.signNormals = pipeline('vec4f(first.rgb * 2.0 - 1.0, second.a)');
    this.restoreAlpha = pipeline('vec4f(first.rgb, second.a)');
  }

  texelwise(pipeline, a, b, result) {
    const { device } = this.renderer.backend;
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [a, b, result].map((texture, binding) => ({ binding, resource: texture.createView() })),
    }));
    pass.dispatchWorkgroups(Math.ceil(result.width / 8), Math.ceil(result.height / 8));
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  sizeTextures(width, height) {
    if (this.clean?.width === width && this.clean.height === height) return;
    const { device } = this.renderer.backend;
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    for (const name of ['normals', 'clean', 'shown']) {
      this[name]?.destroy();
      this[name] = device.createTexture({ size: [width, height], format: 'rgba16float', usage });
    }
  }

  async denoise(color, albedo, normal) {
    if (this._complete || this._running) return;
    this._running = true;
    const run = ++this.run;
    const { renderer } = this;
    const [colorTexture, albedoTexture, normalTexture] = [color, albedo, normal].map((texture) => {
      renderer.initTexture(texture);
      return renderer.backend.get(texture).texture;
    });
    const network = await this.network;
    await this.lastRun;
    if (run !== this.run) return;
    const { width, height } = colorTexture;
    this.sizeTextures(width, height);
    this.texelwise(this.signNormals, normalTexture, colorTexture, this.normals);
    const stopIfStale = () => {
      if (run !== this.run) throw new Interrupted();
    };
    const work = network.denoiseTextures({
      color: colorTexture, albedo: albedoTexture, normal: this.normals, hdr: true, output: this.clean, onProgress: stopIfStale,
    }).catch((error) => {
      if (!(error instanceof Interrupted)) throw error;
    });
    this.lastRun = work.catch(() => {});
    await work;
    if (run !== this.run) return;
    this.texelwise(this.restoreAlpha, this.clean, colorTexture, this.shown);
    this._texture ??= Object.assign(new ExternalTexture(this.shown), { image: { width, height } });
    this._running = false;
    this._complete = true;
  }

  reset() {
    this.run += 1;
    this._running = this._complete = this._failed = false;
    if (!this.isRefining) this._texture = null;
  }
}
