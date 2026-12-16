// Offscreen stability study. Run with Node from this checkout using the optional tools dependencies.
// Output is a sequence relative to the engine's own held pose, not ground-truth error or FPS.
const fs = require("node:fs"),
  path = require("node:path"),
  ts = require("typescript"),
  assert = require("node:assert/strict");
const test = process.argv[2] ?? "Kitchen";
if (!["Kitchen", "Wine", "Loft", "Still", "Camera", "Lion"].includes(test))
  throw new Error(
    "Unknown scene. Choose Kitchen, Wine, Loft, Still, Camera or Lion.",
  );
const ae = !process.argv.includes("--fixed");
const runType = test === "Wine" ? "study" : "base";
const root = path.resolve(__dirname, "..");
const out = path.join(root, "artifacts", test, ae ? "auto" : "fixed");
fs.mkdirSync(out, { recursive: true });
// Load the local TypeScript graph including Vite ?raw WGSL imports without a dev server.
function read(name) {
  return fs.readFileSync(path.join(root, name), "utf8");
}
const cache = {};
function use(name) {
  if (!name.startsWith("src/")) return require(name);
  if (name.endsWith("?raw")) return { default: read(name.slice(0, -4)) };
  if (name in cache) return cache[name];
  const mod = {};
  cache[name] = mod;
  const js = ts.transpileModule(read(name + ".ts"), {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText;
  new Function("require", "exports", js)(
    (n) =>
      n === "@pmndrs/upscaler/core"
        ? cache.core
        : n.startsWith(".")
          ? use(
              path.posix.normalize(
                path.posix.join(path.posix.dirname(name), n),
              ),
            )
          : require(n),
    mod,
  );
  return mod;
}
async function run() {
  const { create, globals } = await import("webgpu");
  Object.assign(globalThis, globals);
  const api = create([]);
  const a = await api.requestAdapter({ powerPreference: "high-performance" });
  if (!a) throw new Error("No native WebGPU adapter");
  const d = await a.requestDevice({
    requiredFeatures: Array.from(a.features).filter(
      (n) => n !== "core-features-and-limits",
    ),
    requiredLimits: {
      maxStorageBuffersPerShaderStage: a.limits.maxStorageBuffersPerShaderStage,
      maxStorageTexturesPerShaderStage:
        a.limits.maxStorageTexturesPerShaderStage,
      maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize,
      maxBufferSize: a.limits.maxBufferSize,
    },
  });
  let fails = 0;
  d.addEventListener("uncapturederror", (e) => {
    if (fails++ < 3) console.log("GPU error", e.error.message.slice(0, 1000));
  });
  console.log("Native WebGPU", a.info.vendor, a.info.architecture, test);
  cache.core = await import("@pmndrs/upscaler/core");
  const T = use("three/webgpu");
  const { HybridGaussianPtEngine } = use(
      "src/experiments/hybridGaussianPtEngine",
    ),
    { buildGaussianProxyFromScene } = use("src/proxy/meshToGaussianProxy");
  const { LabPipelines } = use("src/pipelines/labPipelines");
  const eng = new HybridGaussianPtEngine(d);
  const [w, h] = [1600, 900];
  Object.defineProperty(navigator, "gpu", { value: api });
  globalThis.self = {
    requestAnimationFrame() {
      return 0;
    },
    cancelAnimationFrame() {},
  };
  const canvas = {
    width: w,
    height: h,
    style: {},
    addEventListener() {},
    removeEventListener() {},
    setAttribute() {},
  };
  const target = d.createTexture({
    size: [w, h],
    format: api.getPreferredCanvasFormat(),
    usage:
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.TEXTURE_BINDING,
  });
  const ctx = {
    canvas,
    configure() {},
    unconfigure() {},
    getCurrentTexture() {
      return target;
    },
  };
  const renderer = new T.WebGPURenderer({
    device: d,
    canvas,
    context: ctx,
    antialias: true,
    trackTimestamp: true,
  });
  await renderer.init();
  renderer.setSize(w, h, false);
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1;

  const lab = new LabPipelines(renderer, { enableNeuralTextures: false });
  lab.setSize(w, h);
  lab.setToneMapper("preview");
  lab.setMicroDetailStrength(0);
  const loft = test === "Loft" || test === "Wine";
  // Adapt only the lab's local glTF files and textures for a native canvas.
  const { createCanvas, loadImage, ImageData } = require("@napi-rs/canvas");
  const { GLTFLoader } = require("three/addons/loaders/GLTFLoader.js");
  const publicFile = (url) => {
    if (!url.startsWith("/assets/") || url.includes("..") || url.includes("\\"))
      throw Error(url);
    return path.join(root, "public", url);
  };
  globalThis.ImageData = ImageData;
  const doc = {
    createElement(type) {
      if (type === "canvas") return createCanvas(2, 2);
      throw Error(type);
    },
  };
  globalThis.document = doc;
  globalThis.window = {
    location: {
      search: runType === "study" ? "?sr=off&study=wine" : "?sr=off",
    },
  };
  T.FileLoader.prototype.load = function (url, onLoad, onProgress, onError) {
    const f = publicFile(url);
    fs.readFile(f, (err, b) =>
      err
        ? onError(err)
        : onLoad(
            this.responseType === "arraybuffer"
              ? b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
              : b.toString(),
          ),
    );
  };
  GLTFLoader.prototype.loadAsync = async function (url) {
    const json = fs.readFileSync(publicFile(url), "utf8");
    return this.parseAsync(json, url.substring(0, url.lastIndexOf("/") + 1));
  };
  T.TextureLoader.prototype.load = function (url, onLoad, onProgress, onError) {
    const tex = new T.DataTexture();
    tex.flipY = true;
    tex.generateMipmaps = true;
    tex.minFilter = T.LinearMipmapLinearFilter;
    tex.magFilter = T.LinearFilter;
    const f = publicFile(url);
    const done = loadImage(f)
      .then((img) => {
        const size = 4096;
        const sc = Math.min(1, size / Math.max(img.width, img.height));
        const can = createCanvas(
          Math.round(img.width * sc),
          Math.round(img.height * sc),
        );
        const g = can.getContext("2d");
        g.drawImage(img, 0, 0, can.width, can.height);
        tex.image = can;
        tex.needsUpdate = true;
        onLoad(tex);
      })
      .catch((err) => (onError ? onError(err) : console.log(err.message)));
    return tex;
  };
  eng.prepareUpscaler(w, h, "tsr-quality");
  const handle = await (loft
    ? use("src/scenes/sunlitLoftScene").loadSunlitLoftScene()
    : test === "Camera"
      ? use("src/scenes/leicaHeroScene").loadLeicaHeroScene()
      : test === "Lion"
        ? use("src/scenes/lionStudioScene").loadLionStudioScene()
        : test === "Kitchen"
          ? use("src/scenes/kitchenOrbitScene").loadKitchenOrbitScene()
          : use("src/scenes/stillLifeStudioScene").loadStillLifeStudioScene());
  const { scene } = handle;
  scene.traverse((o) => {
    if (o.isMesh)
      for (const m of Array.isArray(o.material) ? o.material : [o.material])
        for (const [key, t] of Object.entries(m)) {
          if (!t?.isTexture || !t.image?.getContext) continue;
          const i = t.image;
          if (!ArrayBuffer.isView(i.data))
            i.data = new Uint8Array(
              i
                .getContext("2d")
                .getImageData(0, 0, i.width, i.height).data.buffer,
            );
          if (!(t instanceof T.DataTexture)) {
            const n = new T.DataTexture().copy(t);
            n.needsUpdate = true;
            m[key] = n;
          } else t.needsUpdate = true;
        }
  });
  console.log("scene loaded", handle.name);
  const preset = handle.cameraPresets[test === "Wine" ? 5 : 0];
  const camera = new T.PerspectiveCamera(preset.fov, w / h, 0.05, 60);
  camera.coordinateSystem = T.WebGPUCoordinateSystem;
  camera.position.set(...preset.position);
  camera.lookAt(...preset.target);
  camera.updateMatrixWorld(true);
  camera.updateProjectionMatrix();
  const hierarchy = buildGaussianProxyFromScene(scene, 4096, true);
  eng.uploadSceneAndProxy(
    scene,
    hierarchy,
    handle.dynamicBlockers ?? handle.dynamicBlocker,
  );
  console.log("atlas", eng.atlasTexCount);
  eng.setInteriorAperture(handle.interiorAperture ?? null);
  const env = use("src/experiments/hdriEnvMap");
  const envfile = loft
    ? "kloofendal_48d_partly_cloudy_puresky_4k"
    : ["Camera", "Lion"].includes(test)
      ? "studio_small_08_2k"
      : "studio_country_hall_4k";
  const b = fs.readFileSync(publicFile("/assets/" + envfile + ".hdr"));
  const envMap = env.parseRadianceHDR(
    b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength),
    envfile,
    test === "Kitchen" || test === "Still" ? Math.PI / 2 : 0,
  );
  eng.setHdriEnv(envMap);
  scene.environment = env.createThreeEnvTextureFromHdri(envMap);
  scene.background = scene.environment;
  scene.backgroundIntensity = scene.environmentIntensity = loft ? 2.35 : 1;
  const { hybridDefaults } = use("src/pipelines/hybridSettings");
  const { QUALITY_TIERS } = use("src/experiments/hardwareGovernor");
  const settings = {
    ...hybridDefaults(QUALITY_TIERS.ultra, test === "Kitchen"),
    hdriExposure: loft ? 2.35 : 1,
    maxPathBounces: 6,
  };
  await eng.ready;
  console.log("Pipelines ready", Math.round(eng.pipelineCompileMs));
  const frame = (present = true) =>
    lab.renderHybridGaussianPt(
      handle,
      camera,
      eng,
      settings,
      new T.Color(0x040508),
      0,
      null,
      present,
    );
  const idle = async () => {
    await d.queue.onSubmittedWorkDone();
    await new Promise((f) => setImmediate(f));
    assert.equal(fails, 0);
  };
  const pix = async () => {
    const buffer = d.createBuffer({
      size: w * h * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const cmd = d.createCommandEncoder();
    cmd.copyTextureToBuffer(
      { texture: target },
      { buffer, bytesPerRow: w * 4 },
      [w, h],
    );
    d.queue.submit([cmd.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(buffer.getMappedRange()).slice();
    buffer.unmap();
    buffer.destroy();
    return pixels;
  };
  const advance = async (n) => {
    for (let k = 1; k <= n; k++) {
      frame(false);
      if (k % 6 === 0) await idle();
    }
    await idle();
  };
  Object.assign(settings, {
    enableCaustics: false,
    enableGlassDoubling: false,
    enableAutoExposure: ae,
    enableGodRays: loft,
    lensRadius: preset.lens?.radius ?? 0.0023,
    afLensScale: 1,
    afSnapImmediate: true,
  });
  console.log("presets", handle.cameraPresets.map((x) => x.name).join(","));
  let tris = 0;
  scene.traverse((o) => {
    if (o.isMesh)
      tris +=
        (o.geometry.index?.count ?? o.geometry.attributes.position.count) / 3;
  });
  console.log("triangles", tris);

  const focus = new T.Vector3(...preset.target);
  const finalPos = new T.Vector3(...preset.position);
  if (test === "Kitchen") finalPos.set(-0.444, 0.3396, 0.4315);
  const radiusVec = finalPos.sub(focus);
  const axis = new T.Vector3(0, 1, 0);
  const setAngle = (angle) => {
    camera.position.copy(radiusVec).applyAxisAngle(axis, angle).add(focus);
    camera.lookAt(focus);
    camera.updateMatrixWorld(true);
    camera.updateProjectionMatrix();
    settings.dofFocusDist = radiusVec.length();
  };
  setAngle(-Math.PI / 8);
  eng.resetHistory();
  frame();
  settings.afSnapImmediate = false;
  await advance(96);
  for (let i = 1; i <= 48; i++) {
    setAngle(((i / 48 - 1) * Math.PI) / 8);
    frame();
    if (i % 8 === 0) await idle();
  }
  // Frame zero lands on the final pose. The next frame is the first with no camera movement.
  const readFrames = [0, 1, 4, 8, 16, 32, 64, 96, 128];
  const shots = [];
  const bgra = api.getPreferredCanvasFormat().startsWith("bgra");
  for (let i = 0; i <= 128; i++) {
    if (i > 0) frame();
    if (i % 8 === 0) await idle();
    if (readFrames.includes(i)) shots.push(await pix());
  }
  const anchor = shots[shots.length - 1];
  function changes(ref, im) {
    let total = 0,
      gt = 0,
      n = 0,
      dist = new Uint32Array(256);
    for (let i = 0; i < ref.length; i += 4) {
      const v = Math.abs(
        (bgra ? 0.0722 : 0.2126) * (ref[i] - im[i]) +
          0.7152 * (ref[i + 1] - im[i + 1]) +
          (bgra ? 0.2126 : 0.0722) * (ref[i + 2] - im[i + 2]),
      );
      total += v;
      if (v >= 8) gt++;
      n++;
      dist[Math.round(v)]++;
    }
    let tally = 0,
      p95 = 0,
      p99 = 0;
    for (let j = 0; j < dist.length; j++) {
      tally += dist[j];
      if (tally < n * 0.95) p95 = j + 1;
      if (tally < n * 0.99) p99 = j + 1;
    }
    return {
      mae: +(total / n).toFixed(3),
      p95,
      p99,
      percent8: +((100 * gt) / n).toFixed(3),
    };
  }
  const results = readFrames.map((k, i) => ({
    frame: k,
    ...changes(anchor, shots[i]),
  }));
  const info = {
    scene: test,
    autoExposure: ae,
    adapter: a.info?.architecture,
    width: w,
    height: h,
    results,
  };
  fs.writeFileSync(
    out + "/" + test + "-check.json",
    JSON.stringify(info, null, 2),
  );
  console.log(
    test,
    JSON.stringify(
      results.filter((row) => [0, 1, 8, 32, 96].includes(row.frame)),
    ),
  );
  for (const i of [1, shots.length - 1]) {
    const im = createCanvas(w, h),
      g = im.getContext("2d"),
      data = g.createImageData(w, h);
    data.data.set(shots[i]);
    if (bgra)
      for (let j = 0; j < w * h * 4; j += 4) {
        const v = data.data[j];
        data.data[j] = data.data[j + 2];
        data.data[j + 2] = v;
      }
    g.putImageData(data, 0, 0);
    fs.writeFileSync(
      out + "/" + test + "-stop-" + readFrames[i] + ".png",
      im.toBuffer("image/png"),
    );
  }
  assert.equal(fails, 0);
  eng.dispose();
  d.destroy();
}
run()
  .then(() => process.exit(0))
  .catch((e) => {
    console.error(e.stack || e);
    process.exit(1);
  });
