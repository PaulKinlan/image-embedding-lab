import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { describe, test } from "node:test";
import { promisify } from "node:util";
import {
  cosineSim,
  fitToSquare,
  imgDims,
  makeTiles,
  meanPoolVectors,
  meanStd,
  poolEmbedding,
  renderTransform,
  TRANSFORMS,
  VARIANTS,
} from "../lib/experiment.mjs";
import * as gemma4Lib from "../lib/gemma4.mjs";
import { normalizeVector, slerp } from "../lib/vector-viz.mjs";
import { bar, color, MODELS, pairFloor, parseArgs, pctOf } from "../cli.mjs";

const execFileAsync = promisify(execFile);
const REPO_ROOT = new URL("..", import.meta.url);

// Pure-JS RGBA canvas helper so tests run cleanly without native node-canvas binaries.
function createTestCanvas(width, height) {
  const data = new Uint8ClampedArray(width * height * 4);
  let fillStyle = "#000000";
  let tx = 0;
  let ty = 0;
  const stack = [];
  const parseColor = (css) => {
    if (css.startsWith("#") && css.length === 7) {
      return [
        parseInt(css.slice(1, 3), 16),
        parseInt(css.slice(3, 5), 16),
        parseInt(css.slice(5, 7), 16),
      ];
    }
    const m = /rgb\((\d+),\s*(\d+),\s*(\d+)\)/.exec(css);
    return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : [0, 0, 0];
  };
  const ctx = {
    imageSmoothingEnabled: true,
    get fillStyle() { return fillStyle; },
    set fillStyle(v) { fillStyle = v; },
    save() { stack.push({ tx, ty, fillStyle }); },
    restore() {
      const s = stack.pop();
      if (s) { tx = s.tx; ty = s.ty; fillStyle = s.fillStyle; }
    },
    translate(dx, dy) { tx += dx; ty += dy; },
    rotate() {},
    scale() {},
    fillRect(x, y, w, h) {
      const [r, g, b] = parseColor(fillStyle);
      const x0 = Math.max(0, Math.floor(x + tx));
      const y0 = Math.max(0, Math.floor(y + ty));
      const x1 = Math.min(width, Math.ceil(x + tx + w));
      const y1 = Math.min(height, Math.ceil(y + ty + h));
      for (let yy = y0; yy < y1; yy++) {
        for (let xx = x0; xx < x1; xx++) {
          const o = (yy * width + xx) * 4;
          data[o] = r; data[o + 1] = g; data[o + 2] = b; data[o + 3] = 255;
        }
      }
    },
    drawImage(src, sx, sy, sw, sh, dx, dy, dw, dh) {
      const sdata = src._data;
      const dstX0 = Math.round(dx + tx);
      const dstY0 = Math.round(dy + ty);
      const dstW = Math.round(dw);
      const dstH = Math.round(dh);
      for (let yy = 0; yy < dstH; yy++) {
        const py = dstY0 + yy;
        if (py < 0 || py >= height) continue;
        const srcY = Math.min(src.height - 1, Math.max(0, Math.floor(sy + (yy / dstH) * sh)));
        for (let xx = 0; xx < dstW; xx++) {
          const px = dstX0 + xx;
          if (px < 0 || px >= width) continue;
          const srcX = Math.min(src.width - 1, Math.max(0, Math.floor(sx + (xx / dstW) * sw)));
          const so = (srcY * src.width + srcX) * 4;
          const do2 = (py * width + px) * 4;
          data[do2] = sdata[so];
          data[do2 + 1] = sdata[so + 1];
          data[do2 + 2] = sdata[so + 2];
          data[do2 + 3] = sdata[so + 3];
        }
      }
    },
    getImageData(x, y, w, h) {
      const out = new Uint8ClampedArray(w * h * 4);
      for (let yy = 0; yy < h; yy++) {
        const so = ((y + yy) * width + x) * 4;
        out.set(data.subarray(so, so + w * 4), yy * w * 4);
      }
      return { width: w, height: h, data: out };
    },
    putImageData(im, x, y) {
      for (let yy = 0; yy < im.height; yy++) {
        const do2 = ((y + yy) * width + x) * 4;
        data.set(im.data.subarray(yy * im.width * 4, (yy + 1) * im.width * 4), do2);
      }
    },
  };
  return { width, height, _data: data, getContext: () => ctx };
}

describe("lib/experiment.mjs", () => {
  test("imgDims prefers naturalWidth/naturalHeight and falls back to width/height", () => {
    assert.deepEqual(imgDims({ naturalWidth: 640, naturalHeight: 480, width: 100, height: 100 }), { w: 640, h: 480 });
    assert.deepEqual(imgDims({ width: 320, height: 240 }), { w: 320, h: 240 });
  });

  test("fitToSquare handles 1x1 source without out-of-bounds NaN reads", () => {
    const px = { width: 1, height: 1, data: new Uint8ClampedArray([42, 128, 210, 255]) };
    const out = fitToSquare(px, 16);
    assert.equal(out.width, 16);
    assert.equal(out.height, 16);
    for (let i = 0; i < out.data.length; i += 4) {
      assert.equal(out.data[i], 42);
      assert.equal(out.data[i + 1], 128);
      assert.equal(out.data[i + 2], 210);
      assert.equal(out.data[i + 3], 255);
    }
  });

  test("makeTiles returns source unchanged for grid<=1 and grid*grid tiles for grid>1", () => {
    const src = createTestCanvas(64, 64);
    assert.deepEqual(makeTiles(src, 1, createTestCanvas, 32), [src]);
    const tiles = makeTiles(src, 2, createTestCanvas, 32);
    assert.equal(tiles.length, 4);
    for (const tile of tiles) {
      assert.equal(tile.width, 32);
      assert.equal(tile.height, 32);
    }
  });

  test("poolEmbedding mean-pools 3D token tensors and L2-normalizes", () => {
    const pooled2d = poolEmbedding(new Float32Array([3, 4]), [1, 2]);
    assert.ok(Math.abs(pooled2d[0] - 0.6) < 1e-6);
    assert.ok(Math.abs(pooled2d[1] - 0.8) < 1e-6);

    // Two tokens: [1, 0] and [0, 1] -> mean [0.5, 0.5] -> normalized [1/sqrt(2), 1/sqrt(2)]
    const pooled3d = poolEmbedding(new Float32Array([1, 0, 0, 1]), [1, 2, 2]);
    const invSqrt2 = Math.SQRT1_2;
    assert.ok(Math.abs(pooled3d[0] - invSqrt2) < 1e-6);
    assert.ok(Math.abs(pooled3d[1] - invSqrt2) < 1e-6);
  });

  test("meanPoolVectors averages vectors into unit vector and rejects empty input", () => {
    const avg = meanPoolVectors([
      new Float64Array([1, 0]),
      new Float64Array([0, 1]),
    ]);
    assert.ok(Math.abs(cosineSim(avg, new Float64Array([1, 1])) - 1) < 1e-9);
    assert.throws(() => meanPoolVectors([]), /at least one vector/i);
  });

  test("meanStd ignores null/NaN and computes sample standard deviation", () => {
    assert.deepEqual(meanStd([]), { mean: null, std: null, n: 0 });
    assert.deepEqual(meanStd([null, Number.NaN]), { mean: null, std: null, n: 0 });
    const single = meanStd([0.5]);
    assert.equal(single.mean, 0.5);
    assert.equal(single.std, 0);
    assert.equal(single.n, 1);

    const stats = meanStd([2, 4, 4, 4, 5, 5, 7, 9, null]);
    assert.equal(stats.n, 8);
    assert.equal(stats.mean, 5);
    assert.ok(Math.abs(stats.std - Math.sqrt(32 / 7)) < 1e-9);
  });

  test("renderTransform applies pixel effects (grayscale, occlude, seeded patch shuffle)", () => {
    const src = createTestCanvas(32, 32);
    const sctx = src.getContext("2d");
    sctx.fillStyle = "rgb(200, 40, 20)";
    sctx.fillRect(0, 0, 16, 32);
    sctx.fillStyle = "rgb(20, 40, 200)";
    sctx.fillRect(16, 0, 16, 32);

    const grayCanvas = createTestCanvas(32, 32);
    renderTransform(grayCanvas.getContext("2d"), src, { gray: true }, 32);
    const gd = grayCanvas.getContext("2d").getImageData(4, 16, 1, 1).data;
    assert.equal(gd[0], gd[1]);
    assert.equal(gd[1], gd[2]);

    const occCanvas = createTestCanvas(32, 32);
    renderTransform(occCanvas.getContext("2d"), src, { occlude: 0.5 }, 32);
    const center = occCanvas.getContext("2d").getImageData(16, 16, 1, 1).data;
    assert.deepEqual([center[0], center[1], center[2]], [127, 127, 127]);

    const sh1 = createTestCanvas(32, 32);
    const sh2 = createTestCanvas(32, 32);
    renderTransform(sh1.getContext("2d"), src, { shuffle: 4, shuffleSeed: 123 }, 32);
    renderTransform(sh2.getContext("2d"), src, { shuffle: 4, shuffleSeed: 123 }, 32);
    assert.deepEqual(
      sh1.getContext("2d").getImageData(0, 0, 32, 32).data,
      sh2.getContext("2d").getImageData(0, 0, 32, 32).data,
    );
    assert.equal(VARIANTS.length, 4);
    assert.ok(TRANSFORMS.length >= 20);
  });
});

describe("lib/gemma4.mjs", () => {
  test("gemma4TargetSize produces dimensions divisible by 48 within patch budget", () => {
    const { height, width } = gemma4Lib.gemma4TargetSize(1080, 1920);
    assert.equal(height % 48, 0);
    assert.equal(width % 48, 0);
    const patches = (height / 16) * (width / 16);
    assert.ok(patches <= 280 * 9);
    assert.ok(width > height);

    const extreme = gemma4Lib.gemma4TargetSize(10, 10000);
    assert.equal(extreme.height, 48);
    assert.equal(extreme.width % 48, 0);

    assert.throws(() => gemma4Lib.gemma4TargetSize(0, 100), /positive/i);
    assert.throws(() => gemma4Lib.gemma4TargetSize(-10, 100), /positive/i);
  });

  test("resizeBilinear preserves solid color including 1x1 inputs", () => {
    const onePx = { width: 1, height: 1, data: new Uint8ClampedArray([10, 20, 30, 255]) };
    const resized = gemma4Lib.resizeBilinear(onePx, 8, 6);
    assert.equal(resized.width, 8);
    assert.equal(resized.height, 6);
    assert.deepEqual([...resized.data.slice(0, 4)], [10, 20, 30, 255]);
    assert.deepEqual([...resized.data.slice(-4)], [10, 20, 30, 255]);
  });

  test("gemma4Patchify outputs channel-last [0,1] patches and (col,row) BigInt position IDs", () => {
    const w = 32, h = 16;
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 4;
        data[o] = x < 16 ? 255 : 0;
        data[o + 1] = x < 16 ? 0 : 255;
        data[o + 2] = 0;
        data[o + 3] = 255;
      }
    }
    const { pixelValues, positionIds, seq } = gemma4Lib.gemma4Patchify({ width: w, height: h, data });
    assert.equal(seq, 2);
    assert.equal(pixelValues.length, 2 * 16 * 16 * 3);
    assert.deepEqual([...positionIds], [0n, 0n, 1n, 0n]);
    assert.equal(pixelValues[0], 1);
    assert.equal(pixelValues[1], 0);
    const secondPatchStart = 16 * 16 * 3;
    assert.equal(pixelValues[secondPatchStart], 0);
    assert.equal(pixelValues[secondPatchStart + 1], 1);
  });

  test("gemma4Embed feeds ONNX tensors with expected shapes and returns unit-norm embedding", async () => {
    let capturedFeeds = null;
    class FakeTensor {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
    }
    const fakeSession = {
      outputNames: ["image_features"],
      async run(feeds) {
        capturedFeeds = feeds;
        return {
          image_features: {
            dims: [1, 2, 4],
            data: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]),
          },
        };
      },
    };
    const rgba = { width: 48, height: 48, data: new Uint8ClampedArray(48 * 48 * 4).fill(128) };
    const emb = await gemma4Lib.gemma4Embed(fakeSession, { Tensor: FakeTensor }, rgba);
    assert.ok(capturedFeeds);
    assert.equal(capturedFeeds.pixel_values.type, "float32");
    assert.equal(capturedFeeds.pixel_values.dims[0], 1);
    assert.equal(capturedFeeds.pixel_values.dims[2], 768);
    assert.equal(capturedFeeds.pixel_position_ids.type, "int64");
    assert.deepEqual(capturedFeeds.pixel_position_ids.dims, [1, capturedFeeds.pixel_values.dims[1], 2]);
    assert.equal(emb.length, 4);
    assert.ok(Math.abs(emb[0] - Math.SQRT1_2) < 1e-6);
    assert.ok(Math.abs(emb[1] - Math.SQRT1_2) < 1e-6);
  });
});

describe("lib/vector-viz.mjs edge cases", () => {
  test("normalizeVector handles empty vector and slerp handles identical vectors", () => {
    assert.equal(normalizeVector(new Float64Array(0), "zscore").length, 0);
    const v = new Float64Array([1, 0, 0]);
    const out = slerp(v, v, 0.5);
    assert.ok(Math.abs(cosineSim(out, v) - 1) < 1e-9);
  });
});

describe("cli.mjs", () => {
  test("parseArgs parses options, defaults, and rejects malformed flags", () => {
    const defaults = parseArgs(["node", "cli.mjs", "a.jpg", "b.jpg"]);
    assert.deepEqual(defaults.files, ["a.jpg", "b.jpg"]);
    assert.equal(defaults.model, "clip");
    assert.equal(defaults.limit, Infinity);
    assert.equal(defaults.tiles, 1);
    assert.equal(defaults.json, false);
    assert.equal(defaults.help, false);

    const parsed = parseArgs([
      "node",
      "cli.mjs",
      "-m",
      "siglip384",
      "--limit",
      "3",
      "--tiles",
      "2",
      "--json",
      "-v",
      "img.jpg",
    ]);
    assert.equal(parsed.model, "siglip384");
    assert.equal(parsed.limit, 3);
    assert.equal(parsed.tiles, 2);
    assert.equal(parsed.json, true);
    assert.equal(parsed.verbose, true);
    assert.deepEqual(parsed.files, ["img.jpg"]);

    assert.equal(parseArgs(["node", "cli.mjs", "--help"]).help, true);
    assert.throws(() => parseArgs(["node", "cli.mjs", "--model"]), /Missing value/i);
    assert.throws(() => parseArgs(["node", "cli.mjs", "--limit", "0"]), /Invalid --limit/i);
    assert.throws(() => parseArgs(["node", "cli.mjs", "--tiles", "abc"]), /Invalid --tiles/i);
  });

  test("formatting and baseline floor helpers", () => {
    assert.equal(bar(50, 10), "█████░░░░░");
    assert.equal(color(95), "\x1b[32m");
    assert.equal(color(75), "\x1b[33m");
    assert.equal(color(50), "\x1b[31m");
    assert.equal(pctOf(null), "—");
    assert.equal(pctOf(0.876), "88");

    const floor = pairFloor([
      new Float64Array([1, 0]),
      new Float64Array([0, 1]),
      new Float64Array([1, 0]),
    ]);
    assert.equal(floor.n, 3);
    assert.ok(Math.abs(floor.mean - 1 / 3) < 1e-9);
    assert.equal(floor.p95, 1);
    assert.ok("clip-l" in MODELS && "siglip384" in MODELS);
  });

  test("CLI subprocess supports --help and rejects missing files or unknown models", async () => {
    const cliPath = new URL("cli.mjs", REPO_ROOT).pathname;
    const { stdout } = await execFileAsync(process.execPath, [cliPath, "--help"]);
    assert.match(stdout, /Usage: node cli\.mjs/);
    assert.match(stdout, /siglip384/);

    await assert.rejects(
      execFileAsync(process.execPath, [cliPath]),
      (err) => err.code === 1 && /no image files/i.test(err.stderr),
    );
    await assert.rejects(
      execFileAsync(process.execPath, [cliPath, "x.jpg", "--model", "nope"]),
      (err) => err.code === 1 && /unknown model/i.test(err.stderr),
    );
  });
});

describe("gemma4.js browser helper", () => {
  test("exposes window.__gemma4, streams fetchWithProgress, and runs loadGemma4 + embedGemma4", async () => {
    const prevWindow = globalThis.window;
    const prevOrt = globalThis.ort;
    const prevFetch = globalThis.fetch;

    const progressEvents = [];
    const fakeSession = {
      inputNames: ["pixel_values", "pixel_position_ids"],
      outputNames: ["image_features"],
      async run() {
        return {
          image_features: {
            dims: [2, 4],
            data: new Float32Array([3, 4, 0, 0, 3, 4, 0, 0]),
          },
        };
      },
    };
    const fakeOrt = {
      env: { wasm: { wasmPaths: "" } },
      Tensor: class {
        constructor(type, data, dims) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
      },
      InferenceSession: {
        async create() {
          return fakeSession;
        },
      },
    };

    const windowObj = {};
    globalThis.window = windowObj;
    globalThis.ort = fakeOrt;
    globalThis.fetch = async (url) => {
      if (url.endsWith("404")) return { ok: false, status: 404 };
      if (url.endsWith(".onnx")) {
        return { ok: true, status: 200, async arrayBuffer() { return new Uint8Array([1, 2, 3]).buffer; } };
      }
      const chunks = [new Uint8Array([10, 20]), new Uint8Array([30, 40, 50])];
      let idx = 0;
      return {
        ok: true,
        status: 200,
        headers: { get: () => "5" },
        body: {
          getReader() {
            return {
              async read() {
                if (idx < chunks.length) return { done: false, value: chunks[idx++] };
                return { done: true, value: undefined };
              },
            };
          },
        },
      };
    };

    try {
      await import("../gemma4.js");

      assert.ok(windowObj.__gemma4);
      assert.equal(windowObj.__gemma4.isLoaded(), false);

      const buf = await windowObj.__gemma4.fetchWithProgress("https://example.test/weights.bin", (loaded, total) => {
        progressEvents.push({ loaded, total });
      });
      assert.deepEqual([...new Uint8Array(buf)], [10, 20, 30, 40, 50]);
      assert.deepEqual(progressEvents, [
        { loaded: 2, total: 5 },
        { loaded: 5, total: 5 },
      ]);
      await assert.rejects(windowObj.__gemma4.fetchWithProgress("https://example.test/404"), /HTTP 404/);

      const loadedSession = await windowObj.__gemma4.loadGemma4();
      assert.equal(loadedSession, fakeSession);
      assert.equal(windowObj.__gemma4.isLoaded(), true);

      const canvas = createTestCanvas(48, 48);
      const vec = await windowObj.__gemma4.embedGemma4(canvas);
      assert.equal(vec.length, 4);
      assert.ok(Math.abs(vec[0] - 0.6) < 1e-6);
      assert.ok(Math.abs(vec[1] - 0.8) < 1e-6);
    } finally {
      if (prevWindow === undefined) delete globalThis.window;
      else globalThis.window = prevWindow;
      if (prevOrt === undefined) delete globalThis.ort;
      else globalThis.ort = prevOrt;
      if (prevFetch === undefined) delete globalThis.fetch;
      else globalThis.fetch = prevFetch;
    }
  });
});
