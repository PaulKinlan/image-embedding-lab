#!/usr/bin/env node
/**
 * Image Embedding Lab — CLI
 *
 * Measures how invariant a vision encoder's embedding is to image transforms (rotation, crop,
 * scale, flip, blur, brightness, occlusion…). Runs CLIP, SigLIP, or DINOv2 via Transformers.js.
 *
 * Every transform is embedded at raw pixels AND at three JPEG quality levels (q0.9 / q0.5 /
 * q0.2), so you can see whether transform-invariance survives increasingly heavy compression.
 * Embeddings are mean-pooled to a single vector (see lib/experiment.mjs poolEmbedding — without
 * this, SigLIP/DINOv2 are compared as flattened patch grids and rotation trivially scrambles
 * them). A random-different-image baseline "floor" is reported so the numbers are interpretable.
 *
 * Usage:
 *   node cli.mjs <images...> [--model clip|siglip|dinov2] [--json] [--limit N] [--verbose]
 *   node cli.mjs test-images/*.jpg --model dinov2 --json > results-dinov2.json
 */

import { realpathSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  cosineSim,
  makeTiles,
  meanPoolVectors,
  meanStd,
  poolEmbedding,
  renderTransform,
  TILE,
  TRANSFORMS,
  VARIANTS,
} from "./lib/experiment.mjs";

export const MODELS = {
  clip: "Xenova/clip-vit-base-patch32",
  siglip: "Xenova/siglip-base-patch16-224",
  dinov2: "Xenova/dinov2-small",
  // Higher-resolution encoders (bigger downloads) — see how resolution changes what's captured.
  siglip384: "Xenova/siglip-base-patch16-384",
  "clip-l": "Xenova/clip-vit-large-patch14-336",
};

export const USAGE = `Usage: node cli.mjs <images...> [options]

Options:
  -m, --model <name>   ${Object.keys(MODELS).join(" | ")} (default: clip)
  --limit <n>          Only process the first n images (quick runs)
  --tiles <n>          AnyRes tiling: split each image into n×n crops, embed + mean-pool (default 1)
  --json               Output results as JSON
  -v, --verbose        Model download progress
  -h, --help           Show this help`;

export function parseArgs(argv) {
  const args = { files: [], model: "clip", json: false, verbose: false, help: false, limit: Infinity, tiles: 1 };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--model" || a === "-m") {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      args.model = argv[++i];
    } else if (a === "--json") args.json = true;
    else if (a === "--limit") {
      if (i + 1 >= argv.length) throw new Error("Missing value for --limit");
      const n = Number(argv[++i]);
      if (!Number.isFinite(n) || n < 1) throw new Error(`Invalid --limit value: "${argv[i]}"`);
      args.limit = Math.floor(n);
    } else if (a === "--tiles") {
      if (i + 1 >= argv.length) throw new Error("Missing value for --tiles");
      const n = Number(argv[++i]);
      if (!Number.isFinite(n) || n < 1) throw new Error(`Invalid --tiles value: "${argv[i]}"`);
      args.tiles = Math.floor(n);
    } else if (a === "--verbose" || a === "-v") args.verbose = true;
    else if (a === "--help" || a === "-h") args.help = true;
    else args.files.push(a);
  }
  return args;
}

/**
 * Render a transform of `img` and embed it → one pooled, L2-normalized vector.
 *  - quality=null → raw pixels; a number → a JPEG round-trip at that quality first.
 *  - grid>1 → tile the render into grid×grid crops (each a full TILE-px view), embed each, and
 *    mean-pool the tile embeddings. Tiling multiplies the resolution the encoder actually sees.
 */
async function embedImage(extractor, img, params, quality, grid, { createCanvas, loadImage, RawImage }) {
  const renderSize = grid * TILE;
  const canvas = createCanvas(renderSize, renderSize);
  renderTransform(canvas.getContext("2d"), img, params, renderSize);

  let work = canvas;
  if (quality != null) {
    const jimg = await loadImage(canvas.toBuffer("image/jpeg", { quality }));
    work = createCanvas(renderSize, renderSize);
    work.getContext("2d").drawImage(jimg, 0, 0, renderSize, renderSize);
  }

  const embs = [];
  for (const tile of makeTiles(work, grid, createCanvas)) {
    const { data, width, height } = tile.getContext("2d").getImageData(0, 0, tile.width, tile.height);
    const out = await extractor(new RawImage(data, width, height, 4));
    embs.push(poolEmbedding(out.data, out.dims));
  }
  return embs.length === 1 ? embs[0] : meanPoolVectors(embs);
}

export function bar(pct, width = 18) {
  const f = Math.max(0, Math.min(width, Math.round((pct / 100) * width)));
  return "█".repeat(f) + "░".repeat(width - f);
}
export function color(pct) {
  return pct >= 90 ? "\x1b[32m" : pct >= 70 ? "\x1b[33m" : "\x1b[31m";
}
export const pctOf = (x) => (x == null ? "—" : String(Math.round(x * 100)));

export function pairFloor(embs) {
  const sims = [];
  for (let i = 0; i < embs.length; i++) {
    for (let j = i + 1; j < embs.length; j++) sims.push(cosineSim(embs[i], embs[j]));
  }
  const s = meanStd(sims);
  sims.sort((a, b) => a - b);
  return { ...s, p95: sims.length ? sims[Math.floor(sims.length * 0.95)] : null };
}

export async function main(argv = process.argv) {
  const args = parseArgs(argv);
  if (args.help) {
    console.log(USAGE);
    return;
  }
  if (!args.files.length) {
    console.error("Error: no image files. Use --help.");
    process.exit(1);
  }
  const modelId = MODELS[args.model];
  if (!modelId) {
    console.error(`Error: unknown model "${args.model}". Choose: ${Object.keys(MODELS).join(", ")}.`);
    process.exit(1);
  }
  const files = args.files.slice(0, args.limit);
  const grid = args.tiles;
  const label = args.model.toUpperCase();

  const [{ env, pipeline, RawImage }, { createCanvas, loadImage }] = await Promise.all([
    import("@huggingface/transformers"),
    import("canvas"),
  ]);
  const runtime = { createCanvas, loadImage, RawImage };

  env.allowLocalModels = false;
  process.stderr.write(`Loading ${label} (${modelId})…\n`);
  const extractor = await pipeline("image-feature-extraction", modelId, {
    progress_callback: args.verbose
      ? (d) => {
        if (d.status === "progress" && d.total) {
          process.stderr.write(`  ${d.file}: ${Math.round((d.loaded / d.total) * 100)}%\r`);
        } else if (d.status === "done") process.stderr.write(`  ${d.file}: done\n`);
      }
      : undefined,
  });
  process.stderr.write(`${label} loaded.\n\n`);

  const perImage = [];
  const origEmbs = {};
  for (const v of VARIANTS) origEmbs[v.key] = [];

  for (const file of files) {
    process.stderr.write(`Processing ${file}…\n`);
    const img = await loadImage(file);

    const orig = {};
    for (const v of VARIANTS) {
      orig[v.key] = await embedImage(extractor, img, {}, v.quality, grid, runtime);
      origEmbs[v.key].push(orig[v.key]);
    }

    const results = [];
    for (const t of TRANSFORMS) {
      const row = { name: t.name };
      for (const v of VARIANTS) {
        row[v.key] = cosineSim(orig[v.key], await embedImage(extractor, img, t.p, v.quality, grid, runtime));
      }
      results.push(row);
    }
    perImage.push({ file, results });
  }

  // Random-different-image baseline floor, per variant.
  const baseline = {};
  for (const v of VARIANTS) baseline[v.key] = pairFloor(origEmbs[v.key]);

  // Per-transform summary (mean ± std across images), per variant.
  const summary = TRANSFORMS.map((t) => {
    const row = { name: t.name };
    for (const v of VARIANTS) {
      row[v.key] = meanStd(perImage.map((im) => im.results.find((r) => r.name === t.name)?.[v.key]));
    }
    return row;
  });

  const report = {
    model: args.model,
    modelId,
    images: files.length,
    tiles: grid,
    variants: VARIANTS.map((v) => v.key),
    baseline,
    summary,
    perImage,
  };

  if (args.json) {
    console.log(JSON.stringify(report, null, 2));
    return;
  }

  // Human table: raw + each JPEG quality.
  const tileNote = grid > 1 ? ` · ${grid}×${grid} tiling` : "";
  console.log(`\n${label} — ${files.length} image(s), mean similarity across images${tileNote}`);
  console.log(`(pooled + L2-normalized embeddings; raw pixels vs JPEG q0.9 / q0.5 / q0.2)\n`);
  const head = "raw".padStart(4) + VARIANTS.slice(1).map((v) => v.label.padStart(9)).join("");
  console.log(`  ${"transform".padEnd(22)} ${head}`);
  console.log("  " + "─".repeat(58));
  for (const s of summary) {
    const rp = Math.round((s.raw.mean ?? 0) * 100);
    const rest = VARIANTS.slice(1)
      .map((v) => `${pctOf(s[v.key].mean).padStart(6)}%`.padStart(9))
      .join("");
    const reset = "\x1b[0m";
    console.log(
      `  ${s.name.padEnd(22)} ${color(rp)}${String(rp).padStart(3)}%${reset} ${bar(rp)}${rest}`,
    );
  }
  console.log("  " + "─".repeat(58));
  const bl = (v) => (baseline[v].mean != null ? `${Math.round(baseline[v].mean * 100)}%` : "—");
  console.log(
    `  Different-image floor — ` + VARIANTS.map((v) => `${v.label} ${bl(v.key)}`).join(" · "),
  );
  console.log(`  (Similarities near the floor mean "as different as an unrelated image".)`);
}

const isMain = Boolean(
  process.argv[1] && realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1]),
);

if (isMain) {
  main().catch((e) => {
    console.error("Error:", e.stack || e.message);
    process.exit(1);
  });
}
