# Kanso (簡素)

**Deterministic, semantics-aware image-to-pixel-art conversion — Rust core + WASM + zero-server browser AI.**

[![CI](https://github.com/WilbertRs/Kanso/actions/workflows/ci.yml/badge.svg)](https://github.com/WilbertRs/Kanso/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Live demo](https://img.shields.io/badge/demo-Wilbertrs.github.io%2FKanso-emerald)](https://WilbertRs.github.io/Kanso/)
[![Latest release](https://img.shields.io/github/v/release/WilbertRs/Kanso)](https://github.com/WilbertRs/Kanso/releases)

**Live demo:** <https://WilbertRs.github.io/Kanso/>

![Kanso vs generic pixelators on a leafy landscape and a sunset silhouette](docs/assets/hero_comparison.png)

| | Original | Box Blur | Nearest | Kanso M5 (pure math) | Kanso Semantic-Sim (oracle) |
|---|---|---|---|---|---|
| Top (**foliage_landscape**) | leaf speckle at full res | muddy averaged canopy, signpost washed out | faithful noise — every leaf a stray pixel | canopy **clumped** into sculpted clusters, signpost crisp | cleanest shading blocks; silhouette razor sharp |
| Bottom (**gradient_silhouette**) | smooth Oklab gradient | banded mud | jaggy stacked edges | crisp steps, protected eye highlights | — (no oracle for this fixture) |

> Pixel art is **visual abstraction**, not blurred downsampling. Kanso never averages a cell's
> colours: every output pixel is an actual source colour (Oklab medoid), chosen by a
> semantics-aware pipeline — and the optional browser AI only ever supplies *guidance maps*,
> never pixels. No uploads, no watermarks, no "mixels".

## Why Kanso?

Generic web pixelators downsample with box/bilinear averaging. That one choice explains most of
their artifacts:

| Generic pixelator failure | Kanso's answer |
|---|---|
| **Muddy intermediate colours** at edges (averaged red+blue = grey-brown) | **Non-average cell seeding** — each cell picks an actual source pixel (Oklab medoid / dominant cluster), so edges stay pure |
| **Crisp confetti noise** on foliage/grass (every leaf preserved as a stray pixel) | **Texture clumping** — a per-pixel suppress field + Stage 1b bilateral relax + Stage 2 edge-density clutter gate merge busy texture into bold 2–3 tone clusters, while structural contours stay untouched |
| **Blurry silhouettes** | Summed-area **Kuwahara** flattening picks the flattest quadrant — interiors flatten, step edges stay razor sharp |
| **Lost 1px details** (eyes, highlights, line art) | Centre-detail safeguard + polarity-aware expansion + a **protection mask** that cleanup may never overwrite |
| **Staircase jaggies** on diagonals | Pixel-perfect 1px line thinning, Oklab-triangle anti-AA snapping, joint palette-structure refinement |
| **Generative-AI "mixels"** (hallucinated pseudo-pixels) | AI is a **pure map provider**: SegFormer outputs edge/importance/flatten guidance only; the deterministic Rust core owns grid, palette and topology |

And the core is **100% deterministic**: identical image + config + maps ⇒ bit-identical output
on CLI and in the browser (seeded mixing, index-ordered tie-breaking, no FMA contraction).

## How it works — 6 stages

```
Input RGBA → [0] Pre-scale guard & alpha separation
           → [1] Oklab normalization + summed-area Kuwahara flattening
                 (+ Stage 1b bilateral relax on high-suppress texture)
           → [2] XDoG edges + polarity + importance maps
                 (+ optional external semantic maps, any resolution)
           → [3] Polarity-aware expansion + non-average medoid seeding
           → [4] Importance-weighted Wu-1992 palette in Oklab (+ presets/custom)
           → [5] Joint palette-structure refinement (red-black sweeps)
           → [6] Mask-protected cleanup (orphan prune, AA snap, anti-jaggies,
                 sel-out, optional edge-gated Bayer dither)
           → Pixel art + palette (+ DebugArtifacts)
```

Full mathematical specification: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
Non-negotiable invariants (no sRGB colour math, no averaged cell colours, determinism,
protection-mask respect, AI-never-pixels, zero panics): [`CLAUDE.md`](CLAUDE.md).

### Zero-server browser AI Assist

The Studio's **AI Scene Assist** toggle downloads a quantized **SegFormer-B0 (ADE20K,
~4.4 MB, Apache-2.0)** model from Hugging Face Hub *once*, caches it permanently in IndexedDB,
and runs fully offline after that — no server, no uploads, no API keys. The photo is
**letterboxed** (aspect-preserving) to 512×512, segmented, and the label grid inverse-cropped
(e.g. 128×72 for 16:9) into the core's three maps: foliage interiors flatten hard while their
outer silhouettes stay razor sharp, and hero subjects (people, vehicles, objects) keep every
internal detail. Inference runs **once per image**; all slider drags reuse the cached maps.

![Internal stages on the foliage fixture](docs/assets/debug_layers.png)

Flattened (S1) → Edge (S2) → Importance (S2) → Protection mask (S6) → Final pixel art.

## Benchmarks — Convert-Bench

Aggregate means over the 5-fixture smoke suite (median for runtime), release build.
Reproduce with `cargo run --release -p kanso-bench -- --suite smoke`:

| Metric | Better | Target | Box-Blur | Nearest | Pre-Cleanup (S1–4) | **Kanso M5** | Semantic-Sim* |
|---|---|---|---|---|---|---|---|
| Silhouette IoU | higher | ≥ 0.72 | 0.862 | 0.834 | 0.837 | 0.796 | 0.660* |
| Weighted ΔE (Oklab) | lower | < 0.085 | 0.042 | 0.073 | 0.085 | 0.086 | 0.050* |
| Stray-Pixel Ratio % | lower | < 1.5% | 5.376 | 2.007 | 1.982 | **0.287** | 0.330* |
| Jaggy Density % | lower | < 4% | 7.150 | 7.554 | 1.854 | **0.345** | 0.582* |
| ABSI % | lower | < 2% | 6.918 | 1.371 | 3.349 | 2.137 | **0.698*** |
| Palette Utilization % | higher | info | 83.8 | 43.8 | 61.3 | 55.0 | 81.3* |
| Median Runtime ms | lower | < 120 | 0.8 | 0.3 | 0.0† | 138.4 | 158.6* |

\* **Kanso Semantic-Sim** is an *offline oracle*: ground-truth semantic maps built from fixture
geometry on `foliage_landscape` only (full-resolution, perfect boundaries). Its aggregate column
is that single fixture — compare only against the foliage row below. The shipping browser path
(128² logits → letterbox crop → resize) lands between M5 and the oracle.
† Pre-Cleanup shares the M5 convert run, so its runtime is not timed separately.
Runtimes are single-machine release-build medians (512² → 64²); your machine will differ.

**foliage_landscape — the head-to-head that matters:**

| Runner | IoU | ΔE | Stray% | Jaggy% | ABSI% |
|---|---|---|---|---|---|
| Box-Blur | 0.921 | 0.033 | 2.95 | 3.91 | 6.01 |
| Nearest | 0.957 | 0.073 | 6.40 | 5.60 | 6.86 |
| **Kanso M5 (pure math)** | 0.754 | 0.076 | 0.67 | 1.22 | 1.20 |
| **Kanso Semantic-Sim (oracle)** | 0.660 | **0.050** | **0.33** | **0.58** | **0.70** |

Semantic guidance vs pure math on foliage: **ΔE −34%, Stray −51%, Jaggy −52%, ABSI −42%**.
IoU drops (0.754 → 0.660) by design: the metric counts preserved source edges as correct, and
clumping deliberately *removes* speckle edges — that is the pixel-art trade, made visible.

## Quickstart

### Web Playground (no install)

Open <https://WilbertRs.github.io/Kanso/> (or run locally below). Drop an image, drag sliders,
toggle **Semantic AI** for the one-time ~4.4 MB model download, open the **Semantic (AI)** debug
tab to see what the model recognized. Works fully offline afterwards; no COOP/COEP headers
required, so it deploys anywhere static files are served.

### Local web dev

```bash
cd apps/web
npm ci
npm run build:wasm   # needs wasm-pack: https://rustwasm.github.io/wasm-pack/
npm run dev          # http://localhost:5173
npm test             # vitest (letterbox geometry)
npm run build        # production bundle → dist/ (~13 MB, mostly the ORT runtime)
npm run preview      # serve the production build
```

### CLI

Prebuilt binaries are on the [Releases page](https://github.com/WilbertRs/Kanso/releases)
(Linux x86_64, macOS arm64/x86_64, Windows x86_64), or build from source:

```bash
cargo build --release -p kanso-cli   # → target/release/kanso
```

```bash
# Single image (scale accepts ONLY 1, 4 or 8 — integer NN upscale)
kanso convert photo.jpg -o pixel_art.png --width 128 --scale 4

# Colour budget + profile + preset palette + dither
kanso convert photo.jpg -o pixel.png --width 64 --colors 16 \
  --profile photo-abstract --palette pico8 --dither bayer

# Batch: directory in → directory out (PNG/JPG/WebP → PNG, parallel)
kanso convert ./photos -o ./pixel_out --width 96 --profile illustration-crisp

# Debug layers: flattened / edge_map / importance_map / protection_mask /
# pre_refine / pre_cleanup / final / palette PNGs
kanso convert photo.jpg -o pixel.png --width 64 --debug-dir ./dbg
```

Profiles: `photo-abstract` (default), `illustration-crisp`, `retro-console`, `sprite-sheet`.
Palettes: `--palette auto|pico8|gameboy|sweetie16|endesga32`.
Note: the CLI is pure-math (no external-map injection); semantic maps are generated by the
browser AI path. `--extra-dir` benchmarking of your own photos:

```bash
cargo run --release -p kanso-bench -- --suite smoke --extra-dir ./my_photos --out target/bench-report
```

## Project layout

| Path | What |
|---|---|
| `crates/core` | Pure-Rust deterministic engine (zero deps, `wasm32`-clean): colour math, Stages 0–6 |
| `crates/wasm` | Thin `wasm-bindgen` bridge for Web Workers |
| `crates/cli` | `kanso` binary: single/batch conversion, presets, debug export |
| `crates/bench` | Convert-Bench harness: 5 synthetic fixtures, 6 metrics, HTML reports, showcase generator |
| `apps/web` | Vite + Preact + Tailwind Studio (WASM core + optional SegFormer AI in a Web Worker) |
| `fixtures/` | Deterministic 512² torture fixtures + manifest (`kanso-bench --generate-fixtures`) |
| `docs/` | Architecture spec + showcase assets |

**Release checklist:** bump `version` in all four `crates/*/Cargo.toml` to match the tag, then
`git tag v0.1.0 && git push origin v0.1.0` — CI builds the four platform binaries, checksums
them (`SHA256SUMS`), and publishes the GitHub Release. Pushes to `main` auto-deploy GitHub Pages
(Settings → Pages → Source: **GitHub Actions**).

## Limitations & honest notes

- Browser AI uses the **WASM SIMD** execution provider only (WebGPU is deliberately not
  attempted: ORT's one-shot backend init would poison the fallback). The Ready badge says so.
- The bench **Semantic-Sim column is a full-resolution oracle** — an upper bound, not the
  web path's exact output (128² logits, letterbox-cropped).
- 1024² → 128² runtime (~147 ms on the maintainer's machine) exceeds the 120 ms target that
  1024² → 64² (~90 ms) meets; M5's density blur + relax cost ~10%.
- Letterboxed segmentation stretches maps back through the core's centre-aligned resize;
  extreme panoramas (>4:1) get coarse 128-grid guidance. Fine for guidance, by design.

## Credits & licenses

- **Oklab/OKLch colour science** — Björn Ottosson (bttr-static-site / ottosson)
- **Wu-1992 quantization** — Xiaolin Wu, "Color Quantizer by X. Wu" (1992)
- **SegFormer + ADE20K** — Xie et al. (byteshape/SegFormer; Zhou et al. MIT SceneParse150);
  browser weights: Xenova's quantized ONNX export (Apache-2.0), fetched at runtime from
  Hugging Face Hub — not vendored in this repo
- **onnxruntime-web** — Microsoft (MIT), loaded from the installed npm package at build time
- **Classic palettes** — PICO-8 (Zep), Sweetie 16, Endesga 32 (Lospec community)
- **Kanso engine** — MIT, see [LICENSE](LICENSE)

*簡素 (kansō) — "plain, simple." The engine's whole job is deciding what to leave out.*
