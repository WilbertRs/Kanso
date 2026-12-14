# Kanso Web Playground

Browser studio for the Kanso deterministic pixel-art engine:
drag & drop a photo or illustration, pick a profile, and get authentic
1× pixel art — entirely on-device via a Rust→WASM core in a Web Worker
(no uploads). Split-view comparison, zoom/pan, debug-layer inspector
(Flattened / Edge / Importance / Protection Mask / Pre-Cleanup), palette
editor with custom hex paste, and crisp PNG/palette exports.

## Quick start

Prerequisites: Node 22+, Rust stable with the `wasm32-unknown-unknown`
target, and `wasm-pack`
([install guide](https://rustwasm.github.io/wasm-pack/installer); on
Linux/macOS prebuilt binaries work too).

```bash
# 1. Build the WASM bundle (once; re-run after Rust changes)
wasm-pack build ../../crates/wasm --target web --release --out-dir src/wasm-pkg
#    …or from the repo root:  npm run build:wasm  (inside apps/web)

# 2. Install JS dependencies (once)
npm install

# 3. Dev server
npm run dev        # http://localhost:5173
```

Production build (subpath-deployable, e.g. GitHub Pages):

```bash
npm run build                       # dist/ with relative asset paths
VITE_BASE_PATH=/Kanso/ npm run build  # …or under a subpath
```

## Architecture

- `src/worker/kanso.worker.ts` — owns the WASM module; latest-wins
  request coalescing (at most one pending convert). The message protocol
  already carries optional `extEdge`/`extImp` external maps — unused in
  M4, the plug-in point for on-device ONNX edge/saliency (M5).
- `src/lib/types.ts` — TypeScript mirror of the Rust `PipelineConfig`
  JSON contract (field names identical; enums as strings).
- `src/lib/image.ts` — decode (any browser format), NN upscale, PNG
  encode, `.hex`/`.gpl` palette export, hex-paste parsing.
- `src/components/` — `Viewport` (split slider, zoom/pan, pixel grid,
  debug tabs) and `ControlPanel` (profile cards, palette source incl.
  custom hex, advanced accordion, live swatches, export bar).

The WASM bundle in `src/wasm-pkg/` is generated (gitignored) — rebuild it
with `npm run build:wasm` after changing `crates/wasm` or `crates/core`.
