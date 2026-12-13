\# CLAUDE.md — Engineering Constitution for Kanso



You are the lead implementation engineer for \*\*Kanso\*\*, a deterministic, semantics-aware \*\*Image-to-Pixel-Art Conversion\*\* engine (Rust Core + WASM + Browser ONNX Assist + TypeScript Web Lab).



Our core thesis: \*\*Pixel art is visual abstraction, not blurred downsampling.\*\*

We are building a \*\*Convert-first\*\* engine (HD photo/illustration -> authentic 1x pixel art), NOT primarily an AI grid-recovery tool.

Authoritative specification: docs/ARCHITECTURE.md (Convert-Bench metrics in section 4 of that document).



\---



\## 1. Non-Negotiable Architectural Invariants



1\. \*\*NEVER do color math in sRGB.\*\*

&#x20;  - All distance, clustering, filtering, quantization, and energy calculations MUST happen in `LinearRgb`, `Oklab`, or `Oklch`.

&#x20;  - Enforce this at compile time using strict Rust newtypes: `Srgb8`, `LinearRgb`, `Oklab`, `Oklch`. Do NOT pass raw `\[f32; 3]` across module boundaries.

2\. \*\*NEVER use box-average / bilinear downsampling for final cell colors.\*\*

&#x20;  - Cell color seeding MUST use non-averaging pickers (Oklab Medoid, Dominant-Cluster, or Contrast/Edge-Priority selection) so edges never bleed into muddy intermediate colors.

3\. \*\*100% Deterministic Core.\*\*

&#x20;  - Given identical input image, `PipelineConfig`, and optional external masks (`edge\_map`, `importance\_map`), `kanso-core` MUST produce bit-identical output across CLI (native) and Browser (WASM).

&#x20;  - Never use non-deterministic RNG or unordered `HashMap` iteration for tie-breaking. Use seeded PRNG (e.g., `SplitMix64`) and sorted/indexed structures (`BTreeMap` or `Vec`).

4\. \*\*Cleanup MUST Respect `protection\_mask`.\*\*

&#x20;  - Orphan pruning, Oklab-triangle AA removal, and 1px thinning MUST NOT overwrite pixels locked by `protection\_mask` (e.g., intentional 1px eye highlights or strong thin contours).

5\. \*\*AI (ONNX) is a Pure Map Provider, Never a Pixel Generator.\*\*

&#x20;  - Neural models (TEED / PiDiNet / Saliency) ONLY output normalized `f32` maps (`\[0.0, 1.0]`) injected into Stage 2. The pixel grid, palette, and topology remain 100% controlled by the deterministic Rust core.

&#x20;  - `kanso-core` MUST have zero ONNX dependencies and compile cleanly to `wasm32-unknown-unknown`.

6\. \*\*Zero Panics on User Input.\*\*

&#x20;  - Handle tiny images (e.g., 4x4), huge images (4K+), transparent PNGs (premultiplied alpha handling), grayscale images, and invalid configs cleanly via `Result<T, KansoError>`.



\---



\## 2. Repository Layout



\- `crates/core` — Pure Rust engine (WASM-compatible, no filesystem/network deps).

\- `crates/bench` — `Convert-Bench` quantitative metrics + side-by-side HTML diff generator.

\- `crates/cli` — Native CLI binary (`kanso`) with `rayon` batch processing + optional native ONNX via `ort`/`tract`.

\- `crates/wasm` — Thin `wasm-bindgen` bridge exposing `PipelineConfig`, `convert()`, and `DebugArtifacts` to Web Workers.

\- `apps/web` — Vite + TypeScript + Tailwind Web Playground running `crates/wasm` and `onnxruntime-web` inside Web Workers.

\- `fixtures/` — Curated test images + manifest (`fixtures/manifest.json`) for `Convert-Bench`.



\---



\## 3. Verification \& Quality Gates (Run Before Finishing ANY Task)



Every PR / milestone step MUST pass:

```bash

cargo fmt --all -- --check

cargo clippy --workspace --all-targets -- -D warnings

cargo test --workspace



```



When modifying any stage in `crates/core`:



1\. Run `cargo run --release -p kanso-bench -- --suite smoke --out target/bench-report`

2\. Inspect the metric summary table in stdout (Silhouette IoU, Stray-Pixel Ratio, Jaggy Density, Importance-Weighted ΔE, Palette Utilization, Runtime ms).

3\. Report exact before/after metric deltas in your response. Never claim a visual algorithm improved without benchmark numbers.



For WASM \& Web changes:



```bash

wasm-pack build crates/wasm --target web --release

cd apps/web \&\& npm run typecheck \&\& npm run build



```



\---



\## 4. Coding Style \& Performance Rules



\* Keep hot loops allocation-free: reuse pre-allocated `Grid<T>` buffers.

\* Document every magic constant with a brief comment explaining its perceptual/mathematical basis (e.g., Oklab JND threshold `0.02`).

\* Every stage MUST emit optional `DebugArtifacts` when `debug: true` in `PipelineConfig`, without overhead when `debug: false`.

\* Keep modules focused: no file over \~400 lines without splitting logically.

\* Write unit tests for mathematical invariants (Oklab round-trip error < 1e-4, Wu quantizer palette bounds, determinism check, alpha preservation, anti-jaggy pattern tests).



```





