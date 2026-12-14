\# ARCHITECTURE.md — Kanso Engine Specification



\## 1. High-Level Data Flow



```text

Input RGBA8 Image

&#x20;  │

&#x20;  ▼

\[Stage 0] Pre-scale Guard \& Alpha Separation

&#x20;  │  (Cap working resolution e.g. max 1024px long-edge; track binary/soft alpha)

&#x20;  ▼

\[Stage 1] Color Normalization \& Edge-Preserving Flattening

&#x20;  │  sRGB8 -> LinearRgb -> Oklab

&#x20;  │  Summed-Area Kuwahara (O(N)) or Guided Filter

&#x20;  ▼

\[Stage 2] Dual-Path Structure \& Importance Mapping

&#x20;  │  ├─ Pure Math Path: XDoG edge\_map + Local Contrast/Spectral Saliency

&#x20;  │  └─ AI Assist Path (Optional ONNX): SegFormer semantic edge/importance/flatten maps (M5; TEED/PiDiNet legacy)

&#x20;  │  Output: edge\_map \[0..1], importance\_map \[0..1], polarity\_map \[-1..1], flatten\_map \[0..1] (AI path)

&#x20;  ▼

\[Stage 3] Polarity-Aware Expansion \& Non-Average Cell Seeding

&#x20;  │  Expand thin high-contrast features (dark-on-light AND light-on-dark)

&#x20;  │  Map to target grid (W x H) via Oklab Medoid / Dominant-Cluster Picker

&#x20;  ▼

\[Stage 4] Importance-Weighted Oklab Palette Synthesis

&#x20;  │  Wu-1992 3D Histogram Quantizer in Oklab lattice (weighted by importance\_map)

&#x20;  │  Perceptual Palette Merge (ΔE\_oklab threshold)

&#x20;  │  Optional: OKLCh Hue-Shifting OR Snap to Custom/Retro Palette

&#x20;  ▼

\[Stage 5] Fast Joint Palette-Structure Refinement (2–3 Iterations)

&#x20;  │  Local energy minimization per target cell over Top-K palette candidates:

&#x20;  │  E(p, c) = w\_data \* D\_oklab(cell, c)

&#x20;  │          + w\_smooth \* NeighborPenalty(p, c, edge\_map)

&#x20;  │          + w\_contour \* ContourContinuity(p, c, edge\_map)

&#x20;  ▼

\[Stage 6] Mask-Protected Topology Cleanup \& Edge-Gated Dithering

&#x20;  │  Build protection\_mask from high-importance peaks \& intentional 1px highlights

&#x20;  │  6a. Orphan / Stray-Pixel Pruning (respects protection\_mask)

&#x20;  │  6b. Oklab-Triangle Anti-AA Snapping (respects protection\_mask)

&#x20;  │  6c. Pixel-Perfect 1px Line Thinning / Anti-Jaggies

&#x20;  │  6d. Selective Outlining (Sel-Out) \& 1px Gap Repair

&#x20;  │  6e. Optional Edge-Gated Bayer 4x4 Ordered Dithering (only where edge\_map < τ)

&#x20;  ▼

Output: Crisp 1x Indexed/RGBA Pixel Art + Final Palette + Optional DebugArtifacts



```



\---



\## 2. Core Data Types (`crates/core/src/types.rs`)



```rust

\#\[derive(Clone, Copy, Debug, PartialEq, Eq)]

pub struct Srgb8 { pub r: u8, pub g: u8, pub b: u8, pub a: u8 }



\#\[derive(Clone, Copy, Debug)]

pub struct LinearRgb { pub r: f32, pub g: f32, pub b: f32 }



\#\[derive(Clone, Copy, Debug)]

pub struct Oklab { pub l: f32, pub a: f32, pub b: f32 }



\#\[derive(Clone, Copy, Debug)]

pub struct Oklch { pub l: f32, pub c: f32, pub h: f32 } // h in radians



pub struct Grid<T> {

&#x20;   pub width: u32,

&#x20;   pub height: u32,

&#x20;   pub data: Vec<T>,

}



/// Optional maps injected by browser ONNX Runtime Web or native ONNX runner.
/// Any resolution >=1x1; core resamples once to working resolution.

pub struct ExternalMaps {

&#x20;   pub edge\_map: Option<Grid<f32>>,       // \[0.0, 1.0], any resolution >=1x1

&#x20;   pub importance\_map: Option<Grid<f32>>, // \[0.0, 1.0], any resolution >=1x1

&#x20;   pub flatten\_map: Option<Grid<f32>>,    // \[0.0, 1.0], any resolution >=1x1

}



pub struct DebugArtifacts {

&#x20;   pub flattened\_rgba: Grid<Srgb8>,

&#x20;   pub edge\_map: Grid<f32>,

&#x20;   pub importance\_map: Grid<f32>,

&#x20;   pub protection\_mask: Grid<bool>,

&#x20;   pub pre\_refine\_rgba: Grid<Srgb8>,

&#x20;   pub pre\_cleanup\_rgba: Grid<Srgb8>,

&#x20;   pub palette: Vec<Srgb8>,

}



```



\---



\## 3. Mathematical Specification Per Stage



\### Stage 1: Color Normalization \& Flattening



\* Use exact Björn Ottosson sRGB <-> Linear <-> Oklab matrices.

\* \*\*Summed-Area Kuwahara (or Anisotropic Kuwahara approximation):\*\*

\* Compute integral images (prefix sums of $L, a, b$ and $L^2, a^2, b^2$) for $O(1)$ window mean/variance queries.

\* Evaluate 4 quadrant sub-windows around each pixel with radius $r \\in \[1, 4]$ (scaled to `input\_width / target\_width`).

\* Select the sub-window with lowest variance to flatten interior textures while keeping step-edges razor sharp.







\### Stage 2: Dual-Path Structure \& Importance Mapping



\* \*\*Pure Math Path (Zero-AI Default):\*\*

\* `edge\_map`: Extended Difference of Gaussians (XDoG) on Oklab $L$ channel ($\\sigma$, $k\\sigma = 1.6\\sigma$, sharpening $p$, soft threshold $\\phi$). Normalize to $\[0, 1]$.

\* `polarity\_map`: Sign of local Laplacian / DoG ($-1$ for dark line on light bg, $+1$ for bright highlight on dark bg).

\* `importance\_map`: Combine normalized local chroma contrast + edge density + mild center-prior bias (configurable weight), blurred smoothly to form region weights in $\[0.2, 1.0]$ (floor at $0.2$ so backgrounds never starve completely).





\* \*\*AI Assist Path (ONNX Injection):\*\*

\* If `ExternalMaps.edge\_map` is provided (from TEED/PiDiNet) and no `flatten\_map` is present, blend with XDoG: `edge = max(neural\_edge, 0.35 \* xdog\_edge)` to retain crisp micro-lines. (Legacy path — see Milestone 5 update below for the semantic branch.)

\* If `ExternalMaps.importance\_map` is provided (from tiny saliency model), map foreground to $\[0.75, 1.0]$ and background to $\[0.15, 0.35]$. (Legacy bands — Milestone 5 replaces this with the smooth three-band remap below.)

\* \*\*Milestone 5 update — semantic mode (SegFormer) + texture clumping:\*\* All external maps (`edge\_map`, `importance\_map`, `flatten\_map`) may be supplied at *any resolution ≥1×1* (e.g. 128×128 SegFormer output); `kanso-core` bilinearly resamples them to working resolution once (metadata only — never cell colours). When `flatten\_map` is present, edge blending branches to a spatially-varying floor: `edge = max(ext\_edge, clutter\_gated\_xdog \* (1.0 − 0.85 \* flatten\_map))` — SegFormer only emits inter-class boundaries, so hero interiors (flatten 0.08) keep ~93% XDoG detail (eyes, seams) while foliage interiors (flatten 0.85) crush to ~15–28% after the clutter gate; class boundaries win at `ext\_edge = 1.0`. The legacy 0.35 floor above applies only when `flatten\_map` is absent (TEED-style). Importance remaps smoothly through three bands — background `[0.12, 0.28]`, mid `[0.45, 0.70]`, foreground `[0.75, 1.0]` — with no cliff. Stage 1 gains per-pixel effective suppress `f_eff = clamp(texture_suppress + 0.55·flatten − 0.65·ext_edge, 0, 1)`: the centre-detail safeguard disables only above 0.70 (semantic evidence required — the scalar alone never destroys line art), and a Stage 1b bilateral relax pass (ramp 0.65→0.95) plus Stage 2's local edge-density clutter gate clump saturated texture patches (foliage/gravel) into bold 2–3 tone clusters while isolated contours stay untouched.

\* \*\*Milestone 6 update — letterboxed segmentation:\*\* The browser SegFormer input is aspect-preserving letterboxed into 512×512 (ImageNet-mean padding) and the 128×128 label grid is inverse-cropped to the active region (e.g. 128×72 for 16:9) before map synthesis, so semantic maps arrive at the photo's true aspect. `kanso-core` needs no changes — cropped non-square maps are first-class (see the any-resolution contract above). Convert-Bench gains a `kanso_semantic_sim` runner that injects ground-truth semantic maps (from fixture geometry) as an offline oracle ceiling for semantic guidance.







\### Stage 3: Polarity-Aware Expansion \& Non-Average Seeding



\* \*\*Polarity-Aware Expansion:\*\*

\* Compute cell stride $s = \\max(\\text{in\\\_w} / \\text{target\\\_w}, \\text{in\\\_h} / \\text{target\\\_h})$.

\* Within a small dilation radius proportional to $0.35s$, propagate high-edge pixels (`edge\_map > τ\_edge`):

\* If `polarity < 0`: prefer darker $L$ neighbor (preserves dark line art).

\* If `polarity > 0`: prefer brighter $L$ neighbor (preserves bright eyes, stars, specular rim lights).









\* \*\*Non-Average Cell Seeding (Target Grid $W \\times H$):\*\*

\* For each target cell covering a source patch $P$:

1\. If $\\max\_{q \\in P} \\text{edge\\\_map}(q) > \\tau\_{\\text{strong}}$ and contour coverage meets minimum fraction, select the \*\*Oklab Medoid\*\* among the top edge-weighted pixels in $P$.

2\. Otherwise, run fast 2-mode split or \*\*Spatial Center-Weighted Oklab Medoid\*\* over $P$ (picking an \*actual pixel color\* from $P$ minimizing weighted $\\sum d\_{\\text{Oklab}}$, never an averaged color).

3\. Record the cell's secondary cluster color (if bimodal) to assist Stage 5.











\### Stage 4: Importance-Weighted Oklab Palette Synthesis



\* \*\*Wu-1992 Quantizer in Oklab:\*\*

\* Map Oklab $L \\in \[0, 1]$, $a, b \\in \[-0.4, 0.4]$ into a $33 \\times 33 \\times 33$ 3D histogram.

\* Accumulate each pixel with weight $w = 1.0 + \\alpha \\cdot \\text{importance\\\_map}$ (default $\\alpha = 3.0$).

\* Iteratively split the box with maximum variance until $K\_{\\text{init}} = \\min(N + 4, 64)$ boxes are formed, then take weighted centroids.





\* \*\*Perceptual Palette Merge:\*\*

\* Greedily merge the closest pair of palette colors if $\\Delta E\_{\\text{Oklab}} < \\tau\_{\\text{merge}}$ (default `0.035`), keeping the higher-importance color, until $\\le N$ colors remain.





\* \*\*Optional OKLCh Hue-Shifting:\*\*

\* Mild artistic shift along hue ramps: lower-$L$ colors shift subtly toward cool blue-violet ($h \\approx 260^\\circ$), higher-$L$ colors toward warm yellow ($h \\approx 85^\\circ$), clamped to sRGB gamut.





\* \*\*External Palette Mode:\*\*

\* Bypass Wu synthesis and use user/preset palette (PICO-8, Endesga 32, Game Boy, Sweetie 16, Lospec hex import).







\### Stage 5: Fast Joint Palette-Structure Refinement



\* For each cell $p$ on the $W \\times H$ target grid, precompute top $M = 4$ nearest palette indices $\\{c\_1, \\dots, c\_M\\}$ in Oklab space.

\* Run $T = 3$ red-black (checkerboard) Gauss-Seidel passes for fast, deterministic convergence:



$$E(p, c) = w\_{\\text{data}} \\Vert{} \\text{seed}(p) - c \\Vert{}\_{\\text{Oklab}}^2 + w\_{\\text{smooth}} \\sum\_{q \\in N\_4(p)} (1 - \\text{edge\\\_barrier}(p, q)) \\cdot \\mathbb{I}\[c \\neq C(q)] + w\_{\\text{contour}} \\cdot \\text{BreakPenalty}(p, c)$$





\* `edge\_barrier(p, q)` is high when `edge\_map` indicates a boundary between $p$ and $q$, preventing colors from bleeding across outlines.

\* `BreakPenalty` rewards keeping consistent dark/bright contour colors connected along strong `edge\_map` chains.







\### Stage 6: Mask-Protected Topology Cleanup \& Edge-Gated Dithering



\* \*\*Protection Mask:\*\*

\* Mark cell $p$ as protected if (`importance\_map(p) > 0.80` AND local Oklab contrast with 8-neighbors $> 0.12$) OR cell is part of a 1px eye/specular highlight peak.





\* \*\*6a. Orphan/Stray Pruning:\*\*

\* If an unprotected pixel $p$ has 0 matching 8-neighbors and $\\ge 6$ of its 8-neighbors share color $c\_{\\text{dom}}$ (or all 4-neighbors share $c\_{\\text{dom}}$), replace $p$ with $c\_{\\text{dom}}$.





\* \*\*6b. Oklab-Triangle Anti-AA Snap:\*\*

\* For unprotected pixel $p$ with distinct opposite neighbors $A$ and $B$ (horizontal or vertical), check if $p$ lies close to segment $\\overline{AB}$ in Oklab space (distance to segment $< 0.03$ and projection $t \\in \[0.15, 0.85]$). If so, snap $p$ to the closer endpoint ($A$ or $B$) by Oklab distance.





\* \*\*6c. Pixel-Perfect 1px Line Thinning (Anti-Jaggies):\*\*

\* Detect 2x2 L-corners on pixels marked as contour (`edge\_map > τ\_contour`) where removing the corner pixel preserves 8-connectivity of the contour. Replace the redundant corner pixel with the adjacent background color.





\* \*\*6d. Selective Outlining (Sel-Out) \& Repair (Optional Profile Flag):\*\*

\* Bridge 1px diagonal gaps where two strong edge pixels are separated by a single non-edge pixel with elevated `edge\_map`.

\* Recolor harsh pure-black outline pixels using the darkest palette neighbor tinted in OKLCh ($L' = 0.45 L\_{\\text{adj}}$, $C' = 0.85 C\_{\\text{adj}}$) mapped to nearest palette color.





\* \*\*6e. Edge-Gated Bayer Dithering (Optional):\*\*

\* Apply 4x4 Bayer threshold matrix ONLY where `edge\_map(p) < 0.20` and color quantization residual exceeds threshold, keeping silhouettes and lines 100% clean.







\---



\## 4. Browser Architecture (Web-First + Local ONNX)



```text

Main Thread (React/Vite UI)

&#x20; ├─ Canvas Preview (Zoom, Pan, Split-View, Pixel Grid Overlay)

&#x20; ├─ Debug Layer Switcher (Flattened / Edge / Importance / Protection / Pre-Cleanup / Final)

&#x20; └─ postMessage(ImageData, PipelineConfig)

&#x20;       │

&#x20;       ▼

Web Worker (`worker/kanso.worker.ts`)

&#x20; ├─ Step A (If AI Assist ON):

&#x20; │    onnxruntime-web (WASM SIMD EP only — WebGPU deliberately not attempted: ORT backend init is one-shot and a WebGPU failure poisons the WASM fallback)

&#x20; │    Loads SegFormer-B0 ADE20K quantized model (\~4.4 MB) from IndexedDB (streaming download from Hugging Face Hub on first enable, cached permanently; zero uploads):

&#x20; │      - letterboxed 512x512 input -> inverse-cropped label grid (e.g. 128x72 for 16:9) -> edge\_map + importance\_map + flatten\_map

&#x20; └─ Step B:

&#x20;      kanso-wasm (`convert\_image(rgba, w, h, configJson, edge, importance, flatten)` — maps at any resolution >=1x1, core resamples)

&#x20;      Returns: PixelArtResult + Palette + DebugArtifacts + Timings



```



\### Preset Profiles (`PipelineConfig::from\_profile`)



\* \*\*`photo-abstract` (Default):\*\* Kuwahara radius 3, Importance weight 3.5, Texture suppress 0.65 (M5 clumping), Palette 32, Joint Refinement 3 iters, Full Protected Cleanup, No Dither.

\* \*\*`illustration-crisp`:\*\* Kuwahara radius 1, Strong Polarity XDoG, Texture suppress 0.10 (line art protected), Anti-Jaggies + Sel-Out ON, Palette 24.

\* \*\*`retro-console`:\*\* Snap to classic palette (defaults to PICO-8 preset; Game Boy / Endesga 32 / Sweetie 16 selectable), Texture suppress 0.50, Palette 16, Edge-Gated Bayer 4x4 ON.

\* \*\*`sprite-sheet`:\*\* Alpha-strict mode (binary alpha threshold), Texture suppress 0.0 (every sprite pixel protected), Palette 16, Strong outer silhouette protection, Sel-Out ON.



```



\---



\## Spesifikasi `Convert-Bench` \& Daftar Test Fixtures



Ini yang akan bikin repo GitHub kamu disegani engineer dan sekaligus menjadi "rapor otomatis" untuk Claude Code + Muse Ember 1.1.



\### 1. Enam Metrik Objektif `Convert-Bench`



| Metrik | Rumus / Cara Hitung | Arah Terbaik | Yang Diuji |

|---|---|---|---|

| \*\*1. Silhouette IoU\*\* | Ekstrak peta kontur utama dari gambar asli (downsampled binary edge) vs kontur hasil pixel art (dilasi toleransi 1px), hitung Intersection-over-Union. | \*\*Lebih tinggi\*\* (target minimal 0,72) | Apakah bentuk objek masih tajam \& terbaca, bukan kabur? |

| \*\*2. Importance-Weighted $\\Delta E\_{\\text{Oklab}}$\*\* | $\\frac{\\sum w(p) \\cdot \\Vert{} \\text{ref}(p) - \\text{out}(p) \\Vert{}\_{\\text{Oklab}}}{\\sum w(p)}$, dengan $w(p)$ dari peta \*saliency\* subjek utama. | \*\*Lebih rendah\*\* (target di bawah 0,085) | Apakah warna subjek utama akurat meski palet dibatasi 16–32 warna? |

| \*\*3. Stray-Pixel Ratio (SPR)\*\* | Persentase piksel yang tidak punya satu pun tetangga 8-arah dengan warna sama (dikecualikan piksel \*highlight\* di `protection\_mask`). | \*\*Lebih rendah\*\* (target di bawah 1,5%) | Mengukur "kebersihan" klaster piksel (anti-bintik kotor). |

| \*\*4. Jaggy / Double-Pixel Density\*\* | Rasio blok 2×2 berbentuk sudut L-ganda pada garis kontur tipis terhadap total panjang kontur. | \*\*Lebih rendah\*\* (target di bawah 4%) | Mengukur seberapa \*pixel-perfect\* garis miring \& kurvanya. |

| \*\*5. Anti-Blur Sharpness Index (ABSI)\*\* | Persentase piksel tepi yang warnanya merupakan warna \*in-between\* (jarak ke segmen $\\overline{AB}$ di Oklab kurang dari 0,025 dengan $t \\in \[0,2, 0,8]$). | \*\*Mendekati 0%\*\* (target di bawah 2%) | Metrik langsung untuk membuktikan tidak ada efek "blur kotak-kotak" ala pixelator generik! |

| \*\*6. Runtime Latency (ms)\*\* | Median waktu eksekusi pada input 1024px → target 64×64 dan 128×128 (single-threaded untuk mewakili WASM). | \*\*Lebih rendah\*\* (target di bawah 120 ms) | Menjamin \*live preview\* responsif di browser. |



\### 2. Daftar Test Fixtures (`fixtures/manifest.json`)

Seluruh gambar uji adalah \*\*Generated Synthetic\*\* (CC0-safe, di-commit ke GitHub tanpa masalah hak cipta). Milestone 6 mengoreksi daftar lama (klaim 16) menjadi daftar aktual: \*\*5 fixture\*\* deterministik 512×512 → target 64×64, palette 16 (`fixtures.rs::entries()`):

| Fixture | Kategori | Tantangan Spesifik yang Diuji |
|---|---|---|
| `diag_lines` | synthetic-torture | Garis diagonal 1–3px gelap \& terang (uji polaritas + safeguard) |
| `concentric_rings` | synthetic-torture | Cincin konsentris + badge poligon (uji anti-blur ABSI) |
| `gradient_silhouette` | synthetic-torture | Gradasi Oklab + siluet dengan highlight mata 2px (uji protection mask) |
| `alpha_sprite_star` | synthetic-alpha | Sprite transparan AA (uji halo alpha); berjalan profil `sprite-sheet` |
| `foliage_landscape` | synthetic-photo | Lanskap berlapis: langit, bukit, kanopi daun speckle, rumput, papan nama kayu (uji texture clumping M5 + semantic-sim oracle M6) |

Foto lanskap nyata dapat ditambahkan lewat `kanso-bench --extra-dir <path>` (png/jpg/webp, profil PhotoAbstract).

\### 3. Output Laporan HTML (`target/bench-report/index.html`)

Setiap kali `kanso-bench` dijalankan, ia menghasilkan satu file HTML mandiri (tanpa server) berisi:

\* \*\*Scorecard Ringkasan:\*\* Tabel perbandingan metrik versi saat ini vs baseline (\*Box Downsample + RGB Median Cut\* dan \*Nearest Neighbor\*).

\* \*\*Visual Grid Side-by-Side:\*\* Original → Naive Box-Blur Baseline → Nearest Neighbor → Kanso Pre-Cleanup (S1-4) → Kanso M5 (S1-6) → Kanso Semantic-Sim (oracle, hanya foliage) (dengan zoom \*nearest-neighbor\* agar piksel terlihat jelas).

\* \*\*Debug Layer Inspector:\*\* Thumbnail `edge\_map`, `importance\_map`, dan `protection\_mask` untuk mendiagnosis regresi secara instan.



\---



\## Roadmap Eksekusi Bertahap (Untuk Diberikan ke Claude Code + Muse Ember 1.1)



Jangan suruh AI agent membuat semuanya dalam satu prompt raksasa—kualitasnya bakal jatuh. Jalankan berurutan lewat \*\*6 Milestone\*\* ini; setiap akhir milestone, minta agent melapor hasil tes + angka `Convert-Bench` ke kamu (dan kamu bisa lempar hasilnya ke sini untuk kita \*review\* bareng).



\### Milestone 0 — Fondasi Workspace, Color Math \& Synthetic Fixtures

\* \*\*Scope:\*\* Setup Rust workspace (`core`, `bench`, `cli`, `wasm`), tulis `CLAUDE.md` \& `ARCHITECTURE.md`, implementasi `Srgb8` / `LinearRgb` / `Oklab` / `Oklch` + `Grid<T>` + generator gambar uji sintetis.

\* \*\*Gate Lulus:\*\* Round-trip error Oklab di bawah $10^{-4}$; `cargo clippy` dan `cargo test` hijau; CI GitHub Actions siap.



\### Milestone 1 — Baseline \& `Convert-Bench` Harness Pertama

\* \*\*Scope:\*\* Implementasi 2 baseline pembanding (Naive Box-Blur + Nearest Neighbor) dan seluruh 6 metrik `Convert-Bench` + generator laporan HTML.

\* \*\*Gate Lulus:\*\* `cargo run -p kanso-bench` langsung menghasilkan HTML report yang membuktikan secara angka betapa buruknya ABSI (anti-blur) pada metode generik.



\### Milestone 2 — Pure Math Pipeline (Stage 1 sampai Stage 4)

\* \*\*Scope:\*\* Summed-Area Kuwahara, XDoG + Local Saliency, Polarity-Aware Expansion, Non-Average Oklab Medoid Seeder, dan Importance-Weighted Wu-1992 Oklab Quantizer + Palette Merge + preset palet retro.

\* \*\*Gate Lulus:\*\* Di `Convert-Bench`, ABSI turun di bawah 5%, Silhouette IoU melampaui kedua baseline secara signifikan, dan semua gambar `DebugArtifacts` terverifikasi visual di HTML report.



\### Milestone 3 — Joint Refinement \& Mask-Protected Cleanup (Stage 5 \& 6)

\* \*\*Scope:\*\* Red-Black Joint Palette-Structure Refinement, Protection Mask, Orphan Pruning, Oklab-Triangle Anti-AA, 1px Anti-Jaggies, Sel-Out, dan Edge-Gated Bayer Dithering. Lengkapi 4 Preset Profile (`photo-abstract`, `illustration-crisp`, `retro-console`, `sprite-sheet`) dan CLI `kanso`.

\* \*\*Gate Lulus:\*\* Stray-Pixel Ratio di bawah 1,5%, Jaggy Density di bawah 4%, ABSI di bawah 2%, runtime di bawah 120 ms, dan uji \*determinism\* 100% bit-identik lulus.



\### Milestone 4 — WASM Bridge \& Interactive Web Playground (`apps/web`)

\* \*\*Scope:\*\* Compile `crates/wasm` via `wasm-pack`, bangun UI web (Vite + TypeScript + Tailwind) dengan Web Worker, \*before/after split slider\*, \*pixel-grid overlay\*, \*palette editor\*, \*Debug Layer Inspector\* (lihat XDoG, Importance Map, Protection Mask secara live), dan tombol ekspor PNG (1× asli \& 4×/8× \*integer upscaled\* untuk sosial media).

\* \*\*Gate Lulus:\*\* Aplikasi berjalan mulus di browser tanpa lag saat geser slider, bekerja 100% offline setelah load.



\### Milestone 5 — Integrasi AI ONNX Lokal di Browser (Mode "AI Assist")

\* \*\*Scope (as shipped):\*\* Zero-setup browser semantic AI: `onnxruntime-web` di Web Worker mengunduh SegFormer-B0 ADE20K terkuantisasi (~4.4 MB) dari Hugging Face Hub sekali, cache permanen di IndexedDB, lalu menghasilkan 3 peta (`edge_map`, `importance_map`, `flatten_map`) untuk `ExternalMaps` — tanpa skrip Python/manual compile sama sekali. Ditambah upgrade pure-math anti-clutter (texture clumping) + fixture `foliage_landscape`.

\* \*\*Gate Lulus:\*\* Toggle \*\*AI Assist ON/OFF\*\* berjalan mulus di browser (termasuk GitHub Pages tanpa COOP/COEP — WASM SIMD single-thread); peta semantik di-cache per gambar (inferensi sekali per gambar); pada `foliage_landscape` Stray-Pixel Ratio turun ke 0.67% pure-math (0.33% oracle semantik) vs 6.40% nearest-neighbor — dengan 0% artefak \*mixels\* (AI tidak pernah menghasilkan piksel).



\### Milestone 6 — Polish, Dokumentasi \& Publikasi GitHub

\* \*\*Scope:\*\* Deploy demo live ke GitHub Pages otomatis via GitHub Actions (`deploy-pages.yml` dengan base-path otomatis per repo), tulis `README.md` dengan perbandingan visual \*Kanso vs Box-Blur vs Nearest\* dan tabel angka `Convert-Bench` (termasuk kolom oracle `kanso_semantic_sim`), rilis binary CLI v0.1.0 lintas platform (`release.yml`), letterbox SegFormer untuk rasio aspek non-square, dan slimming build web (dist 50.3 MB → ~12.9 MB).

\* \*\*Gate Lulus:\*\* Keenam gate kualitas hijau (fmt, clippy `-D warnings`, `cargo test` + `npm test`, bench smoke 5 fixture, wasm-pack, typecheck+build dengan seluruh aset HTTP 200 di root maupun subpath), dist ≤ ~13 MB, `docs/assets/` < 400 KB, dan angka README dapat direproduksi dari satu run `kanso-bench`.



<ElicitationsGroup message="Blueprint sudah terkunci. Mau kita siapkan senjata mana untuk mulai menyalakan mesin AI agent kamu?">

&#x20; <Elicitation label="Buatkan Prompt Kickoff Milestone 0 dan 1 untuk Claude Code" query="Buatkan prompt kickoff siap copy-paste yang sangat spesifik untuk saya berikan ke Claude Code dan Muse Ember 1.1 guna mengeksekusi Milestone 0 dan Milestone 1 lengkap dengan acceptance criteria-nya."/>

&#x20; <Elicitation label="Rancang skrip ekspor model pretrained TEED dan Saliency ke ONNX" query="Jelaskan model pretrained open-source terbaik (lisensi MIT/Apache) untuk TEED edge detection dan lightweight saliency, serta buatkan rencana skrip ekspor ke ONNX terkuantisasi agar siap jalan di onnxruntime-web."/>

&#x20; <Elicitation label="Desain wireframe dan fitur UX untuk Web Playground Kanso" query="Rancang layout dan fitur UX untuk Web Playground Kanso (split-view, palette lock/import Lospec, debug layer inspector, AI Assist toggle, dan integer export) agar terasa seperti tool profesional kelas studio."/>

</ElicitationsGroup>



