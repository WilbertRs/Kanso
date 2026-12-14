//! Stage 2: dual-path structure & importance mapping.
//!
//! Pure-math path: an XDoG (extended difference of Gaussians) edge detector
//! and a polarity map on the flattened Oklab `L` channel, plus a saliency
//! `importance_map` in `[0.2, 1.0]`. The optional AI-assist path blends
//! externally supplied maps (ONNX TEED/PiDiNet edges, tiny saliency) per
//! ARCHITECTURE.md: `edge = max(neural, 0.35·xdog)` and importance remapped
//! to `[0.15, 0.35]` background / `[0.75, 1.0]` foreground. External maps
//! are supplied at *input* resolution and nearest-resampled to working
//! resolution here (Stage 0 may have downscaled in between).
//!
//! All blurs use normalised convolution by alpha (`blur(f·w)/blur(w)`), so
//! transparent pixels contribute no colour and produce no phantom edges
//! around sprite silhouettes beyond the true alpha boundary.
//!
//! XDoG constants (Winnemöller et al.): `k = 1.6` is the standard ratio of
//! the two Gaussian scales. Response transform follows the XDoG soft
//! threshold: `1 − exp(−max((1+p)·|d| − φ, 0)/τ)` with sharpening gain
//! `p = 1.5`, soft-threshold `φ = 0.004` (≈0.2 JND of DoG response —
//! anything below is treated as sensor noise, not structure) and response
//! scale `τ = 0.035` (≈1.75 JND, so a solid 2-JND step saturates near 1).
//! Polarity reuses the same DoG signal through `tanh` so its magnitude
//! saturates on the same perceptual scale.

use crate::color::Oklab;
use crate::types::Grid;

/// XDoG scale ratio between the wide and narrow Gaussian (`kσ = 1.6σ`),
/// the value from the original XDoG paper / common implementations.
const XDOG_K: f32 = 1.6;
/// XDoG sharpening gain `p`: response is `(1+p)·Gσ − p·Gkσ`, emphasising
/// thin features over broad gradients.
const XDOG_P: f32 = 1.5;
/// XDoG soft threshold `φ` in Oklab-L units: ≈0.2 × JND (0.02). Responses
/// at or below it are clamped to zero edge strength.
const XDOG_PHI: f32 = 0.004;
/// XDoG response scale τ in Oklab-L units: ≈1.75 × JND. The DoG magnitude
/// that reaches `(1−e⁻¹) ≈ 63%` edge strength.
const XDOG_TAU: f32 = 0.035;
/// Polarity saturation scale in Oklab-L units (≈2 × JND): `tanh(d·(1+p)/0.04)`
/// reaches ±0.76 at a 2-JND step and asymptotically ±1.
const POLARITY_SCALE: f32 = 0.04;
/// External-edge floor blend weight: `max(neural, 0.35·xdog)` per spec, so
/// crisp micro-lines the neural net misses still register at ≥35%.
const EXTERNAL_EDGE_FLOOR: f32 = 0.35;

/// Stage 2 outputs at working resolution.
pub struct AnalysisMaps {
    /// Normalised XDoG edge strength in `[0.0, 1.0]`.
    pub edge_map: Grid<f32>,
    /// Signed contour polarity in `[-1.0, 1.0]`: negative = dark line on
    /// light surround, positive = bright line on dark surround.
    pub polarity_map: Grid<f32>,
    /// Saliency/importance in `[0.2, 1.0]` (never starves background to 0).
    pub importance_map: Grid<f32>,
    /// Raw (pre-saturation) XDoG response magnitude `|d|·(1+p)`, ≥ 0.
    /// Internal pipeline buffer: Stage 3 weights polarity voting by it,
    /// since the saturated edge map erases the line centre's dominance
    /// over its opposite-polarity flanks.
    pub dog_response: Grid<f32>,
}

/// 1D Gaussian kernel for `sigma`, radius `ceil(2.5σ)` (~98.8% of mass,
/// renormalised). Truncation at 2.5σ vs 3σ is visually negligible (the
/// dropped tails carry <1.2% of weight) and saves ~17% of taps.
fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = (2.5 * sigma).ceil() as i64;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i as f32).powi(2) / (2.0 * sigma * sigma)).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// Reusable ping-pong scratch for [`blur_weighted`]: two full-size buffer
/// pairs allocated once per `analyze()` call and recycled across all blur
/// invocations (zero steady-state allocation in the hot path).
pub struct BlurScratch {
    a_v: Vec<f32>,
    a_w: Vec<f32>,
    b_v: Vec<f32>,
    b_w: Vec<f32>,
}

impl BlurScratch {
    pub fn new(n: usize) -> BlurScratch {
        BlurScratch {
            a_v: vec![0.0; n],
            a_w: vec![0.0; n],
            b_v: vec![0.0; n],
            b_w: vec![0.0; n],
        }
    }
}

/// Separable Gaussian blur of `values` with normalised convolution by
/// `weight` (alpha): computes `blur(values·weight)/blur(weight)`; pixels
/// whose blurred weight is zero get `0.0`. Edge handling replicates the
/// border row/column (clamp). Horizontal pass is tap-major over rows;
/// the vertical pass accumulates row-major
/// (`for y { for k { for x { dst[y][x] += w·src[src_row][x] } } }`) so
/// both inner loops stream contiguously and auto-vectorise.
pub fn blur_weighted(
    values: &Grid<f32>,
    weight: &Grid<f32>,
    sigma: f32,
    scratch: &mut BlurScratch,
) -> Grid<f32> {
    let kernel = gaussian_kernel(sigma);
    let radius = kernel.len() as i64 / 2;
    let (w, h) = (values.width as usize, values.height as usize);
    let n = w * h;
    if w == 0 || h == 0 {
        return Grid::new(values.width, values.height, 0.0f32).expect("grid dims validated");
    }
    debug_assert_eq!(scratch.a_v.len(), n.max(scratch.a_v.len()).min(n.max(1)));
    if scratch.a_v.len() < n {
        *scratch = BlurScratch::new(n);
    }
    // Pre-multiplied values into ping buffer A.
    for i in 0..n {
        scratch.a_v[i] = values.data[i] * weight.data[i];
        scratch.a_w[i] = weight.data[i];
    }
    // Horizontal pass (tap-major per row): A → B.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let (mut sv, mut sw) = (0.0f32, 0.0f32);
            for (ki, kv) in kernel.iter().enumerate() {
                let sx = (x as i64 + ki as i64 - radius).clamp(0, w as i64 - 1) as usize;
                sv += kv * scratch.a_v[row + sx];
                sw += kv * scratch.a_w[row + sx];
            }
            scratch.b_v[row + x] = sv;
            scratch.b_w[row + x] = sw;
        }
    }
    // Vertical pass (row-major accumulate): B → A.
    for i in 0..n {
        scratch.a_v[i] = 0.0;
        scratch.a_w[i] = 0.0;
    }
    for y in 0..h {
        let dst = y * w;
        for (ki, kv) in kernel.iter().enumerate() {
            let sy = (y as i64 + ki as i64 - radius).clamp(0, h as i64 - 1) as usize;
            let src = sy * w;
            for x in 0..w {
                scratch.a_v[dst + x] += kv * scratch.b_v[src + x];
                scratch.a_w[dst + x] += kv * scratch.b_w[src + x];
            }
        }
    }
    let mut out = Grid::new(values.width, values.height, 0.0f32).expect("grid dims validated");
    for i in 0..n {
        out.data[i] = if scratch.a_w[i] > 0.0 {
            scratch.a_v[i] / scratch.a_w[i]
        } else {
            0.0
        };
    }
    out
}

/// XDoG scale: `σ = clamp(0.12·stride, 0.7, 1.6)`. This is deliberately
/// much smaller than `stride` itself: a DoG detector is blind to a line
/// thinner than σ (both Gaussians wash it out equally, so their
/// difference → 0), and Stage 3 must preserve 1px source lines at
/// *working* resolution. At the 512→64 fixture geometry (stride 8)
/// σ ≈ 0.96, which responds strongly to 1–2px lines while step edges
/// (scale-free) still saturate. The mild stride term only widens σ for
/// very aggressive downscales, where source detail is mostly gone anyway.
pub fn xdog_sigma(stride: f32) -> f32 {
    (0.12 * stride).clamp(0.7, 1.6)
}

/// Compute Stage 2 maps from the flattened Oklab image and alpha weights.
///
/// `stride` is `max(work_w/target_w, work_h/target_h)` (≥ 1 when the target
/// is smaller; clamped to ≥ 1 internally for upscaling callers).
pub fn analyze(lab: &Grid<Oklab>, alpha: &Grid<f32>, stride: f32) -> AnalysisMaps {
    let stride = stride.max(1.0);
    let (w, h) = (lab.width, lab.height);
    let l_grid = Grid {
        width: w,
        height: h,
        data: lab.data.iter().map(|p| p.l).collect(),
    };
    let sigma = xdog_sigma(stride);
    let mut scratch = BlurScratch::new(w as usize * h as usize);
    let g_narrow = blur_weighted(&l_grid, alpha, sigma, &mut scratch);
    let g_wide = blur_weighted(&l_grid, alpha, sigma * XDOG_K, &mut scratch);
    let mut edge = Grid::new(w, h, 0.0f32).expect("grid dims validated");
    let mut polarity = Grid::new(w, h, 0.0f32).expect("grid dims validated");
    let mut dog_response = Grid::new(w, h, 0.0f32).expect("grid dims validated");
    for i in 0..lab.data.len() {
        let d = g_narrow.data[i] - g_wide.data[i];
        let resp = ((1.0 + XDOG_P) * d.abs() - XDOG_PHI).max(0.0);
        edge.data[i] = (1.0 - (-resp / XDOG_TAU).exp()).clamp(0.0, 1.0);
        polarity.data[i] = ((1.0 + XDOG_P) * d / POLARITY_SCALE)
            .tanh()
            .clamp(-1.0, 1.0);
        dog_response.data[i] = (1.0 + XDOG_P) * d.abs();
    }
    let importance = importance_map(lab, alpha, &edge, stride, &mut scratch);
    AnalysisMaps {
        edge_map: edge,
        polarity_map: polarity,
        importance_map: importance,
        dog_response,
    }
}

/// Importance/saliency in `[0.2, 1.0]`: normalised local contrast
/// (L 55% + chroma 25%) and edge density (20%), multiplied by a mild
/// centre prior, smoothed, saturating-normalised and remapped. The 0.2
/// floor mirrors the spec ("backgrounds never starve completely").
fn importance_map(
    lab: &Grid<Oklab>,
    alpha: &Grid<f32>,
    edge: &Grid<f32>,
    stride: f32,
    scratch: &mut BlurScratch,
) -> Grid<f32> {
    let (w, h) = (lab.width, lab.height);
    if w == 0 || h == 0 {
        return Grid::new(w, h, 0.5).expect("grid dims validated");
    }
    // Local contrast: max Oklab distance to an opaque 4-neighbour (cheap,
    // and matches the bench importance definition's spirit). Track the
    // max *squared* distance and sqrt once per pixel; chroma is
    // precomputed into a grid so neighbours need no per-tap sqrt.
    let chroma: Vec<f32> = lab
        .data
        .iter()
        .map(|p| (p.a * p.a + p.b * p.b).sqrt())
        .collect();
    let mut contrast = Grid::new(w, h, 0.0f32).expect("grid dims validated");
    let mut chroma_c = Grid::new(w, h, 0.0f32).expect("grid dims validated");
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let idx = (y * w as i64 + x) as usize;
            if alpha.data[idx] < 0.5 {
                continue;
            }
            let p = &lab.data[idx];
            let (mut dc2, mut dch) = (0.0f32, 0.0f32);
            let ch_p = chroma[idx];
            for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let nidx = (ny * w as i64 + nx) as usize;
                if alpha.data[nidx] < 0.5 {
                    continue;
                }
                dc2 = dc2.max(p.distance_squared(&lab.data[nidx]));
                dch = dch.max((ch_p - chroma[nidx]).abs());
            }
            contrast.data[idx] = dc2.sqrt();
            chroma_c.data[idx] = dch;
        }
    }
    // Edge density: the XDoG edge map is already smooth (it derives from
    // Gaussian-blurred L), so use it directly as the density signal —
    // an extra blur here cost ~15ms at 512² for negligible saliency gain.
    let edge_density = edge;
    // Saturating gains: 0.32 Oklab (~16 JND) of contrast saturates L,
    // 0.16 of chroma swing saturates chroma — both far into "clearly a
    // subject boundary" territory (same 0.32 anchor as the bench weights).
    let mut raw = Grid::new(w, h, 0.0f32).expect("grid dims validated");
    let maxdim = (w.max(h)) as f32;
    let prior_sigma = 0.35 * maxdim;
    for y in 0..h {
        for x in 0..w {
            let i = raw.idx(x, y);
            let lc = (contrast.data[i] / 0.32).clamp(0.0, 1.0);
            let cc = (chroma_c.data[i] / 0.16).clamp(0.0, 1.0);
            let ed = edge_density.data[i].clamp(0.0, 1.0);
            let dx = x as f32 - (w as f32 - 1.0) * 0.5;
            let dy = y as f32 - (h as f32 - 1.0) * 0.5;
            let centre = (-(dx * dx + dy * dy) / (2.0 * prior_sigma * prior_sigma)).exp();
            raw.data[i] = (0.55 * lc + 0.25 * cc + 0.20 * ed) * (0.85 + 0.30 * centre);
        }
    }
    let smoothed = blur_weighted(&raw, alpha, (0.25 * stride).clamp(0.7, 2.0), scratch);
    saturating_remap(&smoothed)
}

/// Saturating-normalise (`v/(v+0.35)`, a soft knee reaching ~0.74 at
/// `v = 1.0`) then remap into `[0.2, 1.0]`. A (near-)flat map — e.g. a
/// solid-colour input — collapses to the constant mid value `0.6` so flat
/// regions get an even, neutral weight instead of amplifying noise.
fn saturating_remap(smoothed: &Grid<f32>) -> Grid<f32> {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in &smoothed.data {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let mut out = Grid::new(smoothed.width, smoothed.height, 0.6f32).expect("grid dims validated");
    if !lo.is_finite() || hi - lo < 1e-6 {
        return out;
    }
    for (o, v) in out.data.iter_mut().zip(smoothed.data.iter()) {
        let curved = v / (v + 0.35);
        *o = (0.2 + 0.8 * curved).clamp(0.2, 1.0);
    }
    out
}

/// Nearest-resample a source-resolution map to working resolution
/// (centre-mapped, matching the bench `sample_nearest` convention).
pub fn resample_nearest(src: &Grid<f32>, out_w: u32, out_h: u32) -> Grid<f32> {
    if src.width == out_w && src.height == out_h {
        return src.clone();
    }
    let mut out = Grid::new(out_w, out_h, 0.0f32).expect("grid dims validated");
    if src.width == 0 || src.height == 0 || out_w == 0 || out_h == 0 {
        return out;
    }
    for y in 0..out_h {
        let sy = (((y as f32 + 0.5) * src.height as f32 / out_h as f32).floor() as u32)
            .min(src.height - 1);
        for x in 0..out_w {
            let sx = (((x as f32 + 0.5) * src.width as f32 / out_w as f32).floor() as u32)
                .min(src.width - 1);
            let oi = out.idx(x, y);
            out.data[oi] = src.get(sx, sy).copied().unwrap_or(0.0);
        }
    }
    out
}

/// Blend externally supplied (AI-assist) maps into the pure-math maps, per
/// ARCHITECTURE.md: edges `max(neural, 0.35·xdog)`; importance remapped
/// from `[0,1]` to background `[0.15, 0.35]` / foreground `[0.75, 1.0]`
/// (split at 0.5, clamped). Absent maps leave the pure-math result intact.
/// Polarity is never supplied externally in M2 (no ONNX yet).
pub fn blend_external(
    maps: &mut AnalysisMaps,
    neural_edge: Option<&Grid<f32>>,
    neural_importance: Option<&Grid<f32>>,
) {
    if let Some(ne) = neural_edge {
        for (e, n) in maps.edge_map.data.iter_mut().zip(ne.data.iter()) {
            *e = n.max(EXTERNAL_EDGE_FLOOR * *e).clamp(0.0, 1.0);
        }
    }
    if let Some(ni) = neural_importance {
        for (imp, v) in maps.importance_map.data.iter_mut().zip(ni.data.iter()) {
            let v = v.clamp(0.0, 1.0);
            *imp = if v < 0.5 {
                0.15 + 0.4 * v
            } else {
                (0.75 + 0.5 * (v - 0.5)).min(1.0)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Srgb8;
    use crate::preprocess::to_oklab_and_alpha;

    fn analyze_srgb(img: &Grid<Srgb8>, stride: f32) -> AnalysisMaps {
        let (lab, al) = to_oklab_and_alpha(img);
        analyze(&lab, &al, stride)
    }

    #[test]
    fn flat_image_has_no_edges_and_neutral_importance() {
        let g = Grid::new(16, 16, Srgb8::rgb(120, 120, 120)).expect("grid");
        let m = analyze_srgb(&g, 8.0);
        assert!(
            m.edge_map.data.iter().all(|v| *v < 0.01),
            "flat edge nonzero"
        );
        assert!(m.polarity_map.data.iter().all(|v| v.abs() < 0.01));
        assert!(m
            .importance_map
            .data
            .iter()
            .all(|v| (0.2..=1.0).contains(v)));
    }

    #[test]
    fn step_edge_is_strong_with_polarity_flip() {
        // Black left | white right. On the dark side of the boundary the
        // wide blur is brighter than the narrow blur -> d < 0 -> polarity
        // negative; on the bright side it flips positive.
        let mut g = Grid::new(32, 32, Srgb8::WHITE).expect("grid");
        for y in 0..32 {
            for x in 0..16 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::BLACK;
            }
        }
        let m = analyze_srgb(&g, 8.0);
        let dark_side = m.polarity_map.get(15, 16).copied().unwrap_or(0.0);
        let bright_side = m.polarity_map.get(16, 16).copied().unwrap_or(0.0);
        assert!(dark_side < -0.2, "dark-side polarity {dark_side}");
        assert!(bright_side > 0.2, "bright-side polarity {bright_side}");
        let e = m.edge_map.get(16, 16).copied().unwrap_or(0.0);
        assert!(e > 0.5, "boundary edge {e}");
    }

    #[test]
    fn thin_dark_and_bright_lines_have_opposite_polarity() {
        // 1px dark line on white (polarity < 0 at the line) and 1px bright
        // line on black (polarity > 0).
        let mut dark = Grid::new(32, 32, Srgb8::WHITE).expect("grid");
        let mut bright = Grid::new(32, 32, Srgb8::BLACK).expect("grid");
        for y in 0..32 {
            let i = dark.idx(16, y);
            dark.data[i] = Srgb8::BLACK;
            let j = bright.idx(16, y);
            bright.data[j] = Srgb8::WHITE;
        }
        let md = analyze_srgb(&dark, 8.0);
        let mb = analyze_srgb(&bright, 8.0);
        assert!(
            md.polarity_map.get(16, 16).copied().unwrap_or(0.0) < -0.2,
            "dark line polarity"
        );
        assert!(
            mb.polarity_map.get(16, 16).copied().unwrap_or(0.0) > 0.2,
            "bright line polarity"
        );
        assert!(md.edge_map.get(16, 16).copied().unwrap_or(0.0) > 0.3);
        assert!(mb.edge_map.get(16, 16).copied().unwrap_or(0.0) > 0.3);
    }

    #[test]
    fn external_blend_matches_spec_arithmetic() {
        let g = Grid::new(16, 16, Srgb8::rgb(200, 40, 40)).expect("grid");
        let mut m = analyze_srgb(&g, 8.0);
        // Neural edge 0.8 everywhere: max(0.8, 0.35·xdog≈0) = 0.8.
        let ne = Grid::new(16, 16, 0.8f32).expect("grid");
        // Neural importance 0.25 -> bg remap 0.15+0.4·0.25 = 0.25;
        // 0.9 -> fg remap 0.75+0.5·0.4 = 0.95.
        let mut ni_data = vec![0.25f32; 256];
        ni_data[0] = 0.9;
        let ni = Grid::from_vec(16, 16, ni_data).expect("grid");
        blend_external(&mut m, Some(&ne), Some(&ni));
        assert!(m.edge_map.data.iter().all(|v| (*v - 0.8).abs() < 1e-6));
        assert!((m.importance_map.data[0] - 0.95).abs() < 1e-6);
        assert!((m.importance_map.data[1] - 0.25).abs() < 1e-6);
        // Absent maps: pure-math maps untouched (flat red -> edge ~0).
        let mut m2 = analyze_srgb(&g, 8.0);
        blend_external(&mut m2, None, None);
        assert!(m2.edge_map.data.iter().all(|v| *v < 0.01));
    }

    #[test]
    fn resample_nearest_centre_mapping() {
        let src = Grid::from_vec(2, 2, vec![0.1, 0.2, 0.3, 0.4]).expect("grid");
        let up = resample_nearest(&src, 4, 4);
        assert_eq!(up.get(0, 0), Some(&0.1));
        assert_eq!(up.get(3, 0), Some(&0.2));
        assert_eq!(up.get(0, 3), Some(&0.3));
        assert_eq!(up.get(3, 3), Some(&0.4));
        let down = resample_nearest(&src, 1, 1);
        // Centre of 2x2 sampled at (0.5·2, 0.5·2) -> floor 1,1 -> 0.4.
        assert_eq!(down.get(0, 0), Some(&0.4));
    }

    #[test]
    fn tiny_images_do_not_panic() {
        for (w, h) in [(1u32, 1u32), (4, 4)] {
            let g = Grid::new(w, h, Srgb8::rgb(5, 6, 7)).expect("grid");
            let m = analyze_srgb(&g, 2.0);
            assert_eq!(m.edge_map.data.len(), (w * h) as usize);
        }
    }
}
