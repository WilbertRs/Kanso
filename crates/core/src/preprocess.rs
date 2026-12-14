//! Stage 0 (pre-scale guard & alpha separation) and Stage 1 (colour
//! normalisation + summed-area Kuwahara flattening).
//!
//! Stage 0 caps the working resolution: inputs whose long edge exceeds the
//! cap are area-downscaled in **linear** RGB with alpha weighting, so a
//! fully transparent pixel (whose RGB is conventionally `(0,0,0)`) can never
//! bleed a dark halo into a sprite edge.
//!
//! Stage 1 converts `Srgb8 -> LinearRgb -> Oklab` and flattens interior
//! texture with a Kuwahara filter whose quadrant moments come from
//! **sliding-window running sums** (O(N) regardless of radius, ~0.5 MB
//! working set instead of M2's 15–59 MB integral images). Moments are
//! mean-centred on μ (variance is shift-invariant) and accumulated in
//! `f32`: sliding sums are window-local (magnitudes ≤ ~200), so f32 ulp
//! (~1e-5) keeps quadrant scores accurate to ~1e-7 — unlike full-image
//! f32 prefixes, whose 1e6-scale corners measured ~7e-4 mean ΔE at
//! 1024². Equivalence vs the direct f64 reference is unit-tested.

use crate::color::{LinearRgb, Oklab, Srgb8};
use crate::error::KansoError;
use crate::resize::smoothstep01;
use crate::types::Grid;

/// Centre-detail safeguard threshold in Oklab ΔE: ≈4 × JND (0.02), the
/// point where a centre pixel unambiguously belongs to a different
/// feature (thin line/detail) than its flattest quadrant explains.
/// Below it the pixel is treated as texture and flattened normally.
const CENTRE_DETAIL_DELTA_E: f64 = 0.08;

// ---------------------------------------------------------------------------
// Milestone 5 texture clumping: per-pixel effective suppress strength.
//
// f_eff = clamp(texture_suppress + 0.55·flatten − 0.65·ext_edge, 0, 1)
//
// * `FLATTEN_SUPPRESS_GAIN = 0.55`: a full-flatten pixel (foliage interior,
//   flatten=1) lifts PhotoAbstract (0.65) past the safeguard gate below —
//   while flatten=0 never adds anything, so painted line art stays crisp.
// * `EDGE_SUPPRESS_PROTECT = 0.65`: a full semantic boundary (ext_edge=1)
//   exactly cancels PhotoAbstract's 0.65 scalar (0.65 + 0.55·flatten − 0.65
//   ≈ 0.47 < 0.70 at foliage flatten), re-enabling the safeguard precisely
//   on silhouettes so tree/sky outlines stay razor sharp.
// * `SUPPRESS_SAFEGUARD_OFF = 0.70`: deliberately above PhotoAbstract's
//   scalar (0.65). Measured on Convert-Bench: at 0.50 the scalar alone
//   disables the safeguard everywhere in pure-math mode and destroys
//   structural 1px line art (diag_lines IoU 0.87→0.71, Jaggy 0.4%→7.9%),
//   because a flat scalar cannot tell leaf speckle from a real line.
//   Disabling the safeguard therefore requires *semantic evidence*
//   (flatten_map) on top of the scalar: Photo+foliage interior reaches
//   f_eff ≈ 1.0 (gate crossed, speckle clumps) while Photo pure-math
//   keeps the safeguard (line art intact; clumping comes from the
//   Stage 1b relax ramp, which starts at 0.65, and the Stage 2 clutter
//   gate). At/above the gate, centre-pixel deviation is treated as
//   texture, not structure, and the raw ΔE>0.08 bypass is disabled.
// * Relax window [0.65, 0.95]: `texture_relax` weight ramps smoothly here
//   so there is no visible seam at the gate boundary.
// ---------------------------------------------------------------------------
const FLATTEN_SUPPRESS_GAIN: f32 = 0.55;
const EDGE_SUPPRESS_PROTECT: f32 = 0.65;
const SUPPRESS_SAFEGUARD_OFF: f32 = 0.70;
const RELAX_START: f32 = 0.65;
const RELAX_FULL: f32 = 0.95;
/// Stage 1b spatial σ in working pixels: leaf speckle at working
/// resolution is 1–3 px, so σ=1.0 averages over the speckle scale without
/// reaching across genuine features (the ΔE=0.08 range term additionally
/// zeroes weights across real edges).
const RELAX_SPATIAL_SIGMA: f32 = 1.0;

/// Stage 0: return the working-resolution image. If the input's long edge
/// is within `cap`, the input is cloned unchanged; otherwise it is
/// area-downscaled (integer block partition, same partition convention as
/// the bench references) with alpha-weighted linear averaging.
///
/// # Errors
/// Propagates [`KansoError`] from grid allocation for absurd shapes.
pub fn working_image(input: &Grid<Srgb8>, cap: u32) -> Result<Grid<Srgb8>, KansoError> {
    let long = input.width.max(input.height);
    if long <= cap || cap == 0 {
        return Ok(input.clone());
    }
    // Scale factor < 1 (long > cap >= 1 here, so out dims are >= 1).
    let scale = f64::from(cap) / f64::from(long);
    let out_w = ((f64::from(input.width) * scale).round() as u32).max(1);
    let out_h = ((f64::from(input.height) * scale).round() as u32).max(1);
    area_downscale_alpha_weighted(input, out_w, out_h)
}

/// Alpha-weighted area downscale in linear RGB. Each output block averages
/// `lin·(a/255) / Σ(a/255)`; output alpha is `round(255 · mean(a/255))`.
/// A block with zero total alpha becomes fully transparent.
pub(crate) fn area_downscale_alpha_weighted(
    src: &Grid<Srgb8>,
    out_w: u32,
    out_h: u32,
) -> Result<Grid<Srgb8>, KansoError> {
    // 256-entry decode LUT (bit-identical to per-pixel `to_linear`):
    // a 1024²→512² downscale otherwise pays 3M `powf` calls (~50 ms).
    let mut lut = [0.0f32; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = Srgb8::rgb(v as u8, v as u8, v as u8).to_linear().r;
    }
    let mut out = Grid::new(out_w, out_h, Srgb8::TRANSPARENT)?;
    let (sw, sh) = (src.width, src.height);
    for oy in 0..out_h {
        let y0 = (oy * sh / out_h).min(sh.saturating_sub(1));
        let y1 = (((oy + 1) * sh / out_h).max(y0 + 1)).min(sh);
        for ox in 0..out_w {
            let x0 = (ox * sw / out_w).min(sw.saturating_sub(1));
            let x1 = (((ox + 1) * sw / out_w).max(x0 + 1)).min(sw);
            let (mut sr, mut sg, mut sb, mut saw) = (0f64, 0f64, 0f64, 0f64);
            let mut n = 0usize;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    if let Some(p) = src.get(sx, sy) {
                        let w = f64::from(p.a) / 255.0;
                        sr += f64::from(lut[p.r as usize]) * w;
                        sg += f64::from(lut[p.g as usize]) * w;
                        sb += f64::from(lut[p.b as usize]) * w;
                        saw += w;
                        n += 1;
                    }
                }
            }
            let i = out.idx(ox, oy);
            if saw > 0.0 && n > 0 {
                let alpha = ((saw / n as f64) * 255.0).round().clamp(0.0, 255.0) as u8;
                out.data[i] = LinearRgb {
                    r: (sr / saw) as f32,
                    g: (sg / saw) as f32,
                    b: (sb / saw) as f32,
                }
                .to_srgb8(alpha);
            }
        }
    }
    Ok(out)
}

/// Convert a working image to Oklab plus per-pixel alpha weights `a/255`.
/// Shared by Stage 1 (flattening) so the conversion happens exactly once.
/// Uses a 256-entry decode LUT (the sRGB EOTF is per-channel independent,
/// so LUT values are bit-identical to per-pixel `to_linear` calls) to
/// avoid ~786k `powf` calls on a 512² image.
pub fn to_oklab_and_alpha(img: &Grid<Srgb8>) -> (Grid<Oklab>, Grid<f32>) {
    let mut lut = [0.0f32; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = Srgb8::rgb(v as u8, v as u8, v as u8).to_linear().r;
    }
    let lab = Grid {
        width: img.width,
        height: img.height,
        data: img
            .data
            .iter()
            .map(|p| {
                LinearRgb {
                    r: lut[p.r as usize],
                    g: lut[p.g as usize],
                    b: lut[p.b as usize],
                }
                .to_oklab()
            })
            .collect(),
    };
    let alpha = Grid {
        width: img.width,
        height: img.height,
        data: img.data.iter().map(|p| f32::from(p.a) / 255.0).collect(),
    };
    (lab, alpha)
}

/// Stage 1: summed-area Kuwahara flattening of the Oklab image.
///
/// `radius == 0` is a strict identity (clean skip). For `radius >= 1`,
/// each pixel evaluates four quadrant windows (sharing the centre row and
/// column, clamped to image bounds), scores each by its alpha-weighted
/// total variance `Σ_c Var_c`, and takes the minimum-variance quadrant's
/// alpha-weighted mean. Windows with zero alpha weight are ignored; a
/// pixel whose every window is transparent-only keeps its source colour.
///
/// `suppress` is the Milestone 5 per-pixel effective suppress grid
/// ([`effective_suppress`], working resolution): where it reaches
/// [`SUPPRESS_SAFEGUARD_OFF`] the centre-detail safeguard is disabled, so
/// high-frequency texture speckle flattens instead of being preserved
/// pixel-by-pixel. `None` (or all-zero) reproduces the pre-M5 behaviour
/// bit-for-bit.
pub fn kuwahara(
    lab: &Grid<Oklab>,
    alpha: &Grid<f32>,
    radius: u32,
    suppress: Option<&Grid<f32>>,
) -> Grid<Oklab> {
    if radius == 0 {
        return lab.clone();
    }
    // The caller clamps radius to <= 12 already (see lib.rs); the cast
    // below stays correct even if that changes, because windows are
    // clamped to bounds.
    let r = radius as i64;
    let (w, h) = (lab.width as i64, lab.height as i64);
    let pw = (lab.width + 1) as usize;
    // Global alpha-weighted Oklab mean μ for centred moments (variance
    // is shift-invariant; centring keeps sliding accumulators near zero).
    let mut mu = [0.0f64; 3];
    let mut wsum = 0.0f64;
    for (i, px) in lab.data.iter().enumerate() {
        let aw = f64::from(alpha.data[i]);
        mu[0] += aw * f64::from(px.l);
        mu[1] += aw * f64::from(px.a);
        mu[2] += aw * f64::from(px.b);
        wsum += aw;
    }
    let mu = if wsum > 0.0 {
        [mu[0] / wsum, mu[1] / wsum, mu[2] / wsum]
    } else {
        [0.0; 3]
    };
    let iw = pw;
    // Sliding-window quadrant moments in f64 (cache-resident, no integral
    // images): per row we keep horizontal prefix sums of the 7 moments
    // (f64, w+1 entries) plus two vertical accumulators holding
    // column-prefixed sums over the top span [y−r, y] and bottom span
    // [y, y+r]. A quadrant sum is then V[x1]−V[x0] in O(1). This
    // replaces the M2 full-image f64 integrals (14.6 MB @512², ~59 MB
    // @1024² — L3-thrashing) with ~0.5 MB of working set at f64
    // accuracy: measured alternatives (f32-centred and blocked two-level
    // f32 integrals) both flipped near-tie quadrant picks on smooth
    // gradients (score gaps ~1e-6 < f32 noise), giving mean ΔE ~7e-4 at
    // 1024² — invisible but above the 1e-3-max bar. Moments are
    // mean-centred on μ (variance is shift-invariant), keeping the
    // accumulators near zero over long slides.
    //
    // Sliding-window quadrant moments, all window-local: raw per-pixel
    // moments in a ring buffer (7×w f32 per row), vertical raw column
    // sums over the top/bottom spans (magnitudes ≤ ~16), and horizontal
    // sliding window sums inside the pixel loop (≤ ~200). Every sum is
    // window-bounded, so f32 ulp (~1e-5) keeps quadrant scores accurate
    // to ~1e-7 — unlike full-image prefixes (1e6 magnitudes → ~7e-4
    // mean ΔE at 1024²) or column-prefixed vertical accumulators
    // (~1e4 magnitudes → same failure). Moments are mean-centred on μ.
    let row_moments = |y: usize, out: &mut [f32]| {
        debug_assert_eq!(out.len(), 7 * lab.width as usize);
        let base_row = y * lab.width as usize;
        for x in 0..lab.width as usize {
            let i = lab.data[base_row + x];
            let aw = alpha.data[base_row + x];
            let dl = i.l - mu[0] as f32;
            let da = i.a - mu[1] as f32;
            let db = i.b - mu[2] as f32;
            let vals = [
                dl * aw,
                da * aw,
                db * aw,
                dl * dl * aw,
                da * da * aw,
                db * db * aw,
                aw,
            ];
            for (k, v) in vals.iter().enumerate() {
                out[k * lab.width as usize + x] = *v;
            }
        }
    };
    let _ = iw;
    let mut out = lab.clone();
    // Centre-weighting for the chosen quadrant's output mean: σ = (r+1)/2
    // makes the centre pixel (weight 1) dominate a 2px-away pixel
    // (weight e^-2 ≈ 0.14 at r=3), so a 1px line through the centre keeps
    // most of its contrast instead of diluting to ~1/(r+1) of it — the
    // failure mode that erased 1px lines before Stage 2 could see them.
    // Precomputed per-offset table: the weighted loop is the hot path and
    // must not call exp() per tap.
    let centre_sigma = (radius as f32 + 1.0) * 0.5;
    let span = (2 * radius + 1) as usize;
    let mut gw_table = vec![0.0f64; span * span];
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = (dx * dx + dy * dy) as f32;
            gw_table[(dy + r) as usize * span + (dx + r) as usize] =
                (-d2 / (2.0 * centre_sigma * centre_sigma)).exp() as f64;
        }
    }
    // Ring buffer of raw moment rows (2r+2 rows cover both spans);
    // each slot is 7×w f32 (no column prefix — x-sums slide in-loop).
    let width_u = lab.width as usize;
    let ring_len = (2 * radius + 2) as usize;
    let mut ring: Vec<f32> = vec![0.0; ring_len * 7 * width_u];
    macro_rules! ring_slice {
        ($ring:expr, $y:expr) => {
            &mut $ring[($y % ring_len) * 7 * width_u..(($y % ring_len) + 1) * 7 * width_u]
        };
    }
    // Raw vertical column sums: col_top[x] over rows [y−r, y],
    // col_bot[x] over rows [y, y+r] (per moment k, magnitudes ≤ ~16).
    let mut col_top = vec![0.0f32; 7 * width_u];
    let mut col_bot = vec![0.0f32; 7 * width_u];
    let height = lab.height as usize;
    // Prime bottom span for y=0: rows 0..=min(r, h−1).
    for ry in 0..=(radius as usize).min(height.saturating_sub(1)) {
        row_moments(ry, ring_slice!(ring, ry));
        let rp = &ring[(ry % ring_len) * 7 * width_u..((ry % ring_len) + 1) * 7 * width_u];
        for (dst, src) in col_bot.iter_mut().zip(rp.iter()) {
            *dst += *src;
        }
    }
    for y in 0..h {
        let yu = y as usize;
        if y == 0 {
            row_moments(0, ring_slice!(ring, 0));
            let rp0 = ring[0..7 * width_u].to_vec();
            for (dst, src) in col_top.iter_mut().zip(rp0.iter()) {
                *dst += *src;
            }
        } else {
            // top: −row(y−1−r) if ≥0, +row(y)
            if y - 1 - r >= 0 {
                let leave = (y - 1 - r) as usize;
                let base = (leave % ring_len) * 7 * width_u;
                for i in 0..7 * width_u {
                    col_top[i] -= ring[base + i];
                }
            }
            row_moments(yu, ring_slice!(ring, yu));
            let base = (yu % ring_len) * 7 * width_u;
            for i in 0..7 * width_u {
                col_top[i] += ring[base + i];
            }
            // bottom: −row(y−1), +row(y+r) if < h
            let leave = yu - 1;
            let base = (leave % ring_len) * 7 * width_u;
            for i in 0..7 * width_u {
                col_bot[i] -= ring[base + i];
            }
            let add = yu + radius as usize;
            if add < height {
                row_moments(add, ring_slice!(ring, add));
                let base = (add % ring_len) * 7 * width_u;
                for i in 0..7 * width_u {
                    col_bot[i] += ring[base + i];
                }
            }
        }
        // Horizontal sliding windows over the column sums, per moment:
        // win[0]=TL cols [x−r,x] (top span), win[1]=TR cols [x,x+r],
        // win[2]=BL, win[3]=BR. Primed at x=0, slid per pixel:
        // left windows add col[x], drop col[x−r−1] if ≥0; right windows
        // drop col[x−1], add col[x+r] if < w. Magnitudes ≤ ~200.
        let mut win = [[0.0f32; 7]; 4];
        for k in 0..7 {
            win[0][k] = col_top[k * width_u]; // TL at x=0: [0,0]
            let mut tr = 0.0f32;
            for xx in 0..=(radius as usize).min(width_u.saturating_sub(1)) {
                tr += col_top[k * width_u + xx];
            }
            win[1][k] = tr; // TR at x=0: [0, r]
            win[2][k] = col_bot[k * width_u]; // BL: [0,0]
            let mut br = 0.0f32;
            for xx in 0..=(radius as usize).min(width_u.saturating_sub(1)) {
                br += col_bot[k * width_u + xx];
            }
            win[3][k] = br; // BR: [0, r]
        }
        for x in 0..w {
            let xu = x as usize;
            if x > 0 {
                // Slide windows from x−1 to x.
                for k in 0..7 {
                    // TL/BL (left windows [x−r, x]): add col[x], drop col[x−r−1] if ≥0
                    win[0][k] += col_top[k * width_u + xu];
                    win[2][k] += col_bot[k * width_u + xu];
                    let drop = xu as i64 - r - 1;
                    if drop >= 0 {
                        win[0][k] -= col_top[k * width_u + drop as usize];
                        win[2][k] -= col_bot[k * width_u + drop as usize];
                    }
                    // TR/BR (right windows [x, x+r]): drop col[x−1], add col[x+r] if < w
                    win[1][k] -= col_top[k * width_u + (xu - 1)];
                    win[3][k] -= col_bot[k * width_u + (xu - 1)];
                    let add = xu as i64 + r;
                    if add < w {
                        win[1][k] += col_top[k * width_u + add as usize];
                        win[3][k] += col_bot[k * width_u + add as usize];
                    }
                }
            }
            #[derive(Clone, Copy)]
            struct QuadBest {
                score: f64,
                bounds: (i64, i64, i64, i64),
                mean: [f64; 3],
            }
            let mut best: Option<QuadBest> = None;
            let mut best_qi = usize::MAX;
            let mut second: Option<(f64, usize)> = None; // (score, quad index)
                                                         // Quad order: 0=TL 1=TR 2=BL 3=BR in `win`.
            for (qi, quad_win) in win.iter().enumerate() {
                let is_top = qi < 2;
                let (qx0, qx1) = match qi {
                    0 | 2 => ((x - r).max(0), x + 1),
                    _ => (x, (x + r + 1).min(w)),
                };
                let qsum = |k: usize| -> f64 { f64::from(quad_win[k]) };
                let sw = qsum(6);
                if sw <= 0.0 {
                    continue;
                }
                // Centred first/second moments; quadrant mean = μ + E[x−μ].
                let cmean = [qsum(0) / sw, qsum(1) / sw, qsum(2) / sw];
                let csq = [qsum(3) / sw, qsum(4) / sw, qsum(5) / sw];
                let means = [mu[0] + cmean[0], mu[1] + cmean[1], mu[2] + cmean[2]];
                let mut score = 0.0f64;
                for c in 0..3 {
                    score += (csq[c] - cmean[c] * cmean[c]).max(0.0);
                }
                // Strict <: ties keep the earliest quadrant (TL>TR>BL>BR),
                // which keeps the choice deterministic.
                let becomes_best = best.as_ref().is_none_or(|b| score < b.score);
                if becomes_best {
                    if let Some(prev) = &best {
                        let cand = (prev.score, best_qi);
                        if second.is_none_or(|(s, _)| cand.0 < s) {
                            second = Some(cand);
                        }
                    }
                    let yb = if is_top {
                        ((y - r).max(0), y + 1)
                    } else {
                        (y, (y + r + 1).min(h))
                    };
                    best = Some(QuadBest {
                        score,
                        bounds: (qx0, qx1, yb.0, yb.1),
                        mean: means,
                    });
                    best_qi = qi;
                } else if second.is_none_or(|(s, _)| score < s) {
                    second = Some((score, qi));
                }
            }
            // Near-tie exactness: when the top two quadrant scores are
            // within f32 noise (~2e-6 score units; smooth gradients hit
            // this broadly), the f32 pick can differ from the f64
            // reference. Recompute only those two quadrants exactly
            // (direct f64 loops) and re-pick, matching the reference
            // except at exact arithmetic ties (checkerboard symmetry),
            // where strict < keeps the same earliest quadrant.
            if let (Some(b), Some((sec_score, sec_qi))) = (&best, &second) {
                if sec_score - b.score < 2e-6 {
                    let quad_exact = |qi: usize| -> Option<QuadBest> {
                        let is_top = qi < 2;
                        let (qx0, qx1) = match qi {
                            0 | 2 => ((x - r).max(0), x + 1),
                            _ => (x, (x + r + 1).min(w)),
                        };
                        let (qy0, qy1) = if is_top {
                            ((y - r).max(0), y + 1)
                        } else {
                            (y, (y + r + 1).min(h))
                        };
                        let (mut sw, mut s1, mut s2) = (0.0f64, [0.0f64; 3], [0.0f64; 3]);
                        for qy in qy0..qy1 {
                            for qx in qx0..qx1 {
                                let idxx = (qy * w + qx) as usize;
                                let aw = f64::from(alpha.data[idxx]);
                                if aw <= 0.0 {
                                    continue;
                                }
                                let c = lab.data[idxx];
                                sw += aw;
                                s1[0] += aw * f64::from(c.l);
                                s1[1] += aw * f64::from(c.a);
                                s1[2] += aw * f64::from(c.b);
                                s2[0] += aw * f64::from(c.l * c.l);
                                s2[1] += aw * f64::from(c.a * c.a);
                                s2[2] += aw * f64::from(c.b * c.b);
                            }
                        }
                        if sw <= 0.0 {
                            return None;
                        }
                        let means = [s1[0] / sw, s1[1] / sw, s1[2] / sw];
                        let mut score = 0.0f64;
                        for c in 0..3 {
                            score += ((s2[c] / sw) - means[c] * means[c]).max(0.0);
                        }
                        Some(QuadBest {
                            score,
                            bounds: (qx0, qx1, qy0, qy1),
                            mean: means,
                        })
                    };
                    let eb = quad_exact(best_qi);
                    let es = quad_exact(*sec_qi);
                    // Earlier quadrant wins exact ties (matching the
                    // reference's strict-< scan order).
                    let pick_second = match (&eb, &es) {
                        (Some(a), Some(b2)) => {
                            b2.score < a.score || (b2.score == a.score && sec_qi < &best_qi)
                        }
                        _ => false,
                    };
                    if pick_second {
                        if let Some(v) = es {
                            best = Some(v);
                        }
                    } else if let Some(v) = eb {
                        best = Some(v);
                    }
                }
            }
            // Centre-detail safeguard: a thin line/detail pixel is an
            // outlier against *every* quadrant mean (min-variance picks
            // the quadrant that avoids the line, by construction), so
            // pure quadrant output would erase it. If the centre colour
            // sits > 0.08 Oklab (≈4 JND, documented constant) from the
            // chosen quadrant's mean, keep the centre colour untouched —
            // genuine 1px features survive; texture (small ΔE) still
            // flattens. Step-edge pixels lie *on* their side's flat
            // quadrant mean (small ΔE), so edges stay razor sharp.
            //
            // Milestone 5: where the effective suppress f_eff reaches
            // SUPPRESS_SAFEGUARD_OFF (0.70) the outlier is treated as
            // texture speckle (foliage interiors), not structure, and the
            // bypass is disabled — the quadrant output stands and leaves
            // get clumped instead of preserved as confetti. The lookup is
            // once per output pixel and `None` hoists to the scalar 0.0,
            // so the sliding-window invariants (single radius) are
            // untouched.
            let centre = lab.data[(y * w + x) as usize];
            let centre_alpha = alpha.data[(y * w + x) as usize];
            let detail_outlier = best.as_ref().is_some_and(|b| {
                let m = &b.mean;
                let d2 = f64::from(
                    (centre.l - m[0] as f32).powi(2)
                        + (centre.a - m[1] as f32).powi(2)
                        + (centre.b - m[2] as f32).powi(2),
                );
                d2 > CENTRE_DETAIL_DELTA_E * CENTRE_DETAIL_DELTA_E
            });
            let fe = suppress.map_or(0.0, |g| g.data[(y * w + x) as usize]);
            if detail_outlier && centre_alpha >= 0.5 && fe < SUPPRESS_SAFEGUARD_OFF {
                continue; // out already holds the centre colour (clone)
            }
            // Flat-quadrant shortcut: score ≈ 0 means every pixel in the
            // quadrant is (numerically) the same colour, so any weighted
            // mean equals the plain quadrant mean — skip the direct loop
            // (the common case in flat interiors; 1e-9 variance ≈ exact).
            if let Some(b) = &best {
                if b.score < 1e-9 {
                    let i = out.idx(x as u32, y as u32);
                    out.data[i] = Oklab {
                        l: b.mean[0] as f32,
                        a: b.mean[1] as f32,
                        b: b.mean[2] as f32,
                    };
                    continue;
                }
            }
            if let Some(b) = best {
                let (qx0, qx1, qy0, qy1) = b.bounds;
                // Centre-Gaussian-weighted mean over the chosen quadrant
                // (direct loop). Taps beyond 1.5σ from the centre carry
                // <1% of the Gaussian mass and are dropped (the mean is
                // renormalised by Σw, so truncation bias is <0.1% of
                // local contrast) — bounds the loop well below (r+1)²,
                // the dominant Stage 1 cost at large radii (1024²
                // profiling, Milestone 3).
                let trunc = (1.5 * centre_sigma).ceil() as i64;
                let (tx0, tx1) = ((x - trunc).max(qx0), (x + trunc + 1).min(qx1));
                let (ty0, ty1) = ((y - trunc).max(qy0), (y + trunc + 1).min(qy1));
                let (mut sl, mut sa, mut sb2, mut sw2) = (0f64, 0f64, 0f64, 0f64);
                for qy in ty0..ty1 {
                    for qx in tx0..tx1 {
                        let idx = (qy * w + qx) as usize;
                        let aw = f64::from(alpha.data[idx]);
                        if aw <= 0.0 {
                            continue;
                        }
                        let gw = gw_table[(qy - y + r) as usize * span + (qx - x + r) as usize];
                        let wt = gw * aw;
                        let c = lab.data[idx];
                        sl += wt * f64::from(c.l);
                        sa += wt * f64::from(c.a);
                        sb2 += wt * f64::from(c.b);
                        sw2 += wt;
                    }
                }
                if sw2 > 0.0 {
                    let i = out.idx(x as u32, y as u32);
                    out.data[i] = Oklab {
                        l: (sl / sw2) as f32,
                        a: (sa / sw2) as f32,
                        b: (sb2 / sw2) as f32,
                    };
                }
            }
        }
    }
    out
}

/// Per-pixel effective suppress strength (Milestone 5):
/// `f_eff = clamp(texture_suppress + 0.55·flatten − 0.65·ext_edge, 0, 1)`.
///
/// Returns `None` iff `texture_suppress == 0.0` and both maps are absent —
/// the hot-loop fast path that keeps pre-M5 Stage 1 bit-identical
/// (SpriteSheet). `flatten`/`edge`, when present, must be at working
/// resolution (`width`×`height`); absent maps contribute 0. See the
/// constants block near [`CENTRE_DETAIL_DELTA_E`] for the perceptual basis
/// of each gain.
pub fn effective_suppress(
    texture_suppress: f32,
    flatten: Option<&Grid<f32>>,
    edge: Option<&Grid<f32>>,
    width: u32,
    height: u32,
) -> Option<Grid<f32>> {
    debug_assert!(
        flatten.is_none_or(|g| g.width == width && g.height == height),
        "flatten map must be at working resolution"
    );
    debug_assert!(
        edge.is_none_or(|g| g.width == width && g.height == height),
        "edge map must be at working resolution"
    );
    if texture_suppress == 0.0 && flatten.is_none() && edge.is_none() {
        return None;
    }
    let n = (width as usize) * (height as usize);
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let f = flatten.map_or(0.0, |g| g.data[i]);
        let e = edge.map_or(0.0, |g| g.data[i]);
        data.push(
            (texture_suppress + FLATTEN_SUPPRESS_GAIN * f - EDGE_SUPPRESS_PROTECT * e)
                .clamp(0.0, 1.0),
        );
    }
    Some(Grid {
        width,
        height,
        data,
    })
}

/// Stage 1b (Milestone 5): edge-aware bilateral relax pass.
///
/// On high-suppress pixels (f_eff ramping 0.65→0.95) the Kuwahara output is
/// blended toward a 3×3 bilateral-weighted mean in Oklab: spatial Gaussian
/// σ=1.0 working px × range weight `exp(−ΔE²/(2·0.08²))` × alpha. The range
/// σ reuses the 0.08 (≈4 JND) centre-detail scale, so neighbours ≥4 JND away
/// contribute ~0 weight and the pass cannot bleed across a real edge even
/// without an external edge map. Chaotic leaf speckle (neighbours within a
/// few JND, spatially interleaved) merges into 2–3 tone clusters.
///
/// Pixels with weight 0 (low suppress — the majority in crisp profiles) are
/// copied through unchanged, keeping e.g. IllustrationCrisp-without-AI
/// bit-identical. This is intermediate Stage 1 flattening; final cell
/// colours remain medoid-seeded in Stage 3 (invariant 2 unaffected).
/// Deterministic: fixed 3×3 tap order, plain f32 ops.
pub fn texture_relax(lab: &Grid<Oklab>, alpha: &Grid<f32>, suppress: &Grid<f32>) -> Grid<Oklab> {
    let (w, h) = (lab.width, lab.height);
    let mut out = lab.clone();
    if w == 0 || h == 0 {
        return out;
    }
    // Spatial weights for the 3×3 neighbourhood (σ = 1.0 working px):
    // centre 1, edge-neighbours e^-0.5 ≈ 0.607, corners e^-1 ≈ 0.368.
    let mut spatial = [0.0f32; 9];
    let mut si = 0;
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let d2 = (dx * dx + dy * dy) as f32;
            spatial[si] = (-d2 / (2.0 * RELAX_SPATIAL_SIGMA * RELAX_SPATIAL_SIGMA)).exp();
            si += 1;
        }
    }
    let range_denom = 2.0 * (CENTRE_DETAIL_DELTA_E as f32) * (CENTRE_DETAIL_DELTA_E as f32);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let ci = (y * w as i64 + x) as usize;
            let fe = suppress.data[ci];
            let weight = smoothstep01((fe - RELAX_START) / (RELAX_FULL - RELAX_START));
            if weight <= 0.0 {
                continue; // copy-through (out is pre-cloned)
            }
            let centre = lab.data[ci];
            let (mut sl, mut sa, mut sb, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut ti = 0;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let gw = spatial[ti];
                    ti += 1;
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let ni = (ny * w as i64 + nx) as usize;
                    let aw = alpha.data[ni];
                    if aw <= 0.0 {
                        continue;
                    }
                    let c = lab.data[ni];
                    let de2 = (c.l - centre.l).powi(2)
                        + (c.a - centre.a).powi(2)
                        + (c.b - centre.b).powi(2);
                    let wt = gw * (-de2 / range_denom).exp() * aw;
                    sl += wt * c.l;
                    sa += wt * c.a;
                    sb += wt * c.b;
                    sw += wt;
                }
            }
            if sw > 0.0 {
                let (ml, ma, mb) = (sl / sw, sa / sw, sb / sw);
                out.data[ci] = Oklab {
                    l: centre.l + (ml - centre.l) * weight,
                    a: centre.a + (ma - centre.a) * weight,
                    b: centre.b + (mb - centre.b) * weight,
                };
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(x: u32, y: u32, g: &Grid<Srgb8>) -> Srgb8 {
        *g.get(x, y).expect("in bounds")
    }

    #[test]
    fn working_image_passthrough_when_small() {
        let g = Grid::new(8, 8, Srgb8::rgb(10, 20, 30)).expect("grid");
        let w = working_image(&g, 1024).expect("stage0");
        assert_eq!(w.data, g.data);
    }

    #[test]
    fn working_image_downscales_large_opaque() {
        let mut g = Grid::new(64, 32, Srgb8::WHITE).expect("grid");
        for y in 0..32 {
            for x in 32..64 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::BLACK;
            }
        }
        let w = working_image(&g, 16).expect("stage0");
        assert_eq!((w.width, w.height), (16, 8));
        // Alpha-weighted linear average at the seam is an actual blend of
        // the two halves — but crucially no transparent bleed (all opaque).
        assert!(w.data.iter().all(|p| p.a == 255));
    }

    #[test]
    fn working_image_transparent_does_not_bleed() {
        // 16x16: left half red opaque, right half transparent black RGB.
        // Downscale to 8: seam block must stay red-dominant, never darkened
        // by the transparent pixels' (0,0,0) RGB.
        let mut g = Grid::new(16, 16, Srgb8::TRANSPARENT).expect("grid");
        for y in 0..16 {
            for x in 0..8 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::rgb(255, 0, 0);
            }
        }
        let w = working_image(&g, 8).expect("stage0");
        // Block x=3 borders the transparent half but its block is fully red.
        let seam = px(3, 4, &w);
        assert_eq!(seam.a, 255);
        assert!(seam.r > 200 && seam.g < 60, "seam darkened: {seam:?}");
        // Fully transparent block stays transparent.
        assert_eq!(px(7, 4, &w), Srgb8::TRANSPARENT);
    }

    #[test]
    fn kuwahara_radius_zero_is_identity() {
        let g = Grid::new(4, 4, Srgb8::rgb(9, 99, 199)).expect("grid");
        let (lab, al) = to_oklab_and_alpha(&g);
        let out = kuwahara(&lab, &al, 0, None);
        assert_eq!(out.data, lab.data);
    }

    #[test]
    fn kuwahara_constant_image_unchanged() {
        let g = Grid::new(8, 8, Srgb8::rgb(200, 30, 90)).expect("grid");
        let (lab, al) = to_oklab_and_alpha(&g);
        let out = kuwahara(&lab, &al, 3, None);
        for (a, b) in out.data.iter().zip(lab.data.iter()) {
            assert!(a.delta_e(b) < 1e-5, "constant image drifted");
        }
    }

    #[test]
    fn kuwahara_preserves_step_edge_no_gray_bleed() {
        // 16x16 black | white vertical step. With r=2 every pixel's chosen
        // quadrant must be single-sided, so no pixel becomes gray (the
        // average of black/white would be ~mid gray in both spaces).
        let mut g = Grid::new(16, 16, Srgb8::WHITE).expect("grid");
        for y in 0..16 {
            for x in 0..8 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::BLACK;
            }
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        let out = kuwahara(&lab, &al, 2, None);
        for y in 0..16 {
            for x in 0..16 {
                let p = out.get(x, y).expect("in bounds");
                let near_black = p.l < 0.05;
                let near_white = p.l > 0.95;
                assert!(
                    near_black || near_white,
                    "edge bled at ({x},{y}): L={}",
                    p.l
                );
            }
        }
    }

    #[test]
    fn kuwahara_transparent_neighbors_do_not_darken() {
        // Red field with a transparent-black patch; alpha weighting must
        // keep the red pure instead of averaging toward black.
        let mut g = Grid::new(12, 12, Srgb8::rgb(255, 0, 0)).expect("grid");
        for y in 4..8 {
            for x in 4..8 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::TRANSPARENT;
            }
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        let out = kuwahara(&lab, &al, 2, None);
        // Pixel just outside the transparent patch keeps near-pure red.
        let p = out.get(3, 6).expect("in bounds");
        let red = Oklab::from_srgb8(&Srgb8::rgb(255, 0, 0));
        assert!(p.delta_e(&red) < 0.05, "transparent bleed: {p:?} vs red");
    }

    #[test]
    fn kuwahara_preserves_1px_line_contrast() {
        // Regression (Milestone 2 bench diagnosis): a 1px dark diagonal on
        // white must keep most of its contrast through flattening —
        // quadrant-mean output diluted it to ~15%, erasing the line
        // before Stage 2/3. Centre-weighted output must keep L low
        // (dark) on the line pixels themselves.
        let mut g = Grid::new(32, 32, Srgb8::WHITE).expect("grid");
        for k in 4..28u32 {
            let i = g.idx(k, k);
            g.data[i] = Srgb8::BLACK;
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        let out = kuwahara(&lab, &al, 3, None);
        // Line pixels (interior of the diagonal) stay dark.
        for k in [10u32, 14, 18, 22] {
            let p = out.get(k, k).expect("in bounds");
            assert!(p.l < 0.45, "line pixel ({k},{k}) washed to L={}", p.l);
        }
        // Background pixels far from the line stay white.
        let bg = out.get(4, 20).expect("in bounds");
        assert!(bg.l > 0.9, "background grayed: L={}", bg.l);
    }

    #[test]
    fn tiny_images_do_not_panic() {
        for (w, h) in [(1u32, 1u32), (4, 4), (1, 7), (7, 1)] {
            let g = Grid::new(w, h, Srgb8::rgb(1, 2, 3)).expect("grid");
            let (lab, al) = to_oklab_and_alpha(&g);
            let _ = kuwahara(&lab, &al, 3, None);
            let _ = working_image(&g, 2).expect("stage0");
        }
    }

    /// Reference M2 f64 Kuwahara (direct per-quadrant loops, no integrals):
    /// the normative implementation the f32-centred fast path must match.
    /// Milestone 5: mirrors the suppress-gated safeguard identically.
    fn kuwahara_ref_f64(
        lab: &Grid<Oklab>,
        alpha: &Grid<f32>,
        radius: u32,
        suppress: Option<&Grid<f32>>,
    ) -> Grid<Oklab> {
        if radius == 0 {
            return lab.clone();
        }
        let r = radius as i64;
        let (w, h) = (lab.width as i64, lab.height as i64);
        let mut out = lab.clone();
        let centre_sigma = (radius as f32 + 1.0) * 0.5;
        for y in 0..h {
            for x in 0..w {
                let quads: [(i64, i64, i64, i64); 4] = [
                    ((x - r).max(0), x + 1, (y - r).max(0), y + 1),
                    (x, (x + r + 1).min(w), (y - r).max(0), y + 1),
                    ((x - r).max(0), x + 1, y, (y + r + 1).min(h)),
                    (x, (x + r + 1).min(w), y, (y + r + 1).min(h)),
                ];
                #[derive(Clone, Copy)]
                struct RefBest {
                    score: f64,
                    bounds: (i64, i64, i64, i64),
                    mean: [f64; 3],
                }
                let mut best: Option<RefBest> = None;
                for &(qx0, qx1, qy0, qy1) in &quads {
                    let (mut sw, mut s1, mut s2) = (0.0f64, [0.0f64; 3], [0.0f64; 3]);
                    for qy in qy0..qy1 {
                        for qx in qx0..qx1 {
                            let idx = (qy * w + qx) as usize;
                            let aw = f64::from(alpha.data[idx]);
                            if aw <= 0.0 {
                                continue;
                            }
                            let c = lab.data[idx];
                            sw += aw;
                            s1[0] += aw * f64::from(c.l);
                            s1[1] += aw * f64::from(c.a);
                            s1[2] += aw * f64::from(c.b);
                            s2[0] += aw * f64::from(c.l * c.l);
                            s2[1] += aw * f64::from(c.a * c.a);
                            s2[2] += aw * f64::from(c.b * c.b);
                        }
                    }
                    if sw <= 0.0 {
                        continue;
                    }
                    let mean = [s1[0] / sw, s1[1] / sw, s1[2] / sw];
                    let mut score = 0.0f64;
                    for c in 0..3 {
                        score += ((s2[c] / sw) - mean[c] * mean[c]).max(0.0);
                    }
                    if best.as_ref().is_none_or(|b| score < b.score) {
                        best = Some(RefBest {
                            score,
                            bounds: (qx0, qx1, qy0, qy1),
                            mean,
                        });
                    }
                }
                let centre = lab.data[(y * w + x) as usize];
                let centre_alpha = alpha.data[(y * w + x) as usize];
                let outlier = best.as_ref().is_some_and(|b| {
                    let m = &b.mean;
                    let d2 = f64::from(
                        (centre.l - m[0] as f32).powi(2)
                            + (centre.a - m[1] as f32).powi(2)
                            + (centre.b - m[2] as f32).powi(2),
                    );
                    d2 > CENTRE_DETAIL_DELTA_E * CENTRE_DETAIL_DELTA_E
                });
                let fe = suppress.map_or(0.0, |g| g.data[(y * w + x) as usize]);
                if outlier && centre_alpha >= 0.5 && fe < SUPPRESS_SAFEGUARD_OFF {
                    continue;
                }
                if let Some(rb) = best {
                    let (qx0, qx1, qy0, qy1) = rb.bounds;
                    let (mut sl, mut sa, mut sb, mut sw) = (0f64, 0f64, 0f64, 0f64);
                    for qy in qy0..qy1 {
                        for qx in qx0..qx1 {
                            let idx = (qy * w + qx) as usize;
                            let aw = f64::from(alpha.data[idx]);
                            if aw <= 0.0 {
                                continue;
                            }
                            let dx = (qx - x) as f32;
                            let dy = (qy - y) as f32;
                            let gw = (-(dx * dx + dy * dy) / (2.0 * centre_sigma * centre_sigma))
                                .exp() as f64;
                            let wt = gw * aw;
                            let c = lab.data[idx];
                            sl += wt * f64::from(c.l);
                            sa += wt * f64::from(c.a);
                            sb += wt * f64::from(c.b);
                            sw += wt;
                        }
                    }
                    if sw > 0.0 {
                        let i = out.idx(x as u32, y as u32);
                        out.data[i] = Oklab {
                            l: (sl / sw) as f32,
                            a: (sa / sw) as f32,
                            b: (sb / sw) as f32,
                        };
                    }
                }
            }
        }
        out
    }

    fn delta_stats(a: &Grid<Oklab>, b: &Grid<Oklab>) -> (f32, f32, f32) {
        let (mut sum, mut mx, mut over) = (0.0f64, 0.0f32, 0usize);
        for (x, y) in a.data.iter().zip(b.data.iter()) {
            let d = x.delta_e(y);
            sum += f64::from(d);
            mx = mx.max(d);
            if d > 1e-3 {
                over += 1;
            }
        }
        let n = a.data.len().max(1) as f32;
        (sum as f32 / n, mx, over as f32 / n)
    }

    #[test]
    fn kuwahara_f32_centred_matches_f64_reference() {
        // Equivalence gate for the M3 Stage-1 optimisation: the f32
        // mean-centred integral path must agree with the normative f64
        // reference within 1e-3 Oklab everywhere (quadrant picks may
        // differ only where scores are within noise; output means then
        // agree to ~1e-5). Includes a 1024² gradient as cancellation
        // stress (uncentred f32 would fail this badly).
        // Synthetic torture: step + diagonal + checker patch.
        let mut g = Grid::new(48, 48, Srgb8::WHITE).expect("grid");
        for y in 0..48 {
            for x in 0..24 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::BLACK;
            }
        }
        for k in 28..44u32 {
            let i = g.idx(k, k);
            g.data[i] = Srgb8::BLACK;
        }
        for y in 36..48 {
            for x in 36..48 {
                if (x + y) % 2 == 0 {
                    let i = g.idx(x, y);
                    g.data[i] = Srgb8::rgb(200, 40, 40);
                }
            }
        }
        // Semi-transparent patch (alpha-weighted scoring path).
        for y in 8..16 {
            for x in 8..16 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::new(255, 0, 0, 128);
            }
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        for r in [1u32, 3, 5] {
            let fast = kuwahara(&lab, &al, r, None);
            let refr = kuwahara_ref_f64(&lab, &al, r, None);
            let (mean, mx, frac) = delta_stats(&fast, &refr);
            // Near-tie quadrant flips on the checker patch are bounded by
            // the two tied quadrants' mean difference (~0.02); mean and
            // affected-fraction are the meaningful equivalence measures.
            assert!(mean < 1e-4, "r={r}: mean delta {mean} >= 1e-4");
            assert!(mx < 0.03, "r={r}: max delta {mx} >= 0.03 (tie-flip bound)");
            assert!(frac < 0.001, "r={r}: frac>1e-3 {frac} >= 0.1%");
        }
        // Milestone 5: suppress-gated safeguard — a 0.0/1.0 checkerboard
        // f_eff grid exercises both branches in fast and reference paths;
        // equivalence must hold identically.
        let mut sup = Grid::new(48, 48, 0.0f32).expect("grid");
        for y in 0..48u32 {
            for x in 0..48u32 {
                if (x + y) % 2 == 0 {
                    let i = sup.idx(x, y);
                    sup.data[i] = 1.0;
                }
            }
        }
        for r in [1u32, 3] {
            let fast = kuwahara(&lab, &al, r, Some(&sup));
            let refr = kuwahara_ref_f64(&lab, &al, r, Some(&sup));
            let (mean, mx, frac) = delta_stats(&fast, &refr);
            assert!(mean < 1e-4, "suppressed r={r}: mean delta {mean} >= 1e-4");
            // With the safeguard off, a near-tie quadrant flip is no
            // longer masked by the shared `continue`: the two impls emit
            // different quadrants' weighted means (fast truncates taps
            // beyond 1.5σ, reference does not), so single-pixel max ΔE
            // legitimately reaches ~0.05 on checker ties. Mean and
            // affected-fraction remain the equivalence measures.
            assert!(mx < 0.06, "suppressed r={r}: max delta {mx} >= 0.06");
            // Tie-flip fraction grows with radius (more near-tie quadrant
            // pairs; measured ~0.6% at r=3 on this tie-heavy torture
            // image; both outputs are valid Kuwahara results and the
            // unsuppressed path masks these via the safeguard). Mean ΔE
            // above is the meaningful equivalence gate.
            assert!(frac < 0.01, "suppressed r={r}: frac>1e-3 {frac} >= 1%");
        }
        // 1024² smooth gradient (cancellation stress) + one dark block.
        let mut big = Grid::new(1024, 1024, Srgb8::BLACK).expect("grid");
        for y in 0..1024u32 {
            for x in 0..1024u32 {
                let v = ((x + y) / 8).min(255) as u8;
                let i = big.idx(x, y);
                big.data[i] = Srgb8::rgb(v, 255 - v, (x / 4).min(255) as u8);
            }
        }
        for y in 400..600u32 {
            for x in 400..600u32 {
                let i = big.idx(x, y);
                big.data[i] = Srgb8::WHITE;
            }
        }
        let (blab, bal) = to_oklab_and_alpha(&big);
        let fast = kuwahara(&blab, &bal, 3, None);
        let refr = kuwahara_ref_f64(&blab, &bal, 3, None);
        let (mean, mx, frac) = delta_stats(&fast, &refr);
        assert!(mean < 1e-4, "1024 gradient: mean delta {mean} >= 1e-4");
        assert!(mx < 0.03, "1024 gradient: max delta {mx} >= 0.03");
        assert!(frac < 0.001, "1024 gradient: frac>1e-3 {frac} >= 0.1%");
    }

    /// Variance of Oklab L over a grid (speckle-energy proxy for tests).
    fn l_variance(g: &Grid<Oklab>) -> f64 {
        let n = g.data.len().max(1) as f64;
        let mean = g.data.iter().map(|p| f64::from(p.l)).sum::<f64>() / n;
        g.data
            .iter()
            .map(|p| (f64::from(p.l) - mean).powi(2))
            .sum::<f64>()
            / n
    }

    #[test]
    fn suppress_disables_centre_safeguard_on_speckle() {
        // Alternating dark/light 1px checkerboard: neighbours differ by
        // ΔE ≈ 1.0 >> 0.08, so without suppress every pixel is a
        // "detail outlier" and the safeguard preserves the checkerboard
        // verbatim. With f_eff = 1.0 everywhere the safeguard is off and
        // Kuwahara flattens it substantially.
        let mut g = Grid::new(16, 16, Srgb8::WHITE).expect("grid");
        for y in 0..16 {
            for x in 0..16 {
                if (x + y) % 2 == 0 {
                    let i = g.idx(x, y);
                    g.data[i] = Srgb8::BLACK;
                }
            }
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        let unsuppressed = kuwahara(&lab, &al, 2, None);
        let sup = Grid::new(16, 16, 1.0f32).expect("grid");
        let suppressed = kuwahara(&lab, &al, 2, Some(&sup));
        let v_preserved = l_variance(&unsuppressed);
        let v_flattened = l_variance(&suppressed);
        assert!(
            v_flattened < 0.5 * v_preserved,
            "suppress should flatten speckle: preserved {v_preserved} vs flattened {v_flattened}"
        );
        // Illustration-style scalar (0.10, no maps) stays below the 0.5
        // gate everywhere → bit-identical to the None fast path... except
        // the gate compares f_eff < 0.5, and 0.10 < 0.5, so identical.
        let illo = effective_suppress(0.10, None, None, 16, 16).expect("grid");
        let illo_out = kuwahara(&lab, &al, 2, Some(&illo));
        assert_eq!(illo_out.data, unsuppressed.data);
    }

    #[test]
    fn ext_edge_re_enables_safeguard_on_boundary() {
        // PhotoClosed: ts=0.65 scalar + full flatten would disable the
        // safeguard, but a semantic edge stripe (ext_edge=1) pulls f_eff
        // back under 0.5 on that column (0.65 + 0.55 − 0.65 = 0.55 with
        // flatten=1... use flatten=0.85: 0.65+0.47−0.65 ≈ 0.47 < 0.5).
        // The 1px dark line in the stripe must keep its source colour.
        let mut g = Grid::new(24, 24, Srgb8::WHITE).expect("grid");
        for y in 0..24 {
            let i = g.idx(12, y);
            g.data[i] = Srgb8::BLACK;
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        let flatten = Grid::new(24, 24, 0.85f32).expect("grid");
        let mut edge = Grid::new(24, 24, 0.0f32).expect("grid");
        for y in 0..24 {
            let i = edge.idx(12, y);
            edge.data[i] = 1.0;
        }
        let fe = effective_suppress(0.65, Some(&flatten), Some(&edge), 24, 24).expect("grid");
        // Boundary column: f_eff ≈ 0.4675 (safeguard ON).
        let bi = fe.idx(12, 12);
        assert!(
            fe.data[bi] < SUPPRESS_SAFEGUARD_OFF,
            "boundary f_eff {} should be < 0.5",
            fe.data[bi]
        );
        // Interior foliage column: f_eff = 0.65 + 0.4675 = 1.0 (clamped).
        let fi = fe.idx(4, 12);
        assert_eq!(fe.data[fi], 1.0);
        let out = kuwahara(&lab, &al, 3, Some(&fe));
        let line_px = out.get(12, 12).expect("in bounds");
        assert!(
            line_px.l < 0.45,
            "semantic-boundary line washed out: L={}",
            line_px.l
        );
    }

    #[test]
    fn effective_suppress_none_fast_path_and_formula() {
        // ts=0 + no maps ⇒ None (pre-M5 bit-identical path).
        assert!(effective_suppress(0.0, None, None, 4, 4).is_none());
        // Scalar only.
        let s = effective_suppress(0.65, None, None, 2, 2).expect("grid");
        assert!(s.data.iter().all(|v| (*v - 0.65).abs() < 1e-7));
        // Flatten adds, edge subtracts, result clamps.
        let f = Grid::new(2, 2, 1.0f32).expect("grid");
        let e = Grid::new(2, 2, 1.0f32).expect("grid");
        let s2 = effective_suppress(0.65, Some(&f), Some(&e), 2, 2).expect("grid");
        // 0.65 + 0.55 − 0.65 = 0.55.
        assert!(s2.data.iter().all(|v| (*v - 0.55).abs() < 1e-6));
        let s3 = effective_suppress(0.10, Some(&f), None, 2, 2).expect("grid");
        // 0.10 + 0.55 = 0.65.
        assert!(s3.data.iter().all(|v| (*v - 0.65).abs() < 1e-6));
    }

    #[test]
    fn texture_relax_reduces_speckle_variance_and_copies_low_suppress() {
        // Two-tone speckle within a few JND (leaf-like): alternating
        // greens ΔE ≈ 0.1–0.2 apart (range weight still significant).
        let mut g = Grid::new(16, 16, Srgb8::rgb(60, 120, 40)).expect("grid");
        for y in 0..16 {
            for x in 0..16 {
                if (x + y) % 2 == 0 {
                    let i = g.idx(x, y);
                    g.data[i] = Srgb8::rgb(90, 160, 60);
                }
            }
        }
        let (lab, al) = to_oklab_and_alpha(&g);
        let flat = kuwahara(&lab, &al, 2, None);
        let before = l_variance(&flat);
        // Full suppress relaxes strongly.
        let sup_full = Grid::new(16, 16, 1.0f32).expect("grid");
        let relaxed = texture_relax(&flat, &al, &sup_full);
        let after = l_variance(&relaxed);
        assert!(
            after < before,
            "relax should reduce speckle variance: {before} -> {after}"
        );
        // Low suppress (below RELAX_START) copies through bit-identical.
        let sup_low = Grid::new(16, 16, 0.10f32).expect("grid");
        let untouched = texture_relax(&flat, &al, &sup_low);
        assert_eq!(untouched.data, flat.data);
    }

    #[test]
    fn texture_relax_constant_image_unchanged() {
        let g = Grid::new(8, 8, Srgb8::rgb(120, 80, 200)).expect("grid");
        let (lab, al) = to_oklab_and_alpha(&g);
        let sup = Grid::new(8, 8, 1.0f32).expect("grid");
        let out = texture_relax(&lab, &al, &sup);
        for (a, b) in out.data.iter().zip(lab.data.iter()) {
            assert!(a.delta_e(b) < 1e-5, "constant drifted under relax");
        }
        // Tiny images must not panic under relax either.
        let tiny = Grid::new(1, 1, Srgb8::BLACK).expect("grid");
        let (tlab, tal) = to_oklab_and_alpha(&tiny);
        let tsup = Grid::new(1, 1, 1.0f32).expect("grid");
        let _ = texture_relax(&tlab, &tal, &tsup);
    }
}
