//! Stage 0 (pre-scale guard & alpha separation) and Stage 1 (colour
//! normalisation + summed-area Kuwahara flattening).
//!
//! Stage 0 caps the working resolution: inputs whose long edge exceeds the
//! cap are area-downscaled in **linear** RGB with alpha weighting, so a
//! fully transparent pixel (whose RGB is conventionally `(0,0,0)`) can never
//! bleed a dark halo into a sprite edge.
//!
//! Stage 1 converts `Srgb8 -> LinearRgb -> Oklab` and flattens interior
//! texture with a summed-area (integral-image) Kuwahara filter. Seven
//! `f64` prefix-sum images (`L, a, b, L², a², b²`, alpha weight) give O(1)
//! alpha-weighted mean/variance for any quadrant window, in O(N) total
//! regardless of radius. `f64` (not `f32`) prefix sums are deliberate:
//! at 1024×1024 the running sums of squares reach ~1e6 scale, where `f32`
//! cancellation in `E[x²] − E[x]²` would eat several significant digits.

use crate::color::{LinearRgb, Oklab, Srgb8};
use crate::error::KansoError;
use crate::types::Grid;

/// Centre-detail safeguard threshold in Oklab ΔE: ≈4 × JND (0.02), the
/// point where a centre pixel unambiguously belongs to a different
/// feature (thin line/detail) than its flattest quadrant explains.
/// Below it the pixel is treated as texture and flattened normally.
const CENTRE_DETAIL_DELTA_E: f64 = 0.08;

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
                        let lin = p.to_linear();
                        sr += f64::from(lin.r) * w;
                        sg += f64::from(lin.g) * w;
                        sb += f64::from(lin.b) * w;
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
pub fn kuwahara(lab: &Grid<Oklab>, alpha: &Grid<f32>, radius: u32) -> Grid<Oklab> {
    if radius == 0 {
        return lab.clone();
    }
    // The caller clamps radius to <= 12 already (see lib.rs); the cast
    // below stays correct even if that changes, because windows are
    // clamped to bounds.
    let r = radius as i64;
    let (w, h) = (lab.width as i64, lab.height as i64);
    let pw = (lab.width + 1) as usize;
    // Seven f64 integral images laid out as one buffer index:
    // [L, a, b, L², a², b², w] each (h+1)×(w+1).
    let iw = pw;
    let ih = (lab.height + 1) as usize;
    let mut sat = vec![0f64; 7 * iw * ih];
    for y in 0..lab.height as usize {
        for x in 0..lab.width as usize {
            let i = lab.data[y * lab.width as usize + x];
            let aw = f64::from(alpha.data[y * lab.width as usize + x]);
            let vals = [
                f64::from(i.l),
                f64::from(i.a),
                f64::from(i.b),
                f64::from(i.l * i.l),
                f64::from(i.a * i.a),
                f64::from(i.b * i.b),
                aw,
            ];
            for (k, v) in vals.iter().enumerate() {
                let base = k * iw * ih;
                let dst = base + (y + 1) * iw + (x + 1);
                let up = sat[base + y * iw + (x + 1)];
                let left = sat[base + (y + 1) * iw + x];
                let ul = sat[base + y * iw + x];
                sat[dst] = v + up + left - ul;
            }
        }
    }
    // Inclusive-exclusive rectangle sum over [x0,x1) × [y0,y1) (bounds
    // already usize — hoisted out of the per-moment loop).
    let iw_us = iw;
    let rect = |sat: &[f64], k: usize, x0: usize, x1: usize, y0: usize, y1: usize| -> f64 {
        let base = k * iw_us * ih;
        sat[base + y1 * iw_us + x1] - sat[base + y0 * iw_us + x1] - sat[base + y1 * iw_us + x0]
            + sat[base + y0 * iw_us + x0]
    };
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
    for y in 0..h {
        for x in 0..w {
            // Quadrant bounds (x0, x1, y0, y1), sharing the centre row/col.
            let quads: [(i64, i64, i64, i64); 4] = [
                ((x - r).max(0), x + 1, (y - r).max(0), y + 1), // TL
                (x, (x + r + 1).min(w), (y - r).max(0), y + 1), // TR
                ((x - r).max(0), x + 1, y, (y + r + 1).min(h)), // BL
                (x, (x + r + 1).min(w), y, (y + r + 1).min(h)), // BR
            ];
            #[derive(Clone, Copy)]
            struct QuadBest {
                score: f64,
                bounds: (i64, i64, i64, i64),
                mean: [f64; 3],
            }
            let mut best: Option<QuadBest> = None;
            for &(qx0, qx1, qy0, qy1) in &quads {
                let (ux0, ux1, uy0, uy1) = (qx0 as usize, qx1 as usize, qy0 as usize, qy1 as usize);
                let sw = rect(&sat, 6, ux0, ux1, uy0, uy1);
                if sw <= 0.0 {
                    continue;
                }
                let means = [
                    rect(&sat, 0, ux0, ux1, uy0, uy1) / sw,
                    rect(&sat, 1, ux0, ux1, uy0, uy1) / sw,
                    rect(&sat, 2, ux0, ux1, uy0, uy1) / sw,
                ];
                let sq = [
                    rect(&sat, 3, ux0, ux1, uy0, uy1) / sw,
                    rect(&sat, 4, ux0, ux1, uy0, uy1) / sw,
                    rect(&sat, 5, ux0, ux1, uy0, uy1) / sw,
                ];
                let mut score = 0.0f64;
                for c in 0..3 {
                    score += (sq[c] - means[c] * means[c]).max(0.0);
                }
                // Strict <: ties keep the earliest quadrant (TL>TR>BL>BR),
                // which keeps the choice deterministic.
                if best.as_ref().is_none_or(|b| score < b.score) {
                    best = Some(QuadBest {
                        score,
                        bounds: (qx0, qx1, qy0, qy1),
                        mean: means,
                    });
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
            if detail_outlier && centre_alpha >= 0.5 {
                continue; // out already holds the centre colour (clone)
            }
            if let Some(b) = best {
                let (qx0, qx1, qy0, qy1) = b.bounds;
                // Centre-Gaussian-weighted mean over the chosen quadrant
                // (direct loop; quadrant area <= (r+1)^2 <= 169 px).
                let (mut sl, mut sa, mut sb2, mut sw2) = (0f64, 0f64, 0f64, 0f64);
                for qy in qy0..qy1 {
                    for qx in qx0..qx1 {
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
        let out = kuwahara(&lab, &al, 0);
        assert_eq!(out.data, lab.data);
    }

    #[test]
    fn kuwahara_constant_image_unchanged() {
        let g = Grid::new(8, 8, Srgb8::rgb(200, 30, 90)).expect("grid");
        let (lab, al) = to_oklab_and_alpha(&g);
        let out = kuwahara(&lab, &al, 3);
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
        let out = kuwahara(&lab, &al, 2);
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
        let out = kuwahara(&lab, &al, 2);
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
        let out = kuwahara(&lab, &al, 3);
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
            let _ = kuwahara(&lab, &al, 3);
            let _ = working_image(&g, 2).expect("stage0");
        }
    }
}
