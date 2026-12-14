//! Bilinear resampling for external `f32` metadata maps (Milestone 5).
//!
//! External AI maps (edge / importance / flatten) may arrive at any
//! resolution ≥1×1 — e.g. SegFormer emits 128×128 logits-derived maps for a
//! 512×512 photo. [`crate::convert`] resamples each present map to the
//! working resolution exactly once with [`resize_bilinear`].
//!
//! This is **metadata-only** resampling: bilinear interpolation of guidance
//! maps is smooth and alias-free, and it never touches image or cell
//! colours (CLAUDE.md invariant 2 forbids box-average/bilinear for final
//! cell colours; Stage 0 downscaling and Stage 3 medoid seeding are
//! unaffected). The mapping convention (centre-aligned, clamped) matches
//! `analysis::resample_nearest` so nearest and bilinear agree at texel
//! centres, and all arithmetic is plain ordered `f32` ops with no
//! `mul_add`/FMA, keeping native and WASM results bit-identical
//! (invariant 3).

use crate::types::Grid;

/// Resample `src` to `out_w`×`out_h` with bilinear interpolation.
///
/// Centre-aligned mapping: output pixel `(x, y)` samples the source at
/// `sx = (x + 0.5) * src_w / out_w − 0.5`, clamped to `[0, src_w − 1]`
/// (same convention as `analysis::resample_nearest`). Same-size calls return
/// a bit-exact clone (zero float work); a 1×1 source collapses to a constant
/// fill through the same clamp arithmetic.
///
/// # Panics
/// Never on validated input. `out_w`/`out_h` are core-computed working
/// dimensions (always ≥1). If a caller hand-builds a zero-size source grid,
/// an all-zero grid is returned instead of dividing by zero.
pub fn resize_bilinear(src: &Grid<f32>, out_w: u32, out_h: u32) -> Grid<f32> {
    if src.width == out_w && src.height == out_h {
        return src.clone();
    }
    let mut out = Grid {
        width: out_w,
        height: out_h,
        data: vec![0.0; (out_w as usize) * (out_h as usize)],
    };
    if src.width == 0 || src.height == 0 || out_w == 0 || out_h == 0 {
        return out;
    }
    let sw = src.width as f32;
    let sh = src.height as f32;
    let max_x = sw - 1.0;
    let max_y = sh - 1.0;
    let x_scale = sw / out_w as f32;
    let y_scale = sh / out_h as f32;

    for oy in 0..out_h {
        let sy = ((oy as f32 + 0.5) * y_scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(src.height - 1);
        let ty = sy - y0 as f32;
        let row0 = (y0 as usize) * (src.width as usize);
        let row1 = (y1 as usize) * (src.width as usize);
        let out_row = (oy as usize) * (out_w as usize);
        for ox in 0..out_w {
            let sx = ((ox as f32 + 0.5) * x_scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(src.width - 1);
            let tx = sx - x0 as f32;
            // Fixed tap order, plain f32 ops (no mul_add): bit-identical
            // native vs WASM regardless of FMA contraction.
            let v00 = src.data[row0 + x0 as usize];
            let v10 = src.data[row0 + x1 as usize];
            let v01 = src.data[row1 + x0 as usize];
            let v11 = src.data[row1 + x1 as usize];
            let top = v00 * (1.0 - tx) + v10 * tx;
            let bot = v01 * (1.0 - tx) + v11 * tx;
            out.data[out_row + ox as usize] = top * (1.0 - ty) + bot * ty;
        }
    }
    out
}

/// Resize an optional map to `out_w`×`out_h`: `None` stays `None`, matching
/// dimensions clone bit-exactly, everything else bilinear-resamples.
pub fn resize_map_to(map: &Option<Grid<f32>>, out_w: u32, out_h: u32) -> Option<Grid<f32>> {
    map.as_ref().map(|g| resize_bilinear(g, out_w, out_h))
}

/// Clamped smoothstep `t²(3−2t)` on `[0, 1]` — C¹-continuous 0→1 ramp with
/// zero slope at both ends, so gated quantities (Stage 1 relax weight,
/// Stage 2 clutter attenuation) blend without visible seams or halo rings.
/// Shared by Stages 1–2; NaN input propagates (callers validate finiteness
/// of their inputs upstream).
pub(crate) fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_bit_exact_clone() {
        let src = Grid::from_vec(3, 2, vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.125]).unwrap();
        let out = resize_bilinear(&src, 3, 2);
        assert_eq!(out.data, src.data);
    }

    #[test]
    fn constant_map_stays_constant_at_any_size() {
        let src = Grid::new(4, 4, 0.85).unwrap();
        let up = resize_bilinear(&src, 128, 128);
        assert!(up.data.iter().all(|v| (*v - 0.85).abs() < 1e-6));
        let down = resize_bilinear(&src, 2, 2);
        assert!(down.data.iter().all(|v| (*v - 0.85).abs() < 1e-6));
    }

    #[test]
    fn upscale_128_to_512_ramp_monotonic_endpoints_match_corners() {
        // Horizontal ramp 0→1 across 128 columns, resized to 512 wide:
        // centre-aligned clamp keeps corners at source corner values and
        // the interior stays monotonic non-decreasing.
        let mut data = vec![0.0f32; 128 * 128];
        for y in 0..128usize {
            for x in 0..128usize {
                data[y * 128 + x] = x as f32 / 127.0;
            }
        }
        let src = Grid::from_vec(128, 128, data).unwrap();
        let out = resize_bilinear(&src, 512, 512);
        assert_eq!(out.width, 512);
        let row = &out.data[256 * 512..256 * 512 + 512];
        assert_eq!(row[0], 0.0);
        assert!((row[511] - 1.0).abs() < 1e-6, "right corner {}", row[511]);
        assert!(
            row.windows(2).all(|w| w[1] >= w[0] - 1e-7),
            "ramp must be monotonic"
        );
    }

    #[test]
    fn downscale_checkerboard_mean_is_half() {
        // 512² checkerboard of 0/1 (2px cells) downscaled to 128²: every
        // output texel averages both colours → mean ≈ 0.5.
        let mut data = vec![0.0f32; 512 * 512];
        for y in 0..512usize {
            for x in 0..512usize {
                data[y * 512 + x] = if ((x / 2) + (y / 2)) % 2 == 0 {
                    1.0
                } else {
                    0.0
                };
            }
        }
        let src = Grid::from_vec(512, 512, data).unwrap();
        let out = resize_bilinear(&src, 128, 128);
        let mean = out.data.iter().sum::<f32>() / out.data.len() as f32;
        assert!((mean - 0.5).abs() < 0.02, "mean {mean}");
        assert!(out.data.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn one_by_one_source_fills_constant() {
        let src = Grid::new(1, 1, 0.42).unwrap();
        let out = resize_bilinear(&src, 512, 512);
        assert!(out.data.iter().all(|v| (*v - 0.42).abs() < 1e-6));
    }

    #[test]
    fn resize_map_to_none_stays_none() {
        assert!(resize_map_to(&None, 64, 64).is_none());
        let m = Some(Grid::new(2, 2, 0.5).unwrap());
        let out = resize_map_to(&m, 4, 4).expect("resized");
        assert_eq!((out.width, out.height), (4, 4));
    }

    #[test]
    fn smoothstep_endpoints_and_clamping() {
        assert_eq!(smoothstep01(0.0), 0.0);
        assert_eq!(smoothstep01(1.0), 1.0);
        assert_eq!(smoothstep01(-3.0), 0.0);
        assert_eq!(smoothstep01(2.0), 1.0);
        assert!((smoothstep01(0.5) - 0.5).abs() < 1e-7);
    }
}
