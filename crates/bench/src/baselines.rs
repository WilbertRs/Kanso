//! Intentionally naive baseline converters that Kanso must beat: nearest
//! neighbor sampling and box-average downsampling. These baselines are
//! deliberately flawed (colors averaged in straight sRGB, including the RGB
//! of transparent pixels) — the flaw is exactly what the Convert-Bench
//! metrics expose.

use kanso_core::{Grid, Srgb8};

/// Center-mapped nearest-neighbor sampling: output cell `(x, y)` reads
/// source pixel `floor((x + 0.5) * sw / tw)` (clamped to the last pixel).
pub fn sample_nearest(src: &Grid<Srgb8>, tw: u32, th: u32) -> Grid<Srgb8> {
    if tw == 0 || th == 0 || src.width == 0 || src.height == 0 {
        return Grid::new(tw, th, Srgb8::TRANSPARENT).expect("grid dims validated");
    }
    let (sw, sh) = (src.width, src.height);
    let mut out = Grid::new(tw, th, Srgb8::TRANSPARENT).expect("grid dims validated");
    for y in 0..th {
        let sy = (((y as f32 + 0.5) * sh as f32 / th as f32).floor() as u32).min(sh - 1);
        for x in 0..tw {
            let sx = (((x as f32 + 0.5) * sw as f32 / tw as f32).floor() as u32).min(sw - 1);
            if let Some(p) = src.get(sx, sy) {
                {
                    let i = out.idx(x, y);
                    out.data[i] = *p;
                }
            }
        }
    }
    out
}

/// Naive box-average downsample plus median-cut palette quantization.
///
/// Flaw on purpose: channels are averaged as straight sRGB bytes and
/// transparent pixels contribute their raw RGB, which bleeds muddy
/// intermediate colors across edges — precisely what Convert-Bench's
/// Anti-Blur Index is designed to punish.
pub fn naive_box_blur(src: &Grid<Srgb8>, tw: u32, th: u32, palette_size: u32) -> Grid<Srgb8> {
    if tw == 0 || th == 0 || src.width == 0 || src.height == 0 {
        return Grid::new(tw, th, Srgb8::TRANSPARENT).expect("grid dims validated");
    }
    let (sw, sh) = (src.width, src.height);
    let mut out = Grid::new(tw, th, Srgb8::TRANSPARENT).expect("grid dims validated");
    for y in 0..th {
        let y0 = (y * sh / th).min(sh - 1);
        let y1 = ((y + 1) * sh / th).max(y0 + 1).min(sh);
        for x in 0..tw {
            let x0 = (x * sw / tw).min(sw - 1);
            let x1 = ((x + 1) * sw / tw).max(x0 + 1).min(sw);
            let (mut sr, mut sg, mut sb, mut sa) = (0f32, 0f32, 0f32, 0f32);
            let mut n = 0f32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    if let Some(p) = src.get(sx, sy) {
                        sr += p.r as f32;
                        sg += p.g as f32;
                        sb += p.b as f32;
                        sa += p.a as f32;
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                let avg = |v: f32| ((v / n).round() as u32).min(255) as u8;
                {
                    let i = out.idx(x, y);
                    out.data[i] = Srgb8::new(avg(sr), avg(sg), avg(sb), avg(sa));
                }
            }
        }
    }
    quantize_rgb(&out, palette_size)
}

/// Nearest-neighbor sampling followed by median-cut quantization. Unlike
/// box blur this never invents colors (every output RGB comes from an
/// actual source pixel or a palette mean of same-region pixels).
pub fn nearest_neighbor(src: &Grid<Srgb8>, tw: u32, th: u32, palette_size: u32) -> Grid<Srgb8> {
    if tw == 0 || th == 0 || src.width == 0 || src.height == 0 {
        return Grid::new(tw, th, Srgb8::TRANSPARENT).expect("grid dims validated");
    }
    let sampled = sample_nearest(src, tw, th);
    quantize_rgb(&sampled, palette_size)
}

/// Deterministic median-cut quantization over opaque-ish pixels
/// (`a >= 128`). Splits are fully ordered: box choice ties go to the lowest
/// index, channel ties go r, then g, then b, and pixel order ties fall back
/// to the remaining channels — no hash iteration, no RNG.
pub(crate) fn quantize_rgb(grid: &Grid<Srgb8>, palette_size: u32) -> Grid<Srgb8> {
    let opaque: Vec<Srgb8> = grid.data.iter().copied().filter(|p| p.a >= 128).collect();
    if opaque.is_empty() {
        return grid.clone();
    }
    let k = palette_size.max(1) as usize;

    let channel_of = |p: &Srgb8, c: usize| -> u8 {
        match c {
            0 => p.r,
            1 => p.g,
            _ => p.b,
        }
    };
    let range_of = |box_px: &[Srgb8]| -> [u8; 3] {
        let mut lo = [255u8; 3];
        let mut hi = [0u8; 3];
        for p in box_px {
            for (c, v) in [p.r, p.g, p.b].iter().enumerate() {
                lo[c] = lo[c].min(*v);
                hi[c] = hi[c].max(*v);
            }
        }
        [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]
    };

    let mut boxes: Vec<Vec<Srgb8>> = vec![opaque];
    while boxes.len() < k {
        // Choose the box with the widest channel range; ties -> lowest index.
        let mut best: Option<(usize, usize, u8)> = None; // (box, channel, range)
        for (bi, b) in boxes.iter().enumerate() {
            if b.len() <= 1 {
                continue;
            }
            let r = range_of(b);
            for (c, v) in r.iter().enumerate() {
                if *v == 0 {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, _, br)) => *v > br,
                };
                if better {
                    best = Some((bi, c, *v));
                }
            }
        }
        let Some((bi, ch, _)) = best else { break };
        let mut b = std::mem::take(&mut boxes[bi]);
        b.sort_by(|p, q| {
            channel_of(p, ch)
                .cmp(&channel_of(q, ch))
                .then(p.r.cmp(&q.r))
                .then(p.g.cmp(&q.g))
                .then(p.b.cmp(&q.b))
        });
        let mid = (b.len() / 2).max(1).min(b.len());
        let rest = b.split_off(mid);
        boxes[bi] = b;
        boxes.push(rest);
    }

    // Palette: per-box sRGB mean with opaque alpha.
    let palette: Vec<Srgb8> = boxes
        .iter()
        .filter(|b| !b.is_empty())
        .map(|b| {
            let n = b.len() as f32;
            let mean = |f: &dyn Fn(&Srgb8) -> u8| {
                ((b.iter().map(|p| f(p) as f32).sum::<f32>() / n).round() as u32).min(255) as u8
            };
            Srgb8::rgb(mean(&|p| p.r), mean(&|p| p.g), mean(&|p| p.b))
        })
        .collect();
    if palette.is_empty() {
        return grid.clone();
    }

    let mut out = grid.clone();
    for px in out.data.iter_mut() {
        if px.a == 0 {
            *px = Srgb8::TRANSPARENT;
            continue;
        }
        let mut best_i = 0usize;
        let mut best_d = i64::MAX;
        for (i, pal) in palette.iter().enumerate() {
            let dr = px.r as i64 - pal.r as i64;
            let dg = px.g as i64 - pal.g as i64;
            let db = px.b as i64 - pal.b as i64;
            let d = dr * dr + dg * dg + db * db;
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        let a = px.a;
        *px = palette[best_i].with_alpha(a);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn solid(w: u32, h: u32, c: Srgb8) -> Grid<Srgb8> {
        Grid::new(w, h, c).expect("grid dims validated")
    }

    #[test]
    fn sample_nearest_identity_same_size() {
        let mut g = solid(4, 4, Srgb8::BLACK);
        g.data[5] = Srgb8::WHITE;
        g.data[10] = Srgb8::rgb(200, 30, 30);
        assert_eq!(sample_nearest(&g, 4, 4).data, g.data);
    }

    #[test]
    fn box_blur_2x2_to_1x1_averages_to_gray() {
        let mut g = solid(2, 2, Srgb8::WHITE);
        g.data[0] = Srgb8::BLACK;
        g.data[3] = Srgb8::BLACK;
        let out = naive_box_blur(&g, 1, 1, 4);
        let p = out.data[0];
        assert!(
            (120..=135).contains(&p.r),
            "avg of 0/255 should be ~128, got {}",
            p.r
        );
        assert_eq!(p.r, p.g);
        assert_eq!(p.g, p.b);
    }

    #[test]
    fn quantize_unique_colors_within_k() {
        // Smooth horizontal gradient: many unique opaque colors, small palette.
        let mut g = Grid::new(32, 4, Srgb8::TRANSPARENT).expect("grid dims validated");
        for y in 0..4 {
            for x in 0..32 {
                let v = (x * 8) as u8;
                {
                    let i = g.idx(x, y);
                    g.data[i] = Srgb8::rgb(v, 255 - v, 128);
                }
            }
        }
        let out = quantize_rgb(&g, 4);
        let uniq: BTreeSet<(u8, u8, u8)> = out
            .data
            .iter()
            .filter(|p| p.a >= 128)
            .map(|p| (p.r, p.g, p.b))
            .collect();
        assert!(
            uniq.len() <= 4,
            "expected <=4 palette colors, got {}",
            uniq.len()
        );
    }

    #[test]
    fn nearest_neighbor_keeps_pure_black_white() {
        let mut g = solid(8, 8, Srgb8::WHITE);
        for y in 0..8 {
            for x in 0..4 {
                {
                    let i = g.idx(x, y);
                    g.data[i] = Srgb8::BLACK;
                }
            }
        }
        let out = nearest_neighbor(&g, 8, 8, 2);
        for p in &out.data {
            assert!(
                *p == Srgb8::BLACK || *p == Srgb8::WHITE,
                "gray leaked in: {:?}",
                p
            );
        }
    }

    #[test]
    fn zero_target_is_empty_no_panic() {
        let g = solid(4, 4, Srgb8::WHITE);
        assert_eq!(sample_nearest(&g, 0, 4).data.len(), 0);
        assert_eq!(naive_box_blur(&g, 4, 0, 16).data.len(), 0);
        assert_eq!(nearest_neighbor(&g, 0, 0, 16).data.len(), 0);
    }
}
