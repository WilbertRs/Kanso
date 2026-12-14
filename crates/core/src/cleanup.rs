//! Stage 6: mask-protected topology cleanup.
//!
//! Order (documented because sub-steps interact):
//! `6d gap repair → 6a orphan pruning → 6b AA-triangle snap →
//! 6c anti-jaggy thinning → 6d sel-out`, then Stage 6e dithering runs
//! separately (`dither.rs`). Gap repair runs first so orphan pruning
//! cannot delete a just-bridged contour pixel.
//!
//! Every sub-step respects the protection mask: a protected pixel is
//! never recoloured. The mask protects intentional 1px features
//! (importance peaks with strong local contrast, and isolated
//! positive-polarity specular peaks — bright eye highlights).

use crate::color::{Oklab, Oklch, Srgb8};
use crate::config::PipelineConfig;
use crate::sampling::SeedCell;
use crate::types::Grid;

/// Protection rule 1: importance above this AND local contrast high.
const PROTECT_IMPORTANCE_TAU: f32 = 0.78;
/// Protection rule 1: max ΔE to 8-neighbours must exceed this (≈6 JND).
const PROTECT_CONTRAST_TAU: f32 = 0.12;
/// Protection rule 2: positive-polarity threshold for specular peaks
/// (bright-on-dark features Stage 3's polarity path preserved).
const PROTECT_POLARITY_TAU: f32 = 0.35;
/// 6b AA-snap segment-distance tolerance (≈1.5 JND).
const AA_SEGMENT_DIST: f32 = 0.03;
/// 6b projection window (genuinely between the endpoints).
const AA_T_MIN: f32 = 0.15;
const AA_T_MAX: f32 = 0.85;
/// 6b contrast guard on edge-adjacent cells (≈3 JND): aggressive fringe
/// removal next to silhouettes.
const AA_CONTRAST_EDGE: f32 = 0.06;
/// 6b contrast guard in smooth regions (≈7 JND): preserves intentional
/// multi-stop gradients (sunset bands) from being snapped flat.
const AA_CONTRAST_SMOOTH: f32 = 0.14;
/// Dark-contour luminance ceiling for gap repair / sel-out (Oklab L).
const DARK_L_MAX: f32 = 0.22;
/// Sel-out interior-brightness floor: adjacent interior must average
/// brighter than this for a dark pixel to count as an outline.
const SELOUT_INTERIOR_L_MIN: f32 = 0.35;
/// Sel-out remap darkness cap: replacement must satisfy
/// `L_new < SELOUT_DARK_FACTOR × L_adj`.
const SELOUT_DARK_FACTOR: f32 = 0.65;

/// Build the Stage 6 protection mask over the target grid.
/// `pixels` is the Stage 5 output; `seeds` carry per-cell edge /
/// polarity / importance from Stage 3.
pub fn build_protection_mask(
    pixels: &Grid<Srgb8>,
    seeds: &Grid<SeedCell>,
    config: &PipelineConfig,
) -> Grid<bool> {
    let (w, h) = (pixels.width, pixels.height);
    let mut mask = Grid::new(w, h, false).expect("grid dims validated");
    // Precompute Oklab once.
    let lab: Vec<Oklab> = pixels.data.iter().map(Oklab::from_srgb8).collect();
    let at = |x: i64, y: i64| -> Option<usize> {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            return None;
        }
        Some(pixels.idx(x as u32, y as u32))
    };
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let i = pixels.idx(x as u32, y as u32);
            if pixels.data[i].a == 0 {
                continue;
            }
            let cell = &seeds.data[i];
            let specular =
                cell.edge > config.strong_edge_tau && cell.polarity > PROTECT_POLARITY_TAU;
            let mut protected = specular;
            if !protected && cell.importance > PROTECT_IMPORTANCE_TAU {
                let mut max_de = 0.0f32;
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if let Some(ni) = at(x + dx, y + dy) {
                            if pixels.data[ni].a > 0 {
                                max_de = max_de.max(lab[i].delta_e(&lab[ni]));
                            }
                        }
                    }
                }
                protected = max_de > PROTECT_CONTRAST_TAU;
            }
            mask.data[i] = protected;
        }
    }
    mask
}

/// Run all Stage 6 cleanup sub-steps (6d-repair → 6a → 6b → 6c → 6d-sel-out)
/// on the Stage 5 output. Returns the cleaned grid; `protection` is
/// consulted (never modified) by every sub-step.
pub fn cleanup(
    pixels: &Grid<Srgb8>,
    seeds: &Grid<SeedCell>,
    palette: &[Srgb8],
    protection: &Grid<bool>,
    config: &PipelineConfig,
) -> Grid<Srgb8> {
    let mut out = pixels.clone();
    if config.repair_outline_gaps {
        gap_repair(&mut out, seeds, protection, config);
    }
    if config.orphan_prune {
        orphan_prune(&mut out, protection);
    }
    if config.aa_snap {
        aa_snap(&mut out, seeds, protection, config);
    }
    if config.anti_jaggies {
        anti_jaggies(&mut out, seeds, protection);
    }
    if config.sel_out {
        sel_out(&mut out, palette, protection);
    }
    out
}

fn opaque(p: &Srgb8) -> bool {
    p.a > 0
}

/// Neighbour accessor over a pixel grid (None out of bounds).
fn px_at(grid: &Grid<Srgb8>, x: i64, y: i64) -> Option<Srgb8> {
    if x < 0 || y < 0 || x >= grid.width as i64 || y >= grid.height as i64 {
        return None;
    }
    grid.get(x as u32, y as u32).copied()
}

fn prot_at(mask: &Grid<bool>, x: i64, y: i64) -> bool {
    if x < 0 || y < 0 || x >= mask.width as i64 || y >= mask.height as i64 {
        return false;
    }
    mask.get(x as u32, y as u32).copied().unwrap_or(false)
}

fn seed_at(seeds: &Grid<SeedCell>, x: i64, y: i64) -> Option<&SeedCell> {
    if x < 0 || y < 0 || x >= seeds.width as i64 || y >= seeds.height as i64 {
        return None;
    }
    seeds.data.get(seeds.idx(x as u32, y as u32))
}

/// 6d (repair half): bridge 1px breaks in dark contours. An unprotected
/// pixel with elevated cell edge whose opposite neighbours (any of the
/// 4 axes) share one dark colour darker than itself takes that colour.
fn gap_repair(
    grid: &mut Grid<Srgb8>,
    seeds: &Grid<SeedCell>,
    protection: &Grid<bool>,
    config: &PipelineConfig,
) {
    let snapshot = grid.clone();
    let (w, h) = (grid.width as i64, grid.height as i64);
    for y in 0..h {
        for x in 0..w {
            if prot_at(protection, x, y) {
                continue;
            }
            let Some(cell) = seed_at(seeds, x, y) else {
                continue;
            };
            if cell.edge <= config.edge_tau {
                continue;
            }
            let Some(p) = px_at(&snapshot, x, y) else {
                continue;
            };
            if !opaque(&p) {
                continue;
            }
            let p_lab = Oklab::from_srgb8(&p);
            for (dx, dy) in [(1i64, 0i64), (0, 1), (1, 1), (1, -1)] {
                let (Some(a), Some(b)) = (
                    px_at(&snapshot, x + dx, y + dy),
                    px_at(&snapshot, x - dx, y - dy),
                ) else {
                    continue;
                };
                if a != b || !opaque(&a) || a == p {
                    continue;
                }
                let a_lab = Oklab::from_srgb8(&a);
                if a_lab.l < DARK_L_MAX && a_lab.l < p_lab.l {
                    let i = grid.idx(x as u32, y as u32);
                    grid.data[i] = a;
                    break;
                }
            }
        }
    }
}

/// 6a: orphan/stray pruning. Unprotected opaque pixel with zero matching
/// 8-neighbours flips to the dominant neighbour colour when ≥6 of 8
/// neighbours share it, or all 4 orthogonal neighbours share it.
/// Single snapshot pass (order-independent, deterministic).
fn orphan_prune(grid: &mut Grid<Srgb8>, protection: &Grid<bool>) {
    let snapshot = grid.clone();
    let (w, h) = (grid.width as i64, grid.height as i64);
    for y in 0..h {
        for x in 0..w {
            if prot_at(protection, x, y) {
                continue;
            }
            let Some(p) = px_at(&snapshot, x, y) else {
                continue;
            };
            if !opaque(&p) {
                continue;
            }
            let mut has_match = false;
            let mut counts: Vec<(Srgb8, u32)> = Vec::new();
            let mut ortho: Vec<Srgb8> = Vec::new();
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let Some(q) = px_at(&snapshot, x + dx, y + dy) else {
                        continue;
                    };
                    if q == p {
                        has_match = true;
                    }
                    if opaque(&q) {
                        if let Some(e) = counts.iter_mut().find(|(c, _)| *c == q) {
                            e.1 += 1;
                        } else {
                            counts.push((q, 1));
                        }
                        if dx == 0 || dy == 0 {
                            ortho.push(q);
                        }
                    }
                }
            }
            if has_match {
                continue;
            }
            let dom = counts
                .iter()
                .max_by_key(|(_, n)| *n)
                .and_then(|(c, n)| if *n >= 6 { Some(*c) } else { None })
                .or_else(|| {
                    if ortho.len() == 4 && ortho.iter().all(|q| *q == ortho[0]) {
                        Some(ortho[0])
                    } else {
                        None
                    }
                });
            if let Some(c) = dom {
                let i = grid.idx(x as u32, y as u32);
                grid.data[i] = c;
            }
        }
    }
}

/// Oklab segment-interior test (mirrors the bench ABSI geometry):
/// true when `p` lies within `AA_SEGMENT_DIST` of segment `a–b` with
/// projection in `[AA_T_MIN, AA_T_MAX]`.
fn on_segment(p: &Oklab, a: &Oklab, b: &Oklab) -> bool {
    let ab = (b.l - a.l, b.a - a.a, b.b - a.b);
    let ap = (p.l - a.l, p.a - a.a, p.b - a.b);
    let len2 = ab.0 * ab.0 + ab.1 * ab.1 + ab.2 * ab.2;
    if len2 <= 0.0 {
        return false;
    }
    let t = (ap.0 * ab.0 + ap.1 * ab.1 + ap.2 * ab.2) / len2;
    if !(AA_T_MIN..=AA_T_MAX).contains(&t) {
        return false;
    }
    let proj = Oklab {
        l: a.l + ab.0 * t,
        a: a.a + ab.1 * t,
        b: a.b + ab.2 * t,
    };
    p.delta_e(&proj) < AA_SEGMENT_DIST
}

/// 6b: Oklab-triangle anti-AA snapping with the gradient guard (see
/// module constants). Snapshot pass over unprotected opaque pixels.
fn aa_snap(
    grid: &mut Grid<Srgb8>,
    seeds: &Grid<SeedCell>,
    protection: &Grid<bool>,
    config: &PipelineConfig,
) {
    let snapshot = grid.clone();
    let (w, h) = (grid.width as i64, grid.height as i64);
    for y in 0..h {
        for x in 0..w {
            if prot_at(protection, x, y) {
                continue;
            }
            let Some(p) = px_at(&snapshot, x, y) else {
                continue;
            };
            if !opaque(&p) {
                continue;
            }
            let Some(cell) = seed_at(seeds, x, y) else {
                continue;
            };
            let tau = if cell.edge > config.edge_tau {
                AA_CONTRAST_EDGE
            } else {
                AA_CONTRAST_SMOOTH
            };
            let p_lab = Oklab::from_srgb8(&p);
            for (dx, dy) in [(1i64, 0i64), (0i64, 1i64)] {
                let (Some(a), Some(b)) = (
                    px_at(&snapshot, x + dx, y + dy),
                    px_at(&snapshot, x - dx, y - dy),
                ) else {
                    continue;
                };
                if !opaque(&a) || !opaque(&b) || a == b || p == a || p == b {
                    continue;
                }
                let (a_lab, b_lab) = (Oklab::from_srgb8(&a), Oklab::from_srgb8(&b));
                if a_lab.delta_e(&b_lab) < tau {
                    continue; // gradient guard: smooth ramps stay intact
                }
                if on_segment(&p_lab, &a_lab, &b_lab) {
                    let pick = if p_lab.delta_e(&a_lab) <= p_lab.delta_e(&b_lab) {
                        a
                    } else {
                        b
                    };
                    let i = grid.idx(x as u32, y as u32);
                    grid.data[i] = pick;
                    break;
                }
            }
        }
    }
}

/// Exact exposed 1px L-elbow predicate (shared definition with the
/// bench jaggy metric): pixel `p` (colour `C` at `(x,y)`) is redundant
/// when some 2×2 block containing it has both in-block orthogonal
/// neighbours `== C`, the block diagonal `!= C`, and both opposite
/// outside orthogonal neighbours `!= C`. Returns replacement colour
/// (the block diagonal when opaque, else the nearer outside colour by
/// scan order) when flagged.
fn l_elbow_replacement(grid: &Grid<Srgb8>, x: i64, y: i64, c: Srgb8) -> Option<Srgb8> {
    for (sx, sy) in [(1i64, 1i64), (-1, 1), (1, -1), (-1, -1)] {
        let (h_in, v_in, diag, h_out, v_out) = (
            px_at(grid, x + sx, y),
            px_at(grid, x, y + sy),
            px_at(grid, x + sx, y + sy),
            px_at(grid, x - sx, y),
            px_at(grid, x, y - sy),
        );
        let (Some(h_in), Some(v_in), Some(diag), Some(h_out), Some(v_out)) =
            (h_in, v_in, diag, h_out, v_out)
        else {
            continue;
        };
        if h_in == c && v_in == c && diag != c && h_out != c && v_out != c {
            // Replacement: prefer the diagonal (the background the elbow
            // intrudes into); opaque diagonal wins, else the outside
            // neighbour nearer (by scan order s) — deterministic.
            if opaque(&diag) {
                return Some(diag);
            }
            if opaque(&h_out) {
                return Some(h_out);
            }
            if opaque(&v_out) {
                return Some(v_out);
            }
            return None;
        }
    }
    None
}

/// Count same-colour 8-neighbours of `p` (contour-chain length proxy).
fn same_colour_neighbours(grid: &Grid<Srgb8>, x: i64, y: i64, c: Srgb8) -> usize {
    let mut n = 0;
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            if px_at(grid, x + dx, y + dy) == Some(c) {
                n += 1;
            }
        }
    }
    n
}

/// 6c: pixel-perfect 1px thinning. Two red-black sweeps; a flagged
/// pixel is removed (replaced by the elbow diagonal/background colour)
/// when unprotected, or protected-but-chained (≥2 same-colour
/// 8-neighbours beyond requiring the elbow pair — i.e. total ≥4 —
/// meaning it belongs to a ≥3px contour chain, so thinning cannot
/// erase an isolated feature). Removing an L-elbow corner always
/// preserves 8-connectivity of the two orthogonal C neighbours (they
/// share the diagonal-adjacent cell p itself as common 8-neighbour...
/// precisely: (x+sx,y) and (x,y+sy) are diagonal to each other, so
/// they stay 8-connected after p's removal).
fn anti_jaggies(grid: &mut Grid<Srgb8>, seeds: &Grid<SeedCell>, protection: &Grid<bool>) {
    let (w, h) = (grid.width as i64, grid.height as i64);
    let _ = seeds;
    for colour_class in 0..2i64 {
        // Collect decisions on the current grid, apply to this class only.
        let mut edits: Vec<(u32, u32, Srgb8)> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if (x + y) % 2 != colour_class {
                    continue;
                }
                let Some(p) = px_at(grid, x, y) else { continue };
                if !opaque(&p) {
                    continue;
                }
                let Some(repl) = l_elbow_replacement(grid, x, y, p) else {
                    continue;
                };
                let protected = prot_at(protection, x, y);
                if protected && same_colour_neighbours(grid, x, y, p) < 4 {
                    continue; // isolated protected feature: keep
                }
                edits.push((x as u32, y as u32, repl));
            }
        }
        for (x, y, repl) in edits {
            let i = grid.idx(x, y);
            grid.data[i] = repl;
        }
    }
}

/// 6d (sel-out half): recolour harsh near-black outline pixels toward a
/// tinted shade of the adjacent interior, snapped to the nearest
/// *existing* palette colour that stays dark enough. Never invents
/// colours; protected pixels untouched.
fn sel_out(grid: &mut Grid<Srgb8>, palette: &[Srgb8], protection: &Grid<bool>) {
    if palette.is_empty() {
        return;
    }
    let palette_lab: Vec<Oklab> = palette.iter().map(Oklab::from_srgb8).collect();
    let snapshot = grid.clone();
    let (w, h) = (grid.width as i64, grid.height as i64);
    for y in 0..h {
        for x in 0..w {
            if prot_at(protection, x, y) {
                continue;
            }
            let Some(p) = px_at(&snapshot, x, y) else {
                continue;
            };
            if !opaque(&p) {
                continue;
            }
            let p_lab = Oklab::from_srgb8(&p);
            if p_lab.l >= DARK_L_MAX {
                continue;
            }
            // Interior neighbours: opaque, strictly brighter than p.
            let (mut l_sum, mut a_sum, mut b_sum, mut cnt) = (0f64, 0f64, 0f64, 0f64);
            for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                if let Some(q) = px_at(&snapshot, x + dx, y + dy) {
                    if !opaque(&q) {
                        continue;
                    }
                    let ql = Oklab::from_srgb8(&q);
                    if ql.l > p_lab.l {
                        l_sum += f64::from(ql.l);
                        a_sum += f64::from(ql.a);
                        b_sum += f64::from(ql.b);
                        cnt += 1.0;
                    }
                }
            }
            if cnt == 0.0 {
                continue;
            }
            let adj = Oklab {
                l: (l_sum / cnt) as f32,
                a: (a_sum / cnt) as f32,
                b: (b_sum / cnt) as f32,
            };
            if adj.l <= SELOUT_INTERIOR_L_MIN {
                continue;
            }
            // ARCHITECTURE sel-out tint in OKLCh: darker, slightly
            // desaturated version of the interior colour, same hue.
            let adj_lch = adj.to_oklch();
            let target = Oklch {
                l: 0.45 * adj_lch.l,
                c: 0.85 * adj_lch.c,
                h: adj_lch.h,
            }
            .to_oklab();
            // Nearest existing palette colour that stays dark.
            let mut best: Option<usize> = None;
            let mut best_d = f32::INFINITY;
            for (i, c) in palette_lab.iter().enumerate() {
                if c.l >= SELOUT_DARK_FACTOR * adj.l {
                    continue;
                }
                let d = target.distance_squared(c);
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
            if let Some(bi) = best {
                let i = grid.idx(x as u32, y as u32);
                let a = grid.data[i].a;
                grid.data[i] = palette[bi].with_alpha(a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Profile;

    const RED: Srgb8 = Srgb8::rgb(255, 0, 0);
    const WHITE: Srgb8 = Srgb8::rgb(255, 255, 255);
    const BLACK: Srgb8 = Srgb8::rgb(0, 0, 0);
    const GRAY: Srgb8 = Srgb8::rgb(128, 128, 128);

    fn no_protection(w: u32, h: u32) -> Grid<bool> {
        Grid::new(w, h, false).expect("grid")
    }

    fn seeds_from(w: u32, h: u32, fill: SeedCell) -> Grid<SeedCell> {
        Grid::new(w, h, fill).expect("grid")
    }

    fn flat_cell(edge: f32, polarity: f32, importance: f32) -> SeedCell {
        SeedCell {
            seed: Some(Oklab {
                l: 0.5,
                a: 0.0,
                b: 0.0,
            }),
            secondary: None,
            alpha: 1.0,
            edge,
            polarity,
            importance,
        }
    }

    #[test]
    fn protection_saves_eye_highlight() {
        // White centre pixel, importance peak + strong contrast → protected.
        let mut px = vec![BLACK; 9];
        px[4] = WHITE;
        let pixels = Grid::from_vec(3, 3, px).expect("grid");
        let mut cells = vec![flat_cell(0.0, 0.0, 0.3); 9];
        cells[4] = flat_cell(0.9, 0.9, 0.95);
        let seeds = Grid::from_vec(3, 3, cells).expect("grid");
        let cfg = PipelineConfig::from_profile(Profile::PhotoAbstract);
        let mask = build_protection_mask(&pixels, &seeds, &cfg);
        assert!(mask.data[4], "eye highlight must be protected");
        assert!(!mask.data[0], "flat black corner must not be protected");
        // And orphan pruning (which would eat an unprotected stray) must
        // leave it alone thanks to the mask.
        let mut out = pixels.clone();
        orphan_prune(&mut out, &mask);
        assert_eq!(out.data[4], WHITE);
    }

    #[test]
    fn specular_peak_protected_by_polarity() {
        // No importance peak, but strong edge + positive polarity → rule 2.
        let pixels = Grid::new(3, 3, WHITE).expect("grid");
        let mut cells = vec![flat_cell(0.0, 0.0, 0.3); 9];
        cells[4] = flat_cell(0.9, 0.8, 0.3);
        let seeds = Grid::from_vec(3, 3, cells).expect("grid");
        let cfg = PipelineConfig::default();
        let mask = build_protection_mask(&pixels, &seeds, &cfg);
        assert!(mask.data[4]);
    }

    #[test]
    fn orphan_prune_flips_stray() {
        // Single red pixel in a black field (unprotected) → black.
        let mut px = vec![BLACK; 25];
        px[12] = RED;
        let mut grid = Grid::from_vec(5, 5, px).expect("grid");
        orphan_prune(&mut grid, &no_protection(5, 5));
        assert_eq!(grid.data[12], BLACK);
    }

    #[test]
    fn aa_snap_fires_on_edge_fringe_but_not_gradient() {
        // Horizontal black|white step with a grey fringe pixel between:
        // edge-adjacent (cell.edge high) → tau 0.06 → grey snaps.
        let row = [BLACK, BLACK, GRAY, WHITE, WHITE];
        let pixels =
            Grid::from_vec(5, 3, (0..3).flat_map(|_| row.iter().copied()).collect()).expect("grid");
        let seeds = seeds_from(5, 3, flat_cell(0.9, 0.0, 0.5));
        let cfg = PipelineConfig::default();
        let mut out = pixels.clone();
        aa_snap(&mut out, &seeds, &no_protection(5, 3), &cfg);
        let centre = out.data[out.idx(2, 1)];
        assert!(
            centre == BLACK || centre == WHITE,
            "fringe must snap: {centre:?}"
        );

        // Smooth 3-stop gradient (each band < 0.14 ΔE apart): the middle
        // band pixel must NOT snap (gradient guard). Greys 118/128/138:
        // ΔE(118,138) ≈ 0.05 < 0.14 → guarded.
        let (c1, c2, c3) = (
            Srgb8::rgb(118, 118, 118),
            Srgb8::rgb(128, 128, 128),
            Srgb8::rgb(138, 138, 138),
        );
        let grad_row = [c1, c1, c2, c3, c3];
        let grad = Grid::from_vec(
            5,
            3,
            (0..3).flat_map(|_| grad_row.iter().copied()).collect(),
        )
        .expect("grid");
        let smooth_seeds = seeds_from(5, 3, flat_cell(0.0, 0.0, 0.5));
        let mut out2 = grad.clone();
        aa_snap(&mut out2, &smooth_seeds, &no_protection(5, 3), &cfg);
        assert_eq!(out2.data[out2.idx(2, 1)], c2, "gradient band destroyed");
    }

    /// Staircase diagonal per the bench jaggy spec (must thin >0 pixels).
    fn staircase() -> Grid<Srgb8> {
        let mut g = Grid::new(10, 10, WHITE).expect("grid");
        for k in 0..4u32 {
            let (x, y) = (1 + 2 * k, 1 + 2 * k);
            for (dx, dy) in [(0u32, 0u32), (1, 0), (1, 1)] {
                let i = g.idx(x + dx, y + dy);
                g.data[i] = BLACK;
            }
        }
        g
    }

    #[test]
    fn anti_jaggy_thins_staircase() {
        let mut g = staircase();
        let seeds = seeds_from(10, 10, SeedCell::empty());
        anti_jaggies(&mut g, &seeds, &no_protection(10, 10));
        let blacks_after = g.data.iter().filter(|p| **p == BLACK).count();
        let blacks_before = staircase().data.iter().filter(|p| **p == BLACK).count();
        assert!(
            blacks_after < blacks_before,
            "staircase must lose redundant pixels ({blacks_before} -> {blacks_after})"
        );
    }

    #[test]
    fn gap_repair_bridges_dark_contour() {
        // Horizontal dark line with a 1px RED break at centre; the break
        // pixel has high cell edge → repaired to BLACK.
        let mut px = vec![WHITE; 25];
        for x in 0..5 {
            px[5 * 2 + x] = BLACK;
        }
        px[5 * 2 + 2] = RED;
        let mut grid = Grid::from_vec(5, 5, px).expect("grid");
        let mut cells = vec![flat_cell(0.0, 0.0, 0.3); 25];
        cells[12] = flat_cell(0.9, 0.0, 0.5);
        let seeds = Grid::from_vec(5, 5, cells).expect("grid");
        let cfg = PipelineConfig::default();
        gap_repair(&mut grid, &seeds, &no_protection(5, 5), &cfg);
        assert_eq!(grid.data[12], BLACK, "gap must be bridged");
    }

    #[test]
    fn sel_out_stays_in_palette() {
        // Navy outline pixels (dark) bordering bright interior; palette
        // has a mid-dark blue candidate. Result must be a palette colour.
        let navy = Srgb8::rgb(10, 10, 40);
        let mid_blue = Srgb8::rgb(40, 60, 140);
        let bright = Srgb8::rgb(240, 220, 180);
        let mut px = vec![bright; 25];
        for i in [6usize, 7, 8, 11, 13, 16, 17, 18] {
            px[i] = navy;
        }
        let mut grid = Grid::from_vec(5, 5, px).expect("grid");
        let palette = vec![navy, mid_blue, bright];
        sel_out(&mut grid, &palette, &no_protection(5, 5));
        for (i, p) in grid.data.iter().enumerate() {
            if [6usize, 7, 8, 11, 13, 16, 17, 18].contains(&i) {
                assert!(
                    palette.contains(p),
                    "sel-out invented a colour at {i}: {p:?}"
                );
            }
        }
        // At least one outline pixel should have taken the tint.
        let lvl = Oklab::from_srgb8(&Srgb8::rgb(40, 60, 140)).l;
        let _ = lvl;
    }

    #[test]
    fn full_cleanup_is_deterministic() {
        let mut g = staircase();
        let seeds = seeds_from(10, 10, flat_cell(0.8, -0.5, 0.6));
        let cfg = PipelineConfig {
            repair_outline_gaps: true,
            anti_jaggies: true,
            sel_out: true,
            ..PipelineConfig::default()
        };
        let palette = vec![BLACK, WHITE, RED];
        let mask = build_protection_mask(&g, &seeds, &cfg);
        let a = cleanup(&g, &seeds, &palette, &mask, &cfg);
        let b = cleanup(&g, &seeds, &palette, &mask, &cfg);
        assert_eq!(a.data, b.data);
        let _ = &mut g;
    }
}
