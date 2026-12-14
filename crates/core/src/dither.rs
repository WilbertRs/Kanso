//! Stage 6e: edge-gated Bayer 4×4 ordered dithering.
//!
//! Runs last, after cleanup. Only unprotected, opaque, flat-area pixels
//! (`cell_edge < 0.20`) whose seed colour sits measurably between its
//! nearest (`c1`) and second-nearest (`c2`) palette colours may flip
//! from `c1` to `c2`, decided by the classic 4×4 Bayer matrix — edges
//! and silhouettes stay 100% crisp because strong-edge cells are never
//! touched, and protected highlights likewise.
//!
//! Decision rule (documented, deterministic pure function of position):
//! let `d1 = ‖seed−c1‖²`, `d2 = ‖seed−c2‖²` (squared Oklab), and
//! `b ∈ [0,1)` the normalised Bayer value at `(x,y)`. The mix fraction
//! `t = d1/(d1+d2)` is the barycentric weight of `c2` that best
//! approximates the seed; pick `c2` iff `b < t × strength`. At
//! `strength = 1` this reproduces the seed's local average in the
//! correct proportion; `strength = 0` disables flipping entirely.

use crate::color::{Oklab, Srgb8};
use crate::config::{DitherMode, PipelineConfig};
use crate::sampling::SeedCell;
use crate::types::Grid;

/// Edge gate: cells at/above this Stage 3 edge strength are never dithered
/// (ARCHITECTURE.md Stage 6e: `edge_map < 0.20`).
const EDGE_GATE: f32 = 0.20;
/// Residual gate: only dither when the best palette colour still misses
/// the seed by more than this squared distance ((0.05 ΔE)² ≈ 2.5 JND —
/// dithering a near-perfect match would only add noise).
const RESIDUAL_TAU: f32 = 0.0025;
/// Classic 4×4 Bayer ordered matrix (values 0..15), the standard
/// frequency-ranked threshold pattern (Bayer 1973): each 4×4 tile
/// contains every rank once, maximally dispersed.
const BAYER4: [[u32; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// Normalised Bayer value in `[0,1)` at `(x,y)` (rank/16).
fn bayer_value(x: u32, y: u32) -> f32 {
    (BAYER4[(y % 4) as usize][(x % 4) as usize] as f32) / 16.0
}

/// Apply edge-gated dithering to the Stage 6-cleaned grid in place.
/// No-op when `config.dither == DitherMode::None` or strength is 0.
pub fn apply_dither(
    grid: &mut Grid<Srgb8>,
    seeds: &Grid<SeedCell>,
    palette: &[Srgb8],
    protection: &Grid<bool>,
    config: &PipelineConfig,
) {
    if config.dither != DitherMode::EdgeGatedBayer4x4
        || config.dither_strength <= 0.0
        || palette.len() < 2
    {
        return;
    }
    let palette_lab: Vec<Oklab> = palette.iter().map(Oklab::from_srgb8).collect();
    let (w, h) = (grid.width, grid.height);
    for y in 0..h {
        for x in 0..w {
            let i = grid.idx(x, y);
            if grid.data[i].a == 0 || protection.data.get(i).copied().unwrap_or(false) {
                continue;
            }
            let cell = &seeds.data[i];
            if cell.edge >= EDGE_GATE {
                continue;
            }
            let Some(seed) = cell.seed else { continue };
            // Two nearest palette colours by squared Oklab distance.
            let (mut b1, mut bd1) = (usize::MAX, f32::INFINITY);
            let (mut b2, mut bd2) = (usize::MAX, f32::INFINITY);
            for (pi, pc) in palette_lab.iter().enumerate() {
                let d = seed.distance_squared(pc);
                if d < bd1 {
                    (b2, bd2) = (b1, bd1);
                    (b1, bd1) = (pi, d);
                } else if d < bd2 {
                    (b2, bd2) = (pi, d);
                }
            }
            if b2 == usize::MAX || bd1 <= RESIDUAL_TAU {
                continue; // exact match (or single colour): nothing to mix
            }
            let t = bd1 / (bd1 + bd2);
            if bayer_value(x, y) < t * config.dither_strength {
                let a = grid.data[i].a;
                grid.data[i] = palette[b2].with_alpha(a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Profile;

    fn cfg(strength: f32) -> PipelineConfig {
        PipelineConfig {
            dither: DitherMode::EdgeGatedBayer4x4,
            dither_strength: strength,
            profile: Profile::RetroConsole,
            ..PipelineConfig::default()
        }
    }

    fn cell(seed: Srgb8, edge: f32) -> SeedCell {
        SeedCell {
            seed: Some(Oklab::from_srgb8(&seed)),
            secondary: None,
            alpha: 1.0,
            edge,
            polarity: 0.0,
            importance: 0.5,
        }
    }

    const BLACK: Srgb8 = Srgb8::rgb(0, 0, 0);
    const WHITE: Srgb8 = Srgb8::rgb(255, 255, 255);
    const GRAY: Srgb8 = Srgb8::rgb(128, 128, 128);

    #[test]
    fn flat_area_dithers_into_mix() {
        // Uniform mid-grey seeds, palette black/white only: dither must
        // produce a checker mix. Stage 4 snaps grey to its nearest
        // palette colour (white — closer in Oklab), so start from WHITE
        // and expect dithering to introduce BLACKs.
        let seeds = Grid::new(8, 8, cell(GRAY, 0.0)).expect("grid");
        let mut grid = Grid::new(8, 8, WHITE).expect("grid");
        let prot = Grid::new(8, 8, false).expect("grid");
        apply_dither(&mut grid, &seeds, &[BLACK, WHITE], &prot, &cfg(1.0));
        let blacks = grid.data.iter().filter(|p| **p == BLACK).count();
        assert!(
            blacks > 8 && blacks < 56,
            "expected a real mix, got {blacks} blacks of 64"
        );
    }

    #[test]
    fn edge_pixels_never_dithered() {
        let seeds = Grid::new(8, 8, cell(GRAY, 0.9)).expect("grid");
        let mut grid = Grid::new(8, 8, BLACK).expect("grid");
        let prot = Grid::new(8, 8, false).expect("grid");
        apply_dither(&mut grid, &seeds, &[BLACK, WHITE], &prot, &cfg(1.0));
        assert!(grid.data.iter().all(|p| *p == BLACK));
    }

    #[test]
    fn protected_pixels_never_dithered() {
        let seeds = Grid::new(8, 8, cell(GRAY, 0.0)).expect("grid");
        let mut grid = Grid::new(8, 8, BLACK).expect("grid");
        let prot = Grid::new(8, 8, true).expect("grid");
        apply_dither(&mut grid, &seeds, &[BLACK, WHITE], &prot, &cfg(1.0));
        assert!(grid.data.iter().all(|p| *p == BLACK));
    }

    #[test]
    fn strength_zero_is_noop_and_none_mode_noop() {
        let seeds = Grid::new(8, 8, cell(GRAY, 0.0)).expect("grid");
        let prot = Grid::new(8, 8, false).expect("grid");
        let mut grid = Grid::new(8, 8, BLACK).expect("grid");
        apply_dither(&mut grid, &seeds, &[BLACK, WHITE], &prot, &cfg(0.0));
        assert!(grid.data.iter().all(|p| *p == BLACK));
        let mut c2 = cfg(1.0);
        c2.dither = DitherMode::None;
        apply_dither(&mut grid, &seeds, &[BLACK, WHITE], &prot, &c2);
        assert!(grid.data.iter().all(|p| *p == BLACK));
    }

    #[test]
    fn exact_palette_match_not_dithered() {
        // Seed exactly equals a palette colour → residual 0 → untouched.
        let seeds = Grid::new(8, 8, cell(BLACK, 0.0)).expect("grid");
        let mut grid = Grid::new(8, 8, BLACK).expect("grid");
        let prot = Grid::new(8, 8, false).expect("grid");
        apply_dither(&mut grid, &seeds, &[BLACK, WHITE], &prot, &cfg(1.0));
        assert!(grid.data.iter().all(|p| *p == BLACK));
    }
}
