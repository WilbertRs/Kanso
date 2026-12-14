//! Stage 5: fast joint palette-structure refinement.
//!
//! Deterministic red-black (checkerboard) Gauss-Seidel local energy
//! minimisation over the target grid. Each opaque cell `p` may only move
//! to one of its top-4 nearest palette colours (by squared Oklab distance
//! to `seed(p)`, with the secondary-cluster colour's nearest entry
//! force-included when bimodal). The energy
//!
//! ```text
//! E(p,c) = w_data·‖seed(p)−c‖²_Oklab
//!        + w_smooth·Σ_{q∈N4(p)} (1−barrier(p,q))·[c ≠ C(q)]
//!        + w_contour·BreakPenalty(p,c)
//! ```
//!
//! balances seed fidelity against neighbour agreement (smoothness is
//! *disabled* across strong barriers, so colours never bleed over real
//! contours) and contour continuity (strong-edge cells are penalised for
//! breaking 8-connected contour chains of similar polarity/luminance).
//! `w_data` is doubled on high-importance cells (`importance > 0.78`,
//! ≈ the protection-mask peak threshold) so 1px highlights are never
//! swallowed by neighbours. Transparent cells are locked. Ties keep the
//! incumbent colour, making every sweep a strict-improvement,
//! fully deterministic iteration. `refine_iterations == 0` skips the
//! stage entirely (identity).
//!
//! Energy weights are in squared-Oklab units: a 0.1 ΔE seed miss costs
//! 0.01, so `w_smooth = 0.02` (default) outweighs one 0.14-ΔE data miss
//! per disagreeing neighbour — smoothing wins only near-ties, which is
//! exactly the isolated-noise-cell case it exists to fix.

use crate::color::{Oklab, Srgb8};
use crate::config::PipelineConfig;
use crate::sampling::SeedCell;
use crate::types::Grid;

/// Top-K palette candidates per cell (ARCHITECTURE.md Stage 5: M = 4).
const TOP_K: usize = 4;
/// Importance above which `w_data` doubles (spec protection peak 0.78
/// area; kept in sync with `cleanup.rs`'s protection threshold).
const IMPORTANT_BOOST_TAU: f32 = 0.78;
/// Data-weight multiplier on important cells.
const IMPORTANT_BOOST: f32 = 2.0;
/// Contour-chain luminance agreement window for BreakPenalty: neighbours
/// whose seed L differs by more than this are a different contour
/// (e.g. an outline crossing a highlight), not the same chain.
const CONTOUR_L_WINDOW: f32 = 0.15;
/// Polarity-sign agreement margin: same-sign polarities with both
/// magnitudes above this count as the same contour polarity.
const CONTOUR_POLARITY_MIN: f32 = 0.2;

/// Precompute per-cell candidate palette indices (top-K by squared
/// distance to seed, secondary's nearest force-included). Returns a
/// grid parallel to `seeds`; transparent/no-seed cells get empty lists.
fn topk_candidates(seeds: &Grid<SeedCell>, palette_lab: &[Oklab]) -> Vec<Vec<usize>> {
    let mut all: Vec<Vec<usize>> = Vec::with_capacity(seeds.data.len());
    for cell in &seeds.data {
        let Some(seed) = cell.seed else {
            all.push(Vec::new());
            continue;
        };
        // Rank all palette entries by squared distance (ties → lower index).
        let mut ranked: Vec<(usize, f32)> = palette_lab
            .iter()
            .enumerate()
            .map(|(i, c)| (i, seed.distance_squared(c)))
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut top: Vec<usize> = ranked.iter().take(TOP_K).map(|(i, _)| *i).collect();
        if let Some(sec) = cell.secondary {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (i, c) in palette_lab.iter().enumerate() {
                let d = sec.distance_squared(c);
                if d < best_d {
                    best_d = d;
                    best = i;
                }
            }
            if !top.contains(&best) {
                if top.len() >= TOP_K {
                    top.pop();
                }
                top.push(best);
            }
        }
        all.push(top);
    }
    all
}

/// Edge barrier between adjacent cells `p`,`q` in `[0,1]`: high when the
/// Stage 2/3 maps say a real contour runs between them. Edge-map evidence
/// dominates (0.7 weight); seed contrast contributes weakly (0.3) — a
/// pure-contrast barrier would disable smoothing exactly where an
/// isolated noisy cell (whose seed legitimately differs from its
/// surround) needs it most.
fn edge_barrier(p: &SeedCell, q: &SeedCell) -> f32 {
    let e = p.edge.max(q.edge);
    let dc = match (p.seed, q.seed) {
        (Some(a), Some(b)) => (a.delta_e(&b) / 0.3).clamp(0.0, 1.0),
        _ => 0.0,
    };
    (0.7 * e + 0.3 * dc).clamp(0.0, 1.0)
}

/// Run Stage 5 refinement. `initial` is the Stage 4 output grid (same
/// shape as `seeds`); the result starts from it and only moves cells to
/// candidate palette colours. Cells initially transparent (alpha 0 or no
/// seed) stay transparent.
pub fn refine(
    seeds: &Grid<SeedCell>,
    palette: &[Srgb8],
    initial: &Grid<Srgb8>,
    config: &PipelineConfig,
) -> Grid<Srgb8> {
    let mut out = initial.clone();
    if config.refine_iterations == 0 || palette.is_empty() || out.data.is_empty() {
        return out;
    }
    let palette_lab: Vec<Oklab> = palette.iter().map(Oklab::from_srgb8).collect();
    let candidates = topk_candidates(seeds, &palette_lab);
    let (w, h) = (seeds.width, seeds.height);
    let idx = |x: u32, y: u32| seeds.idx(x, y);

    // Current palette index per cell (usize::MAX = transparent/locked or
    // off-palette seed colour from the non-strict alpha path).
    let mut cur: Vec<usize> = vec![usize::MAX; seeds.data.len()];
    for i in 0..seeds.data.len() {
        let px = out.data[i];
        if px.a == 0 || seeds.data[i].seed.is_none() {
            continue;
        }
        if let Some(pos) = palette
            .iter()
            .position(|c| c.r == px.r && c.g == px.g && c.b == px.b)
        {
            cur[i] = pos;
        }
    }

    macro_rules! cell_at {
        ($x:expr, $y:expr) => {
            if $x < 0 || $y < 0 || $x >= w as i64 || $y >= h as i64 {
                None
            } else {
                seeds.data.get(idx($x as u32, $y as u32))
            }
        };
    }

    for _sweep in 0..config.refine_iterations {
        for colour_class in 0..2u32 {
            for y in 0..h {
                for x in 0..w {
                    if (x + y) % 2 != colour_class {
                        continue;
                    }
                    let i = idx(x, y);
                    let cell = &seeds.data[i];
                    let Some(seed) = cell.seed else { continue };
                    if cur[i] == usize::MAX || candidates[i].is_empty() {
                        continue; // transparent or off-palette: locked
                    }
                    let w_data = if cell.importance > IMPORTANT_BOOST_TAU {
                        IMPORTANT_BOOST
                    } else {
                        1.0
                    };
                    let strong_self = cell.edge > config.strong_edge_tau;
                    let mut best_c = cur[i];
                    let mut best_e = f32::INFINITY;
                    for &ci in &candidates[i] {
                        let c_lab = palette_lab[ci];
                        let mut e = w_data * seed.distance_squared(&c_lab);
                        // Smoothness over 4-neighbours, barrier-gated.
                        for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                            let Some(q) = cell_at!(x as i64 + dx, y as i64 + dy) else {
                                continue;
                            };
                            let qi = idx((x as i64 + dx) as u32, (y as i64 + dy) as u32);
                            if cur[qi] == usize::MAX {
                                continue; // transparent neighbour: no opinion
                            }
                            if cur[qi] != ci {
                                e += config.w_smooth * (1.0 - edge_barrier(cell, q));
                            }
                        }
                        // Contour continuity over 8-neighbours.
                        if strong_self && config.w_contour > 0.0 {
                            for dy in -1i64..=1 {
                                for dx in -1i64..=1 {
                                    if dx == 0 && dy == 0 {
                                        continue;
                                    }
                                    let (Some(q), Some(q_seed)) = (
                                        cell_at!(x as i64 + dx, y as i64 + dy),
                                        cell_at!(x as i64 + dx, y as i64 + dy).and_then(|c| c.seed),
                                    ) else {
                                        continue;
                                    };
                                    if q.edge <= config.strong_edge_tau {
                                        continue;
                                    }
                                    let same_pol = (cell.polarity * q.polarity > 0.0)
                                        && cell.polarity.abs() > CONTOUR_POLARITY_MIN
                                        && q.polarity.abs() > CONTOUR_POLARITY_MIN;
                                    if !same_pol {
                                        continue;
                                    }
                                    if (seed.l - q_seed.l).abs() > CONTOUR_L_WINDOW {
                                        continue;
                                    }
                                    let qi = idx((x as i64 + dx) as u32, (y as i64 + dy) as u32);
                                    if cur[qi] != usize::MAX && cur[qi] != ci {
                                        e += config.w_contour;
                                    }
                                }
                            }
                        }
                        if e < best_e {
                            best_e = e;
                            best_c = ci;
                        }
                    }
                    if best_c != cur[i] {
                        cur[i] = best_c;
                        let a = out.data[i].a;
                        out.data[i] = palette[best_c].with_alpha(a);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DitherMode, Profile};

    fn cell(seed: Srgb8, edge: f32, polarity: f32, importance: f32) -> SeedCell {
        SeedCell {
            seed: Some(Oklab::from_srgb8(&seed)),
            secondary: None,
            alpha: 1.0,
            edge,
            polarity,
            importance,
        }
    }

    fn cfg(iters: u32) -> PipelineConfig {
        PipelineConfig {
            refine_iterations: iters,
            profile: Profile::PhotoAbstract,
            dither: DitherMode::None,
            ..PipelineConfig::default()
        }
    }

    fn grid_of(w: u32, h: u32, cells: Vec<SeedCell>) -> Grid<SeedCell> {
        Grid::from_vec(w, h, cells).expect("grid")
    }

    const RED: Srgb8 = Srgb8::rgb(255, 0, 0);
    const BLUE: Srgb8 = Srgb8::rgb(0, 0, 255);
    const WHITE: Srgb8 = Srgb8::rgb(255, 255, 255);
    const BLACK: Srgb8 = Srgb8::rgb(0, 0, 0);

    #[test]
    fn zero_iterations_is_identity() {
        let seeds = grid_of(
            2,
            1,
            vec![cell(RED, 0.0, 0.0, 0.5), cell(BLUE, 0.0, 0.0, 0.5)],
        );
        let initial = Grid::from_vec(2, 1, vec![RED, BLUE]).expect("grid");
        let out = refine(&seeds, &[RED, BLUE], &initial, &cfg(0));
        assert_eq!(out.data, initial.data);
    }

    #[test]
    fn flat_region_unchanged() {
        let seeds = grid_of(4, 4, vec![cell(RED, 0.0, 0.0, 0.5); 16]);
        let palette = vec![RED, BLUE];
        let initial = Grid::new(4, 4, RED).expect("grid");
        let out = refine(&seeds, &palette, &initial, &cfg(3));
        assert!(out.data.iter().all(|p| *p == RED));
    }

    #[test]
    fn isolated_noise_cell_flips_to_surround() {
        // 3x3 all red except centre seeded slightly-blue (closer to BLUE
        // in data terms by a hair) and initially BLUE. Smoothness (4
        // disagreeing red neighbours × w_smooth) must outweigh the tiny
        // data preference and flip the centre to RED.
        let near_blue = Srgb8::rgb(120, 40, 200); // ΔE² to BLUE < to RED
        let mut cells = vec![cell(RED, 0.0, 0.0, 0.5); 9];
        cells[4] = cell(near_blue, 0.0, 0.0, 0.5);
        let seeds = grid_of(3, 3, cells);
        let palette = vec![RED, BLUE];
        let mut init_data = vec![RED; 9];
        init_data[4] = BLUE;
        let initial = Grid::from_vec(3, 3, init_data).expect("grid");
        let mut c = cfg(3);
        c.w_smooth = 0.05;
        let out = refine(&seeds, &palette, &initial, &c);
        assert_eq!(out.data[4], RED, "centre must flip to surround colour");
    }

    #[test]
    fn strong_barrier_prevents_bleed() {
        // Two-region step: left seed RED, right seed BLUE, high cell edge
        // on both (barrier ~1) — smoothness term vanishes across the
        // boundary, so each side keeps its own colour.
        let seeds = grid_of(
            4,
            2,
            vec![
                cell(RED, 0.9, 0.0, 0.5),
                cell(RED, 0.9, 0.0, 0.5),
                cell(BLUE, 0.9, 0.0, 0.5),
                cell(BLUE, 0.9, 0.0, 0.5),
                cell(RED, 0.9, 0.0, 0.5),
                cell(RED, 0.9, 0.0, 0.5),
                cell(BLUE, 0.9, 0.0, 0.5),
                cell(BLUE, 0.9, 0.0, 0.5),
            ],
        );
        let palette = vec![RED, BLUE];
        let initial =
            Grid::from_vec(4, 2, vec![RED, RED, BLUE, BLUE, RED, RED, BLUE, BLUE]).expect("grid");
        let out = refine(&seeds, &palette, &initial, &cfg(3));
        assert_eq!(out.data, initial.data, "step must not bleed");
    }

    #[test]
    fn important_highlight_never_swallowed() {
        // White eye cell (importance 0.95) surrounded by black; its seed
        // is slightly closer to grey palette entry in data terms but the
        // ×2 data weight on important cells must keep it white.
        let seeds = grid_of(
            3,
            3,
            vec![
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(WHITE, 0.9, 0.9, 0.95),
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(BLACK, 0.0, 0.0, 0.5),
                cell(BLACK, 0.0, 0.0, 0.5),
            ],
        );
        let palette = vec![BLACK, WHITE];
        let mut init_data = vec![BLACK; 9];
        init_data[4] = WHITE;
        let initial = Grid::from_vec(3, 3, init_data).expect("grid");
        let mut c = cfg(3);
        c.w_smooth = 0.5; // huge smoothness pressure — data boost must win
        let out = refine(&seeds, &palette, &initial, &c);
        assert_eq!(out.data[4], WHITE, "highlight swallowed by neighbours");
    }

    #[test]
    fn transparent_cells_locked() {
        let mut cells = vec![cell(RED, 0.0, 0.0, 0.5); 4];
        cells[1] = SeedCell::empty();
        let seeds = grid_of(2, 2, cells);
        let palette = vec![RED, BLUE];
        let initial = Grid::from_vec(2, 2, vec![RED, Srgb8::TRANSPARENT, RED, RED]).expect("grid");
        let out = refine(&seeds, &palette, &initial, &cfg(3));
        assert_eq!(out.data[1], Srgb8::TRANSPARENT);
    }

    #[test]
    fn determinism_two_runs_equal() {
        let seeds = grid_of(
            4,
            4,
            (0..16)
                .map(|i| {
                    if i % 3 == 0 {
                        cell(BLUE, 0.8, -0.5, 0.6)
                    } else {
                        cell(RED, 0.1, 0.0, 0.5)
                    }
                })
                .collect(),
        );
        let palette = vec![RED, BLUE, WHITE];
        let initial = Grid::new(4, 4, RED).expect("grid");
        let a = refine(&seeds, &palette, &initial, &cfg(3));
        let b = refine(&seeds, &palette, &initial, &cfg(3));
        assert_eq!(a.data, b.data);
        assert_eq!(a.hash64(), b.hash64());
    }
}
