//! Stage 3: polarity-aware expansion & non-average cell seeding.
//!
//! Each target cell covers a source patch (integer partition of the
//! working image). The cell colour is seeded by an **Oklab medoid** — an
//! actual pixel colour from the patch minimising weighted squared Oklab
//! distance to the patch — never by averaging (which is exactly the
//! muddy-intermediate failure this stage exists to prevent).
//!
//! Branching (ARCHITECTURE.md Stage 3):
//! * If the patch contains a strong contour (`max edge > strong_edge_tau`
//!   with ≥8% opaque-edge coverage), positions are chosen from the
//!   **edge pool**: strong-edge pixels inside the patch plus, within a
//!   ring of `0.35·stride` outside it, any pixel above `edge_tau`
//!   (polarity-aware expansion — a 1px line straddling a cell boundary is
//!   pulled into the cell it geometrically belongs to). Candidates are
//!   scored by edge-weighted patch distance plus a polarity term that
//!   rewards the extreme-L side (darkest for dark lines, brightest for
//!   bright highlights).
//! * Otherwise a spatial **centre-weighted medoid** over opaque patch
//!   pixels (Gaussian falloff σ = ½·patch size) preserves local colour
//!   layout (e.g. a 2×2 eye highlight near the patch centre wins).
//!
//! A secondary cluster candidate (pixels ΔE > 0.08 ≈ 4 JND from the
//! primary, ≥15% of the patch) is recorded per cell for Stage 5 joint
//! refinement in Milestone 3. Large candidate pools are deterministically
//! strided down to ≤36 representatives so medoid cost stays bounded.

use crate::color::Oklab;
use crate::config::PipelineConfig;
use crate::error::KansoError;
use crate::types::Grid;

/// Minimum max-edge for the edge-medoid branch (via config).
/// Minimum opaque-edge coverage fraction for the edge branch: below this
/// a stray edge pixel must not hijack the whole cell colour. 0.03 ≈ a
/// 1px line stub crossing a patch corner at stride 8 (8px of 256); the
/// strong-edge condition (`max_edge > strong_edge_tau`) still guards the
/// branch, and XDoG at σ≈1 keeps genuine line responses narrow, so a
/// higher gate would miss real 1px lines.
const EDGE_COVERAGE_MIN: f32 = 0.03;
/// Secondary-cluster separation: pixels farther than this (≈4 JND) from
/// the primary seed form the secondary candidate pool.
const SECONDARY_DELTA_E: f32 = 0.08;
/// Secondary must cover at least this fraction of opaque patch pixels.
const SECONDARY_FRACTION: f32 = 0.15;
/// Polarity term weight in the edge-medoid score, in units of squared
/// Oklab distance per unit of squared L deviation from the extreme.
/// 1.0 (= the data term's own scale) makes the extreme-L candidate win
/// ties against equally central mid-tone candidates.
const POLARITY_WEIGHT: f32 = 1.0;
/// Candidate subsample cap for medoid evaluation (deterministic stride).
const MAX_CANDIDATES: usize = 36;
/// Support (patch pixel) subsample cap for very large patches (stride
/// at least 12 → 144+ px): the medoid score is a weighted *average*, so
/// a deterministic stride subsample of the support changes it
/// negligibly while bounding cost per cell (1024² profiling, M3).
const MAX_SUPPORT: usize = 144;
/// Total medoid distance-evaluation budget across the grid
/// (≈20M evals ≈ 20–40 ms); per-cell support caps derive from it.
const MEDOID_EVAL_BUDGET: usize = 20_000_000;
/// Line-vs-step discriminator: if *both* pool extremes (darkest and
/// brightest) each cover more than this fraction of the patch's opaque
/// pixels (within ΔE 0.05 ≈ 2.5 JND of the respective extreme colour),
/// the patch is a step edge between two regions — use the centre branch
/// where spatial centrality decides. A thin line patch has its line
/// extreme at ~6% (1px at stride 8) and its background extreme at ~94%,
/// so the minority fraction stays far below the gate; a 75/25 step has
/// minority 25%. 0.20 sits between thick-line coverage (~37% for a 3px
/// line at stride 8 — treated as region, centre branch still seeds it
/// when it crosses the patch centre) and genuine steps.
const EXTREME_REGION_FRACTION: f32 = 0.20;

/// Per-cell seeding output (target resolution). The `edge`/`polarity`/
/// `importance` fields are the Stage 2 maps accumulated over the cell's
/// opaque patch pixels (Milestone 3): Stage 5's energy barriers and
/// Stage 6's protection mask read them directly, so stages 0–4 pay no
/// second target-grid pass.
#[derive(Clone, Debug)]
pub struct SeedCell {
    /// Primary seed colour (an actual patch pixel), if any opaque pixel
    /// exists in the patch.
    pub seed: Option<Oklab>,
    /// Secondary cluster colour for Stage 5, when bimodal.
    pub secondary: Option<Oklab>,
    /// Mean alpha coverage of the patch in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Maximum XDoG edge strength over the patch, `[0.0, 1.0]`.
    pub edge: f32,
    /// DoG-response-weighted mean polarity over opaque patch pixels,
    /// `[-1.0, 1.0]` (negative = dark contour feature dominates).
    pub polarity: f32,
    /// Mean Stage 2 importance over opaque patch pixels, `[0.2, 1.0]`.
    pub importance: f32,
}

impl SeedCell {
    /// Zeroed cell (transparent placeholder, no seed).
    pub fn empty() -> SeedCell {
        SeedCell {
            seed: None,
            secondary: None,
            alpha: 0.0,
            edge: 0.0,
            polarity: 0.0,
            importance: 0.0,
        }
    }
}

/// Resolve the target grid dimensions from config + working size.
/// Both set → as given; one set → other follows aspect (≥1); neither →
/// long edge capped at 128 (and never above the working size).
pub fn resolve_target_dims(work_w: u32, work_h: u32, config: &PipelineConfig) -> (u32, u32) {
    match (config.target_width, config.target_height) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => {
            let h = ((f64::from(w) * f64::from(work_h) / f64::from(work_w.max(1))).round() as u32)
                .max(1);
            (w, h)
        }
        (None, Some(h)) => {
            let w = ((f64::from(h) * f64::from(work_w) / f64::from(work_h.max(1))).round() as u32)
                .max(1);
            (w, h)
        }
        (None, None) => {
            let long = work_w.max(work_h).min(128);
            if work_w >= work_h {
                let h = ((f64::from(long) * f64::from(work_h) / f64::from(work_w.max(1))).round()
                    as u32)
                    .max(1);
                (long, h)
            } else {
                let w = ((f64::from(long) * f64::from(work_w) / f64::from(work_h.max(1))).round()
                    as u32)
                    .max(1);
                (w, long)
            }
        }
    }
}

/// Source patch bounds `[x0,x1) × [y0,y1)` for target cell `(cx,cy)`.
fn patch_bounds(cx: u32, cy: u32, tw: u32, th: u32, sw: u32, sh: u32) -> (u32, u32, u32, u32) {
    let x0 = (cx * sw / tw).min(sw.saturating_sub(1));
    let x1 = (((cx + 1) * sw / tw).max(x0 + 1)).min(sw);
    let y0 = (cy * sh / th).min(sh.saturating_sub(1));
    let y1 = (((cy + 1) * sh / th).max(y0 + 1)).min(sh);
    (x0, x1, y0, y1)
}

/// Deterministic strided subsample to at most `max_n` entries, keeping
/// scan order (first element always kept) so ties stay reproducible.
fn subsample<T>(items: &[T], max_n: usize, out: &mut Vec<T>)
where
    T: Copy,
{
    if items.len() <= max_n || items.is_empty() {
        out.extend_from_slice(items);
        return;
    }
    let step = items.len() as f64 / max_n as f64;
    for k in 0..max_n {
        let idx = (k as f64 * step) as usize;
        out.push(items[idx.min(items.len() - 1)]);
    }
}

/// Deterministically stride-subsample a support array to at most
/// `max_n` entries (scan order preserved).
fn subsample_support(support: &[(Oklab, f32)], max_n: usize) -> Vec<(Oklab, f32)> {
    if support.len() <= max_n {
        return support.to_vec();
    }
    let mut out: Vec<(Oklab, f32)> = Vec::with_capacity(max_n);
    subsample(support, max_n, &mut out);
    out
}

/// Stage 3 proper. `stride` is `max(work_w/tw, work_h/th)` (≥1).
/// `dog_response` is the raw XDoG magnitude used for polarity voting.
/// Argument count mirrors the pipeline's working buffers; bundling them
/// into a struct for one call site would obscure the data flow.
#[allow(clippy::too_many_arguments)]
pub fn seed_cells(
    lab: &Grid<Oklab>,
    alpha: &Grid<f32>,
    edge: &Grid<f32>,
    polarity: &Grid<f32>,
    dog_response: &Grid<f32>,
    importance: &Grid<f32>,
    tw: u32,
    th: u32,
    stride: f32,
    config: &PipelineConfig,
) -> Result<Grid<SeedCell>, KansoError> {
    let (ww, wh) = (lab.width, lab.height);
    let mut out = Grid::new(tw, th, SeedCell::empty())?;
    let ring = ((0.35 * stride).round() as i64).max(1);
    // Support-eval budget: total candidate×support distance evaluations
    // across the whole grid stays near MEDOID_EVAL_BUDGET (the medoid
    // score is a weighted average; subsampling support to ~36 perturbs
    // it negligibly while bounding the 128²-target cost, which otherwise
    // dominates at 1024² working resolution).
    let cells = (tw as usize).saturating_mul(th as usize).max(1);
    let support_cap = (MEDOID_EVAL_BUDGET / (cells * MAX_CANDIDATES))
        .clamp(36, MAX_SUPPORT)
        .max(1);
    for cy in 0..th {
        for cx in 0..tw {
            let (x0, x1, y0, y1) = patch_bounds(cx, cy, tw, th, ww, wh);
            let cell = seed_one(
                lab,
                alpha,
                edge,
                polarity,
                dog_response,
                importance,
                x0,
                x1,
                y0,
                y1,
                ring,
                support_cap,
                config,
            );
            let oi = out.idx(cx, cy);
            out.data[oi] = cell;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn seed_one(
    lab: &Grid<Oklab>,
    alpha: &Grid<f32>,
    edge: &Grid<f32>,
    polarity: &Grid<f32>,
    dog_response: &Grid<f32>,
    importance: &Grid<f32>,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    ring: i64,
    support_cap: usize,
    config: &PipelineConfig,
) -> SeedCell {
    // Patch pixel scan (row-major). Empty patches (upscale targets) have
    // x0==x1 or y0==y1 only through the degenerate guards in patch_bounds
    // (which force >=1 when sw,sh >= 1) — but a 0-size working image is
    // impossible here since convert() rejected empty inputs.
    let a_at = |x: u32, y: u32| alpha.get(x, y).copied().unwrap_or(0.0);
    let mut opaque: Vec<(u32, u32)> = Vec::new();
    let mut alpha_sum = 0.0f32;
    let mut n = 0usize;
    let mut max_edge = 0.0f32;
    let mut edge_opaque = 0usize;
    // Cell-map accumulators (opaque pixels only): DoG-weighted polarity
    // vote (same weighting as the pool vote below, so sign agrees) and
    // mean importance.
    let (mut pol_num, mut pol_den, mut imp_sum) = (0.0f32, 0.0f32, 0.0f32);
    for y in y0..y1 {
        for x in x0..x1 {
            let a = a_at(x, y);
            alpha_sum += a;
            n += 1;
            let e = edge.get(x, y).copied().unwrap_or(0.0);
            max_edge = max_edge.max(e);
            if a >= 0.5 {
                opaque.push((x, y));
                if e > config.edge_tau {
                    edge_opaque += 1;
                }
                let r = dog_response.get(x, y).copied().unwrap_or(0.0);
                pol_num += polarity.get(x, y).copied().unwrap_or(0.0) * r;
                pol_den += r;
                imp_sum += importance.get(x, y).copied().unwrap_or(0.5);
            }
        }
    }
    let mean_alpha = if n > 0 { alpha_sum / n as f32 } else { 0.0 };
    let cell_polarity = if pol_den > 0.0 {
        (pol_num / pol_den).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let cell_importance = if opaque.is_empty() {
        0.2
    } else {
        imp_sum / opaque.len() as f32
    };
    if opaque.is_empty() {
        return SeedCell {
            seed: None,
            secondary: None,
            alpha: mean_alpha,
            edge: max_edge,
            polarity: cell_polarity,
            importance: cell_importance,
        };
    }
    let coverage = edge_opaque as f32 / opaque.len() as f32;
    let want_edge_branch = max_edge > config.strong_edge_tau && coverage >= EDGE_COVERAGE_MIN;

    // Polarity-aware pool (in-patch strong pixels + ring outside), built
    // before branching because the branch decision needs the pool's
    // L-extremes: a thin *line* has its extreme colour on a small
    // minority of patch pixels, while a step *region* has it on ~half.
    let mut pool: Vec<(u32, u32)> = Vec::new();
    if want_edge_branch {
        for &(x, y) in &opaque {
            if edge.get(x, y).copied().unwrap_or(0.0) > config.edge_tau {
                pool.push((x, y));
            }
        }
        let (rx0, ry0) = (x0 as i64 - ring, y0 as i64 - ring);
        let (rx1, ry1) = (x1 as i64 + ring, y1 as i64 + ring);
        for y in ry0.max(0)..ry1.min(lab.height as i64) {
            for x in rx0.max(0)..rx1.min(lab.width as i64) {
                let (xu, yu) = (x as u32, y as u32);
                if xu >= x0 && xu < x1 && yu >= y0 && yu < y1 {
                    continue; // in-patch handled above
                }
                if a_at(xu, yu) >= 0.5 && edge.get(xu, yu).copied().unwrap_or(0.0) > config.edge_tau
                {
                    pool.push((xu, yu));
                }
            }
        }
        if pool.is_empty() {
            pool.clone_from(&opaque);
        }
    }

    // Line-vs-step discriminator: minority fraction = the smaller of the
    // two extremes' patch coverage (within ΔE 0.05 ≈ 2.5 JND). Vote is
    // weighted by the *raw* DoG response (pre-saturation): the saturated
    // edge map compresses line centres and their opposite-polarity
    // flanks to the same ~1.0, so the more numerous flanks would outvote
    // the centre; the raw response keeps the centre's dominance.
    let (l_extreme, extreme_fraction) = if want_edge_branch {
        let (mut pol_sum, mut l_min, mut l_max) = (0.0f32, f32::INFINITY, f32::NEG_INFINITY);
        let (mut p_min, mut p_max) = ((0u32, 0u32), (0u32, 0u32));
        for &(x, y) in &pool {
            let r = dog_response.get(x, y).copied().unwrap_or(0.0);
            pol_sum += polarity.get(x, y).copied().unwrap_or(0.0) * r;
            let l = lab.get(x, y).map(|p| p.l).unwrap_or(0.0);
            if l < l_min {
                l_min = l;
                p_min = (x, y);
            }
            if l > l_max {
                l_max = l;
                p_max = (x, y);
            }
        }
        let dark = pol_sum <= 0.0;
        let le = if dark { l_min } else { l_max };
        let col_min = lab.get(p_min.0, p_min.1).copied().unwrap_or(Oklab {
            l: l_min,
            a: 0.0,
            b: 0.0,
        });
        let col_max = lab.get(p_max.0, p_max.1).copied().unwrap_or(Oklab {
            l: l_max,
            a: 0.0,
            b: 0.0,
        });
        let frac = |target: &Oklab| -> f32 {
            let near = opaque
                .iter()
                .filter(|&&(x, y)| {
                    lab.get(x, y)
                        .map(|p| p.distance_squared(target) <= 0.05 * 0.05)
                        .unwrap_or(false)
                })
                .count();
            near as f32 / opaque.len() as f32
        };
        let minority = frac(&col_min).min(frac(&col_max));
        (le, minority)
    } else {
        (0.0, 1.0)
    };
    // Line-like (minority extreme is a thin feature) -> edge branch.
    // Step-like (both regions substantial) -> centre branch.
    let use_edge_branch = want_edge_branch && extreme_fraction <= EXTREME_REGION_FRACTION;

    let seed = if use_edge_branch {
        // Precompute support (colour, edge-weight) once — weights are
        // candidate-independent, so the candidate loop below is pure
        // arithmetic over fetched colours (the medoid hot loop).
        let support_raw: Vec<(Oklab, f32)> = opaque
            .iter()
            .filter_map(|&(x, y)| {
                lab.get(x, y)
                    .map(|c| (*c, 0.25 + edge.get(x, y).copied().unwrap_or(0.0)))
            })
            .collect();
        let support = subsample_support(&support_raw, support_cap);
        let mut pool_colours: Vec<Oklab> = Vec::new();
        for &(x, y) in &pool {
            if let Some(c) = lab.get(x, y) {
                pool_colours.push(*c);
            }
        }
        let mut cand_colours: Vec<Oklab> = Vec::new();
        subsample(&pool_colours, MAX_CANDIDATES, &mut cand_colours);
        medoid_precomputed(&support, &cand_colours, |c| {
            let dl = c.l - l_extreme;
            POLARITY_WEIGHT * dl * dl
        })
    } else {
        // Spatial centre-weighted medoid over opaque patch pixels.
        let sigma = 0.5 * ((x1 - x0).max(y1 - y0)) as f32;
        let (ccx, ccy) = ((x0 + x1 - 1) as f32 * 0.5, (y0 + y1 - 1) as f32 * 0.5);
        let support_raw: Vec<(Oklab, f32)> = opaque
            .iter()
            .filter_map(|&(x, y)| {
                lab.get(x, y).map(|c| {
                    let dx = x as f32 - ccx;
                    let dy = y as f32 - ccy;
                    (*c, (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp())
                })
            })
            .collect();
        let support = subsample_support(&support_raw, support_cap);
        let colours: Vec<Oklab> = support.iter().map(|(c, _)| *c).collect();
        let mut cand_colours: Vec<Oklab> = Vec::new();
        subsample(&colours, MAX_CANDIDATES, &mut cand_colours);
        medoid_precomputed(&support, &cand_colours, |_| 0.0)
    };

    // Secondary cluster: opaque pixels far from the primary seed.
    let secondary = seed.and_then(|primary| {
        let far: Vec<(u32, u32)> = opaque
            .iter()
            .copied()
            .filter(|&(x, y)| {
                lab.get(x, y)
                    .map(|p| p.delta_e(&primary) > SECONDARY_DELTA_E)
                    .unwrap_or(false)
            })
            .collect();
        if far.len() < 2 || (far.len() as f32) < SECONDARY_FRACTION * (opaque.len() as f32) {
            return None;
        }
        let (ccx, ccy) = ((x0 + x1 - 1) as f32 * 0.5, (y0 + y1 - 1) as f32 * 0.5);
        let sigma = 0.5 * ((x1 - x0).max(y1 - y0)) as f32;
        let support: Vec<(Oklab, f32)> = far
            .iter()
            .filter_map(|&(x, y)| {
                lab.get(x, y).map(|c| {
                    let dx = x as f32 - ccx;
                    let dy = y as f32 - ccy;
                    (*c, (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp())
                })
            })
            .collect();
        let colours: Vec<Oklab> = support.iter().map(|(c, _)| *c).collect();
        let mut cand_colours: Vec<Oklab> = Vec::new();
        subsample(&colours, MAX_CANDIDATES, &mut cand_colours);
        medoid_precomputed(&support, &cand_colours, |_| 0.0)
    });

    SeedCell {
        seed,
        secondary,
        alpha: mean_alpha,
        edge: max_edge,
        polarity: cell_polarity,
        importance: cell_importance,
    }
}

/// Weighted medoid over precomputed support: pick the candidate colour
/// minimising `Σ w·d²(cand,q)/Σw + extra(cand)`. Weights are
/// candidate-independent (edge- or space-based), so callers precompute
/// them once per cell and this loop is pure arithmetic — no per-pair
/// grid lookups. Ties keep the earliest candidate in scan order.
fn medoid_precomputed(
    support: &[(Oklab, f32)],
    candidates: &[Oklab],
    extra: impl Fn(Oklab) -> f32,
) -> Option<Oklab> {
    if candidates.is_empty() || support.is_empty() {
        return None;
    }
    let den: f32 = support.iter().map(|(_, w)| *w).sum();
    if den <= 0.0 {
        return None;
    }
    let mut best: Option<(f32, Oklab)> = None;
    for &cand in candidates {
        let mut num = 0.0f32;
        for &(qc, w) in support {
            num += w * cand.distance_squared(&qc);
        }
        let score = num / den + extra(cand);
        if best.as_ref().is_none_or(|(bs, _)| score < *bs) {
            best = Some((score, cand));
        }
    }
    best.map(|(_, c)| c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Srgb8;
    use crate::preprocess::to_oklab_and_alpha;

    fn default_config() -> PipelineConfig {
        PipelineConfig::default()
    }

    #[test]
    fn resolve_dims_rules() {
        let cfg = default_config();
        // Both None: long edge capped at 128, never above working size.
        assert_eq!(resolve_target_dims(512, 512, &cfg), (128, 128));
        assert_eq!(resolve_target_dims(64, 32, &cfg), (64, 32));
        assert_eq!(resolve_target_dims(200, 100, &cfg), (128, 64));
        assert_eq!(resolve_target_dims(100, 200, &cfg), (64, 128));
        // One axis given: aspect-preserving derivation.
        let mut c2 = cfg.clone();
        c2.target_width = Some(64);
        assert_eq!(resolve_target_dims(512, 256, &c2), (64, 32));
        let mut c3 = cfg.clone();
        c3.target_height = Some(48);
        assert_eq!(resolve_target_dims(256, 512, &c3), (24, 48));
        // Both given: verbatim.
        let mut c4 = cfg.clone();
        c4.target_width = Some(7);
        c4.target_height = Some(9);
        assert_eq!(resolve_target_dims(512, 512, &c4), (7, 9));
    }

    fn seed_grid(img: &Grid<Srgb8>, tw: u32, th: u32) -> Grid<SeedCell> {
        let cfg = default_config();
        let (lab, al) = to_oklab_and_alpha(img);
        let flat = Grid {
            width: img.width,
            height: img.height,
            data: vec![
                Oklab {
                    l: 0.0,
                    a: 0.0,
                    b: 0.0
                };
                img.data.len()
            ],
        };
        let _ = flat;
        // Use real analysis for edge/polarity so branch behaviour is honest.
        let maps = crate::analysis::analyze(&lab, &al, 8.0);
        seed_cells(
            &lab,
            &al,
            &maps.edge_map,
            &maps.polarity_map,
            &maps.dog_response,
            &maps.importance_map,
            tw,
            th,
            8.0,
            &cfg,
        )
        .expect("seeding")
    }

    #[test]
    fn constant_patch_seed_is_that_colour() {
        let g = Grid::new(16, 16, Srgb8::rgb(200, 30, 90)).expect("grid");
        let seeds = seed_grid(&g, 2, 2);
        let want = Oklab::from_srgb8(&Srgb8::rgb(200, 30, 90));
        for c in &seeds.data {
            let s = c.seed.expect("opaque patch seeds");
            assert!(s.delta_e(&want) < 1e-6);
            assert!(c.secondary.is_none(), "unimodal patch has no secondary");
            assert!((c.alpha - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn split_patch_picks_actual_side_never_gray() {
        // Left half black, right half white; 1x2 target. Each cell must
        // seed to its own side's actual colour — averaging would give
        // mid-gray, which must never appear.
        let mut g = Grid::new(16, 16, Srgb8::WHITE).expect("grid");
        for y in 0..16 {
            for x in 0..8 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::BLACK;
            }
        }
        let seeds = seed_grid(&g, 2, 1);
        let left = seeds.get(0, 0).expect("cell").seed.expect("seed");
        let right = seeds.get(1, 0).expect("cell").seed.expect("seed");
        assert!(left.l < 1e-4, "left seed L={}", left.l);
        assert!(right.l > 0.999, "right seed L={}", right.l);
    }

    #[test]
    fn dark_line_patch_seeds_dark() {
        // White patch with a 1px black vertical line through its middle,
        // one target cell covering all: edge branch must pick the dark
        // line colour (polarity < 0 -> darkest wins), not white.
        let mut g = Grid::new(16, 16, Srgb8::WHITE).expect("grid");
        for y in 0..16 {
            let i = g.idx(8, y);
            g.data[i] = Srgb8::BLACK;
        }
        let seeds = seed_grid(&g, 1, 1);
        let s = seeds.get(0, 0).expect("cell").seed.expect("seed");
        assert!(s.l < 0.05, "dark line seed L={}", s.l);
    }

    #[test]
    fn bright_line_patch_seeds_bright() {
        // Black patch with a 1px white line: polarity > 0 -> brightest wins.
        let mut g = Grid::new(16, 16, Srgb8::BLACK).expect("grid");
        for y in 0..16 {
            let i = g.idx(8, y);
            g.data[i] = Srgb8::WHITE;
        }
        let seeds = seed_grid(&g, 1, 1);
        let s = seeds.get(0, 0).expect("cell").seed.expect("seed");
        assert!(s.l > 0.95, "bright line seed L={}", s.l);
    }

    #[test]
    fn all_transparent_patch_has_no_seed() {
        let g = Grid::new(16, 16, Srgb8::TRANSPARENT).expect("grid");
        let seeds = seed_grid(&g, 2, 2);
        for c in &seeds.data {
            assert!(c.seed.is_none());
            assert!(c.alpha < 1e-6);
        }
    }

    #[test]
    fn bimodal_patch_has_secondary() {
        // 75% black / 25% white patch (white block bottom-right). Primary
        // (centre-weighted) = black; far subset = white >= 15% -> secondary.
        let mut g = Grid::new(16, 16, Srgb8::BLACK).expect("grid");
        for y in 8..16 {
            for x in 8..16 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::WHITE;
            }
        }
        let seeds = seed_grid(&g, 1, 1);
        let cell = seeds.get(0, 0).expect("cell");
        let primary = cell.seed.expect("seed");
        let secondary = cell.secondary.expect("secondary expected");
        assert!(
            primary.l < 0.05,
            "primary should be black-ish, L={}",
            primary.l
        );
        assert!(secondary.l > 0.95, "secondary white-ish, L={}", secondary.l);
    }

    #[test]
    fn upscale_target_still_seeds() {
        // Target larger than source: patches degenerate to 1px; every cell
        // still gets the (single) source colour.
        let g = Grid::new(4, 4, Srgb8::rgb(10, 200, 30)).expect("grid");
        let seeds = seed_grid(&g, 8, 8);
        let want = Oklab::from_srgb8(&Srgb8::rgb(10, 200, 30));
        for c in &seeds.data {
            assert!(c.seed.expect("seed").delta_e(&want) < 1e-6);
        }
    }
}
