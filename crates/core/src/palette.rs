//! Stage 4: importance-weighted Oklab palette synthesis.
//!
//! The synthesizer is Wu's 1992 variance-based quantizer adapted to an
//! Oklab lattice: a `33×33×33` histogram over `L ∈ [0,1]`,
//! `a,b ∈ [−0.4, 0.4]`, with `f64` 3D prefix sums of weight and first/second
//! moments giving O(1) box statistics. Each opaque flattened pixel weighs
//! `1 + importance_weight·importance_map` (config α, default 3.5 for
//! photo-abstract — spec default 3.0), so subject regions pull palette
//! slots away from the background. The max-variance box is split along its
//! max-variance axis at the weighted median until
//! `K_init = min(palette_size + 4, 64)` boxes exist; centroids are then
//! greedily merged closest-first until at most `palette_size` remain.
//!
//! Built-in presets (PICO-8, Game Boy, Sweetie-16, Endesga 32) and custom
//! palettes bypass synthesis entirely. An optional OKLCh hue shift nudges
//! shadows toward cool violet (260°) and highlights toward warm yellow
//! (85°) by at most 12° — off by default, purely artistic.

use crate::color::{Oklab, Oklch, Srgb8};
use crate::config::{PaletteMode, PipelineConfig};
use crate::error::KansoError;
use crate::palettes::preset_palette;
use crate::sampling::SeedCell;
use crate::types::Grid;

/// Histogram resolution per axis (Wu's classic 33³ with the extra
/// guard bin for rounding at the top edge).
const HIST: usize = 33;
/// `a, b` lattice half-range: Oklab chroma of sRGB gamut colours stays
/// within ±0.4 on both axes (pure blue's `b ≈ −0.31` is near the extreme).
const AB_RANGE: f32 = 0.4;
/// Hue-shift strength cap in radians: 12° — subtle enough that a shifted
/// palette colour still reads as "the same colour, art-directed".
const HUE_SHIFT_MAX: f32 = 12.0_f32.to_radians();
/// Chroma below which hue is meaningless; hue shift skips these (the
/// same perceptual floor exists in `color.rs` achromatic handling).
const HUE_SHIFT_MIN_CHROMA: f32 = 0.02;

/// Axis-aligned histogram box (inclusive bin ranges per axis).
#[derive(Clone, Copy)]
struct WuBox {
    lo: [usize; 3],
    hi: [usize; 3], // exclusive
    weight: f64,
    mean: [f64; 3],
    var: [f64; 3], // per-axis variance (E[x²]−E[x]², clamped >= 0)
    /// Set once the box proved unsplittable (all mass in one bin along
    /// the chosen axis); excluded from further split selection. The box
    /// itself is kept intact — shrinking it would discard its mass.
    done: bool,
}

impl WuBox {
    /// Wu's split score: total weight × total variance. High = the box
    /// loses the most quantisation error when split, so it goes first.
    fn score(&self) -> f64 {
        self.weight * (self.var[0] + self.var[1] + self.var[2])
    }
}

/// Resolve the Stage 4 palette: preset/custom bypass synthesis; otherwise
/// run the Wu quantizer over the flattened working image.
///
/// `lab` is the Stage 1 flattened image, `alpha` its per-pixel weights,
/// `importance` the Stage 2 map (all working resolution). `seeds` are the
/// Stage 3 per-cell medoid colours: each Wu centroid is finally snapped
/// to its nearest seed, so palette entries are always *real cell colours*
/// rather than cross-boundary averages (which ABSI would punish as
/// in-between blur). Snapping moves a colour by at most half a cell's
/// local spread — perceptually negligible next to the anti-blur win.
pub fn synthesize_palette(
    lab: &Grid<Oklab>,
    alpha: &Grid<f32>,
    importance: &Grid<f32>,
    seeds: &Grid<SeedCell>,
    config: &PipelineConfig,
) -> Result<Vec<Srgb8>, KansoError> {
    match &config.palette_mode {
        PaletteMode::Preset(p) => return Ok(preset_palette(*p)),
        PaletteMode::Custom(colors) => return Ok(colors.clone()),
        PaletteMode::Synthesized => {}
    }
    let target = (config.palette_size as usize).max(1);
    let k_init = (target + 4).min(64);
    let boxes = wu_boxes(lab, alpha, importance, config, k_init);
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<(Oklab, f64)> = boxes
        .iter()
        .map(|b| {
            (
                Oklab {
                    l: b.mean[0] as f32,
                    a: b.mean[1] as f32,
                    b: b.mean[2] as f32,
                },
                b.weight,
            )
        })
        .collect();
    // Perceptual merge until the hard cap is met. `palette_merge_tau`
    // (config, default 0.035 ≈ 1.75 JND) documents the perceptual intent;
    // with only <=4 surplus boxes the hard cap necessarily wins when the
    // closest pair sits above tau — see tuning notes in the M2 report.
    while entries.len() > target {
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                let d = entries[i].0.delta_e(&entries[j].0);
                let better = match best {
                    None => true,
                    Some((_, _, bd)) => d < bd, // ties keep lowest (i,j)
                };
                if better {
                    best = Some((i, j, d));
                }
            }
        }
        let Some((i, j, _)) = best else { break };
        let (wi, wj) = (entries[i].1, entries[j].1);
        let keep = if wi >= wj { i } else { j }; // heavier colour survives
        let drop = if keep == i { j } else { i };
        entries[keep].1 = wi + wj;
        entries.remove(drop);
    }
    if config.hue_shift {
        for e in &mut entries {
            e.0 = hue_shift(e.0);
        }
    }
    // Seed-snap: replace each centroid with the nearest actual Stage 3
    // seed colour (see fn docs). Skipped when there are no seeds.
    let seed_colours: Vec<Oklab> = seeds.data.iter().filter_map(|c| c.seed).collect();
    if !seed_colours.is_empty() {
        for e in &mut entries {
            let mut best = seed_colours[0];
            let mut best_d = f32::INFINITY;
            for s in &seed_colours {
                let d = e.0.distance_squared(s);
                if d < best_d {
                    best_d = d;
                    best = *s;
                }
            }
            e.0 = best;
        }
    }
    // Snap to sRGB (gamut-clamped by Oklab::to_srgb8) and dedupe
    // deterministically, preserving centroid order.
    let mut palette: Vec<Srgb8> = Vec::new();
    for (c, _) in &entries {
        let s = c.to_srgb8(255);
        if !palette.contains(&s) {
            palette.push(s);
        }
    }
    // Post-snap perceptual merge: seed-snapping can leave near-duplicate
    // entries (ΔE < palette_merge_tau, default 0.035 ≈ 1.75 JND) that
    // waste palette slots and make gradients alternate between almost-
    // identical colours (an ABSI in-between signature). Drop later
    // near-duplicates, keeping the earlier (heavier-box) entry.
    let tau2 = f64::from(config.palette_merge_tau);
    let mut lab_cache: Vec<Oklab> = Vec::new();
    let mut merged: Vec<Srgb8> = Vec::new();
    for s in palette {
        let lab = Oklab::from_srgb8(&s);
        let near_dup = lab_cache
            .iter()
            .any(|k: &Oklab| f64::from(k.distance_squared(&lab).sqrt()) < tau2);
        if !near_dup {
            lab_cache.push(lab);
            merged.push(s);
        }
    }
    Ok(merged)
}

/// Optional artistic hue shift: rotate hue toward an L-dependent target
/// (cool violet 260° at black → warm yellow 85° at white) by at most
/// 12°, scaled by chroma presence so near-grays barely move. Shortest-arc
/// rotation keeps hues continuous around the 0°/360° seam.
fn hue_shift(lab: Oklab) -> Oklab {
    let lch = Oklch::from_oklab(&lab);
    if lch.c < HUE_SHIFT_MIN_CHROMA {
        return lab;
    }
    let target_low = 260.0_f32.to_radians();
    let target_high = 85.0_f32.to_radians();
    let t = lab.l.clamp(0.0, 1.0);
    // Interpolate targets along the short arc between 260° and 85°:
    // going the short way crosses 360°/0°, so unwrap to 260° -> 445°.
    let target = target_low + t * (target_high + std::f32::consts::TAU - target_low);
    let mut dh = target - lch.h;
    dh = dh.rem_euclid(std::f32::consts::TAU);
    if dh > std::f32::consts::PI {
        dh -= std::f32::consts::TAU;
    }
    let strength = (lch.c / 0.15).clamp(0.0, 1.0) * HUE_SHIFT_MAX;
    let shift = dh.clamp(-strength, strength);
    Oklch {
        l: lch.l,
        c: lch.c,
        h: lch.h + shift,
    }
    .to_oklab()
}

/// Wu splitting: build the histogram + prefix sums, then repeatedly split
/// the highest-score box until `k_init` boxes exist (or none can split).
fn wu_boxes(
    lab: &Grid<Oklab>,
    alpha: &Grid<f32>,
    importance: &Grid<f32>,
    config: &PipelineConfig,
    k_init: usize,
) -> Vec<WuBox> {
    let (n0, n1, n2) = (HIST, HIST, HIST);
    // Per-bin moments: weight, ΣL, Σa, Σb, ΣL², Σa², Σb² (f64).
    let nb = n0 * n1 * n2;
    let mut hist = vec![0f64; 7 * nb];
    let bin = |v: f32, lo: f32, hi: f32| -> usize {
        let t = ((v - lo) / (hi - lo)).clamp(0.0, 0.999_999);
        (t * (HIST - 1) as f32).round() as usize
    };
    for (i, p) in lab.data.iter().enumerate() {
        if alpha.data.get(i).copied().unwrap_or(0.0) < 0.5 {
            continue;
        }
        let imp = importance.data.get(i).copied().unwrap_or(0.5);
        let w = 1.0 + f64::from(config.importance_weight) * f64::from(imp);
        let (bl, ba, bb) = (
            bin(p.l, 0.0, 1.0),
            bin(p.a, -AB_RANGE, AB_RANGE),
            bin(p.b, -AB_RANGE, AB_RANGE),
        );
        let idx = (bl * n1 + ba) * n2 + bb;
        let (l, a, b) = (f64::from(p.l), f64::from(p.a), f64::from(p.b));
        hist[idx] += w;
        hist[nb + idx] += w * l;
        hist[2 * nb + idx] += w * a;
        hist[3 * nb + idx] += w * b;
        hist[4 * nb + idx] += w * l * l;
        hist[5 * nb + idx] += w * a * a;
        hist[6 * nb + idx] += w * b * b;
    }
    // 3D prefix sums in place (mom0..mom6), axis order 0,1,2.
    let strides = [n1 * n2, n2, 1usize];
    let dims = [n0, n1, n2];
    for m in 0..7 {
        let base = m * nb;
        for axis in 0..3 {
            let st = strides[axis];
            let dim = dims[axis];
            for i in 0..nb {
                let c = (i / st) % dim;
                if c > 0 {
                    hist[base + i] += hist[base + i - st];
                }
            }
        }
    }
    // Box sum over [lo,hi) ranges via inclusion-exclusion on prefix sums
    // (see `box_sum2`).
    let box_sum = |m: usize, lo: [usize; 3], hi: [usize; 3]| -> f64 {
        box_sum2(&hist, m * nb, lo, hi, dims, strides)
    };
    let mut boxes: Vec<WuBox> = vec![WuBox {
        lo: [0, 0, 0],
        hi: [n0, n1, n2],
        weight: 0.0,
        mean: [0.0; 3],
        var: [0.0; 3],
        done: false,
    }];
    refresh_box(&mut boxes[0], &box_sum);
    while boxes.len() < k_init {
        // Pick the max-score splittable box; ties -> lowest index.
        let mut best: Option<usize> = None;
        for (i, b) in boxes.iter().enumerate() {
            if b.weight <= 0.0 || b.done {
                continue;
            }
            let axis_ok = (0..3).any(|a| b.hi[a] - b.lo[a] > 1);
            if !axis_ok {
                continue;
            }
            let better = match best {
                None => true,
                Some(bi) => b.score() > boxes[bi].score(),
            };
            if better {
                best = Some(i);
            }
        }
        let Some(bi) = best else { break };
        let b = boxes[bi];
        // Split along max-variance axis (ties: L, a, b order).
        let mut axis = 0usize;
        for a in 1..3 {
            if b.var[a] > b.var[axis] {
                axis = a;
            }
        }
        let Some(split) = weighted_median_split(&b, axis, &box_sum) else {
            // Mass concentrated in one bin along every useful axis:
            // keep the box whole (its centroid is still needed) and
            // never select it again.
            boxes[bi].done = true;
            continue;
        };
        let mut right = b;
        right.lo[axis] = split;
        boxes[bi].hi[axis] = split;
        refresh_box(&mut boxes[bi], &box_sum);
        refresh_box(&mut right, &box_sum);
        boxes.push(right);
    }
    boxes.retain(|b| b.weight > 0.0);
    boxes
}

/// Inclusion-exclusion box sum over axis-aligned ranges on 3D prefix sums.
/// Corners with a zero coordinate on any axis contribute through the
/// clamped index (coord−1) with the standard alternating sign; when
/// `coord == 0` the prefix value on that side is identically zero, which
/// the `saturating_sub` + sign bookkeeping below handles exactly.
fn box_sum2(
    hist: &[f64],
    base: usize,
    lo: [usize; 3],
    hi: [usize; 3],
    dims: [usize; 3],
    strides: [usize; 3],
) -> f64 {
    let mut total = 0.0f64;
    for corner in 0..8 {
        let (mut idx, mut sign) = (0usize, 1.0f64);
        let mut skip = false;
        for axis in 0..3 {
            let use_hi = (corner >> axis) & 1 == 1;
            let coord = if use_hi { hi[axis] } else { lo[axis] };
            if !use_hi {
                sign = -sign;
                if coord == 0 {
                    skip = true;
                    break;
                }
                idx += (coord - 1) * strides[axis];
            } else {
                idx += (coord - 1).min(dims[axis] - 1) * strides[axis];
            }
        }
        if !skip {
            total += sign * hist[base + idx];
        }
    }
    total
}

fn refresh_box(b: &mut WuBox, box_sum: &dyn Fn(usize, [usize; 3], [usize; 3]) -> f64) {
    let w = box_sum(0, b.lo, b.hi);
    b.weight = w;
    if w <= 0.0 {
        b.mean = [0.0; 3];
        b.var = [0.0; 3];
        return;
    }
    for a in 0..3 {
        b.mean[a] = box_sum(1 + a, b.lo, b.hi) / w;
        let e2 = box_sum(4 + a, b.lo, b.hi) / w;
        b.var[a] = (e2 - b.mean[a] * b.mean[a]).max(0.0);
    }
}

/// Find the best split point along `axis` inside box `b` by Wu's
/// criterion: scan every interior split and minimise the total
/// weight×variance of the two children (`W_L·Var_L + W_R·Var_R` over all
/// axes). For bimodal data this lands in the empty gap between modes —
/// a plain weighted-median split instead lands at the far mode's edge
/// and strands all mass on one side (the bug that collapsed the
/// diag_lines palette to a single beige). Ties → lowest split point.
/// Returns `None` when every split leaves a side empty.
fn weighted_median_split(
    b: &WuBox,
    axis: usize,
    box_sum: &dyn Fn(usize, [usize; 3], [usize; 3]) -> f64,
) -> Option<usize> {
    if b.weight <= 0.0 || b.hi[axis] - b.lo[axis] < 2 {
        return None;
    }
    // Child statistics for a sub-range [lo,hi) along `axis`.
    let stats = |lo_a: usize, hi_a: usize| -> Option<(f64, [f64; 3])> {
        let (mut lo2, mut hi2) = (b.lo, b.hi);
        lo2[axis] = lo_a;
        hi2[axis] = hi_a;
        let w = box_sum(0, lo2, hi2);
        if w <= 0.0 {
            return None;
        }
        let mut var = [0.0f64; 3];
        for (a, slot) in var.iter_mut().enumerate() {
            let mean = box_sum(1 + a, lo2, hi2) / w;
            *slot = (box_sum(4 + a, lo2, hi2) / w - mean * mean).max(0.0);
        }
        Some((w, var))
    };
    let mut best: Option<(f64, usize)> = None; // (total weighted var, split)
    for s in (b.lo[axis] + 1)..b.hi[axis] {
        let (Some((wl, vl)), Some((wr, vr))) = (stats(b.lo[axis], s), stats(s, b.hi[axis])) else {
            continue; // empty side: useless split
        };
        let total: f64 = (0..3).map(|a| wl * vl[a] + wr * vr[a]).sum();
        if best.as_ref().is_none_or(|(bt, _)| total < *bt) {
            best = Some((total, s));
        }
    }
    best.map(|(_, s)| s)
}

/// Map seeds to final pixels: opaque seeds snap to the nearest palette
/// colour in Oklab (squared distance, ties → lowest index). Alpha rules:
/// strict → binary by coverage; non-strict → mean-coverage alpha, palette
/// colour when ≥128 else the seed's own sRGB at that alpha. Cells with no
/// seed or an empty palette are transparent.
pub fn map_seeds(seeds: &Grid<SeedCell>, palette: &[Srgb8], alpha_strict: bool) -> Grid<Srgb8> {
    let palette_lab: Vec<Oklab> = palette.iter().map(Oklab::from_srgb8).collect();
    let mut out =
        Grid::new(seeds.width, seeds.height, Srgb8::TRANSPARENT).expect("grid dims validated");
    for (i, cell) in seeds.data.iter().enumerate() {
        let Some(seed) = cell.seed else { continue };
        if alpha_strict {
            if cell.alpha < 0.5 {
                continue;
            }
            out.data[i] = nearest_palette(seed, palette, &palette_lab, 255);
        } else {
            let a = (cell.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            if a >= 128 {
                out.data[i] = nearest_palette(seed, palette, &palette_lab, a);
            } else if a > 0 {
                out.data[i] = seed.to_srgb8(a);
            }
        }
    }
    out
}

fn nearest_palette(seed: Oklab, palette: &[Srgb8], palette_lab: &[Oklab], alpha: u8) -> Srgb8 {
    if palette.is_empty() {
        return seed.to_srgb8(alpha);
    }
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, pl) in palette_lab.iter().enumerate() {
        let d = seed.distance_squared(pl);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    palette[best].with_alpha(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PalettePreset;
    use crate::palettes::{endesga32, gameboy, pico8, sweetie16};
    use crate::preprocess::to_oklab_and_alpha;

    fn uniq_count(p: &[Srgb8]) -> usize {
        let mut v = p.to_vec();
        v.sort_by_key(|c| (c.r, c.g, c.b));
        v.dedup();
        v.len()
    }

    #[test]
    fn preset_counts_and_uniqueness() {
        assert_eq!(pico8().len(), 16);
        assert_eq!(gameboy().len(), 4);
        assert_eq!(sweetie16().len(), 16);
        assert_eq!(endesga32().len(), 32);
        for p in [pico8(), gameboy(), sweetie16(), endesga32()] {
            assert_eq!(uniq_count(&p), p.len(), "preset colours must be distinct");
            assert!(p.iter().all(|c| c.a == 255));
        }
    }

    fn empty_seeds(w: u32, h: u32) -> Grid<SeedCell> {
        Grid::new(
            w,
            h,
            SeedCell {
                seed: None,
                secondary: None,
                alpha: 0.0,
            },
        )
        .expect("grid")
    }

    fn run_wu(img: &Grid<Srgb8>, palette_size: u32) -> Vec<Srgb8> {
        let (lab, al) = to_oklab_and_alpha(img);
        let imp = Grid::new(img.width, img.height, 0.5f32).expect("grid");
        let cfg = PipelineConfig {
            palette_size,
            ..PipelineConfig::default()
        };
        synthesize_palette(&lab, &al, &imp, &empty_seeds(img.width, img.height), &cfg).expect("wu")
    }

    #[test]
    fn wu_solid_colour_single_entry() {
        let g = Grid::new(16, 16, Srgb8::rgb(200, 40, 90)).expect("grid");
        let pal = run_wu(&g, 16);
        assert_eq!(pal.len(), 1, "solid image must yield one colour: {pal:?}");
        assert_eq!(pal[0], Srgb8::rgb(200, 40, 90));
    }

    #[test]
    fn wu_two_colours_both_recovered() {
        let mut g = Grid::new(16, 16, Srgb8::BLACK).expect("grid");
        for y in 0..16 {
            for x in 8..16 {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::WHITE;
            }
        }
        let pal = run_wu(&g, 16);
        let close = |want: Srgb8| {
            pal.iter()
                .any(|p| Oklab::from_srgb8(p).delta_e(&Oklab::from_srgb8(&want)) < 0.02)
        };
        assert!(close(Srgb8::BLACK), "black missing in {pal:?}");
        assert!(close(Srgb8::WHITE), "white missing in {pal:?}");
        assert!(pal.len() <= 2, "two-colour image, palette {pal:?}");
    }

    #[test]
    fn wu_gradient_respects_target_size() {
        let mut g = Grid::new(64, 16, Srgb8::TRANSPARENT).expect("grid");
        for y in 0..16 {
            for x in 0..64 {
                let v = (x * 4) as u8;
                let i = g.idx(x, y);
                g.data[i] = Srgb8::rgb(v, 255 - v, 128);
            }
        }
        let pal = run_wu(&g, 8);
        assert!(!pal.is_empty());
        assert!(pal.len() <= 8, "palette {} exceeds target 8", pal.len());
    }

    #[test]
    fn wu_transparent_image_empty_palette() {
        let g = Grid::new(16, 16, Srgb8::TRANSPARENT).expect("grid");
        let pal = run_wu(&g, 16);
        assert!(pal.is_empty());
    }

    #[test]
    fn preset_and_custom_bypass_synthesis() {
        let g = Grid::new(16, 16, Srgb8::rgb(1, 2, 3)).expect("grid");
        let (lab, al) = to_oklab_and_alpha(&g);
        let imp = Grid::new(16, 16, 0.5f32).expect("grid");
        let cfg = PipelineConfig {
            palette_mode: PaletteMode::Preset(PalettePreset::GameBoy),
            ..PipelineConfig::default()
        };
        assert_eq!(
            synthesize_palette(&lab, &al, &imp, &empty_seeds(16, 16), &cfg).expect("preset"),
            gameboy()
        );
        let custom = vec![Srgb8::rgb(9, 9, 9)];
        let cfg = PipelineConfig {
            palette_mode: PaletteMode::Custom(custom.clone()),
            ..PipelineConfig::default()
        };
        assert_eq!(
            synthesize_palette(&lab, &al, &imp, &empty_seeds(16, 16), &cfg).expect("custom"),
            custom
        );
    }

    #[test]
    fn hue_shift_off_is_identity_on_solid() {
        // With hue_shift off (default) the solid-colour test above already
        // proves identity. With it on, a saturated colour must move a
        // little (toward its L-target) but stay the same colour family:
        // bounded ΔE, still opaque.
        let g = Grid::new(16, 16, Srgb8::rgb(255, 0, 0)).expect("grid");
        let (lab, al) = to_oklab_and_alpha(&g);
        let imp = Grid::new(16, 16, 0.5f32).expect("grid");
        let cfg = PipelineConfig {
            hue_shift: true,
            ..PipelineConfig::default()
        };
        let pal = synthesize_palette(&lab, &al, &imp, &empty_seeds(16, 16), &cfg).expect("wu");
        assert_eq!(pal.len(), 1);
        let d = Oklab::from_srgb8(&pal[0]).delta_e(&Oklab::from_srgb8(&Srgb8::rgb(255, 0, 0)));
        assert!(d < 0.15, "hue shift moved red too far: ΔE={d}");
        assert!(d > 0.0, "hue shift must actually shift saturated red");
    }

    #[test]
    fn map_seeds_snaps_and_applies_alpha_rules() {
        let cell = |seed: Srgb8, alpha: f32| SeedCell {
            seed: Some(Oklab::from_srgb8(&seed)),
            secondary: None,
            alpha,
        };
        let seeds = Grid::from_vec(
            3,
            1,
            vec![
                cell(Srgb8::rgb(250, 10, 10), 1.0),
                cell(Srgb8::rgb(250, 10, 10), 0.4),
                SeedCell {
                    seed: None,
                    secondary: None,
                    alpha: 1.0,
                },
            ],
        )
        .expect("grid");
        let palette = vec![Srgb8::rgb(255, 0, 0), Srgb8::rgb(0, 0, 255)];
        // Non-strict: opaque snaps to red; 0.4 coverage (~102 alpha) keeps
        // the seed's own colour at reduced alpha; no-seed is transparent.
        let out = map_seeds(&seeds, &palette, false);
        assert_eq!(out.data[0], Srgb8::rgb(255, 0, 0));
        assert_eq!(out.data[1].a, 102);
        assert_eq!(out.data[2], Srgb8::TRANSPARENT);
        // Strict: coverage 0.4 < 0.5 -> transparent.
        let strict = map_seeds(&seeds, &palette, true);
        assert_eq!(strict.data[0], Srgb8::rgb(255, 0, 0));
        assert_eq!(strict.data[1], Srgb8::TRANSPARENT);
    }
}
