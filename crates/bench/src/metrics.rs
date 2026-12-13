//! The six objective Convert-Bench metrics from ARCHITECTURE.md section 4.
//! Every color comparison happens in Oklab (via `Oklab::delta_e`); raw
//! `Srgb8` values are only compared for exact equality, never averaged or
//! distance-weighted in sRGB space.

use std::time::Instant;

use kanso_core::{Grid, Oklab, Srgb8, JND_OKLAB};

/// ABSI segment tolerance: a pixel counts as a blurred in-between color when
/// its Oklab distance to the segment joining its two opposite neighbors is
/// below 0.025 perceptual units (~1.25x the 0.02 JND). Matches the
/// ARCHITECTURE.md ABSI definition.
const ABSI_DISTANCE_MAX: f32 = 0.025;

/// Projection window for ABSI: `t` must lie in [0.2, 0.8] so the pixel is
/// genuinely *between* its neighbors, not merely close to one endpoint
/// (distance 0 to an endpoint would otherwise trivially count). Mirrors the
/// spec's `t in [0.2, 0.8]` rule.
const ABSI_T_MIN: f32 = 0.2;
const ABSI_T_MAX: f32 = 0.8;

/// Edge threshold: an Oklab step larger than one just-noticeable difference
/// (JND_OKLAB = 0.02) counts as an edge between neighboring pixels.
const EDGE_JND: f32 = JND_OKLAB;

/// Alpha at/above which a pixel counts as opaque for silhouette purposes.
/// 128 (50%) is the standard binary-alpha threshold used across the bench.
const ALPHA_OPAQUE: u8 = 128;

/// Aggregate of the six Convert-Bench metrics for one converter output.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetricSet {
    pub silhouette_iou: f32,
    pub weighted_delta_e: f32,
    pub stray_pixel_ratio: f32,
    pub jaggy_density: f32,
    pub anti_blur_index: f32,
    pub median_runtime_ms: f32,
}

fn opaque(p: &Srgb8) -> bool {
    p.a >= ALPHA_OPAQUE
}

/// Edge map: a pixel is an edge pixel when any in-bounds 4-neighbor either
/// flips the transparent/opaque class or (both opaque) differs by more than
/// one JND in Oklab.
fn edge_map(grid: &Grid<Srgb8>) -> Grid<bool> {
    let mut out = Grid::new(grid.width, grid.height, false).expect("grid dims validated");
    for y in 0..grid.height {
        for x in 0..grid.width {
            let Some(p) = grid.get(x, y) else { continue };
            let p_lab = Oklab::from_srgb8(p);
            let is_edge = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|(dx, dy)| {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx < 0 || ny < 0 || nx >= grid.width as i64 || ny >= grid.height as i64 {
                        return false;
                    }
                    let Some(q) = grid.get(nx as u32, ny as u32) else {
                        return false;
                    };
                    if opaque(p) != opaque(q) {
                        return true;
                    }
                    opaque(p) && p_lab.delta_e(&Oklab::from_srgb8(q)) > EDGE_JND
                });
            {
                let i = out.idx(x, y);
                out.data[i] = is_edge;
            }
        }
    }
    out
}

/// Chebyshev-1px dilation of a boolean mask (3x3 neighborhood).
fn dilate(mask: &Grid<bool>) -> Grid<bool> {
    let mut out = Grid::new(mask.width, mask.height, false).expect("grid dims validated");
    for y in 0..mask.height {
        for x in 0..mask.width {
            let mut on = false;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx < 0 || ny < 0 || nx >= mask.width as i64 || ny >= mask.height as i64 {
                        continue;
                    }
                    if mask.get(nx as u32, ny as u32).copied().unwrap_or(false) {
                        on = true;
                    }
                }
            }
            {
                let i = out.idx(x, y);
                out.data[i] = on;
            }
        }
    }
    out
}

/// Metric 1: Silhouette IoU with a 1px tolerance, symmetric definition.
/// Let `Er`/`Eo` be the reference/output edge sets, `dr(x)` = "pixel x is
/// within Chebyshev distance 1 of Er" and `do(x)` likewise for Eo. A pixel
/// counts as matched when it is in its own edge set AND within 1px of the
/// other set; each unmatched edge pixel costs precision on its side and
/// recall on the other, combined as an F1-style IoU:
/// `score = 2*matched / (|Er| + |Eo|)` where
/// `matched = |Er ∩ dilate(Eo)| = |Eo ∩ dilate(Er)|` for the matched count
/// below (each side counted against the other side's dilation).
/// Identical edge maps score exactly 1.0; a uniform 1px shift scores high;
/// a >=3px shift scores 0 (its edges lie outside the 1px dilation — the
/// guard against the old dilate-both definition, which effectively gave
/// 2px tolerance). Higher is better (target >= 0.72). Dimension mismatch
/// scores 0; two empty edge maps score a perfect 1.
pub fn silhouette_iou(reference: &Grid<Srgb8>, output: &Grid<Srgb8>) -> f32 {
    if reference.width != output.width || reference.height != output.height {
        return 0.0;
    }
    let er = edge_map(reference);
    let eo = edge_map(output);
    let dr = dilate(&er);
    let do_ = dilate(&eo);
    let (mut ref_total, mut out_total, mut ref_matched, mut out_matched) = (0u64, 0u64, 0u64, 0u64);
    for i in 0..er.data.len() {
        if er.data.get(i).copied().unwrap_or(false) {
            ref_total += 1;
            if do_.data.get(i).copied().unwrap_or(false) {
                ref_matched += 1;
            }
        }
        if eo.data.get(i).copied().unwrap_or(false) {
            out_total += 1;
            if dr.data.get(i).copied().unwrap_or(false) {
                out_matched += 1;
            }
        }
    }
    if ref_total + out_total == 0 {
        1.0
    } else {
        (ref_matched + out_matched) as f32 / (ref_total + out_total) as f32
    }
}

/// Importance map derived from the reference: `w = clamp(0.2 + 2.5 * c)`
/// where `c` is the largest Oklab step to any in-bounds opaque 4-neighbor.
/// The 0.2 floor mirrors ARCHITECTURE.md ("floor at 0.2 so backgrounds never
/// starve completely") and the 2.5 gain saturates weights at the 1.0 cap
/// once local contrast reaches c = 0.32, well above a strong step edge.
pub fn importance_from_reference(reference: &Grid<Srgb8>) -> Grid<f32> {
    let mut out =
        Grid::new(reference.width, reference.height, 0.2f32).expect("grid dims validated");
    for y in 0..reference.height {
        for x in 0..reference.width {
            let Some(p) = reference.get(x, y) else {
                continue;
            };
            if !opaque(p) {
                {
                    let i = out.idx(x, y);
                    out.data[i] = 0.2;
                }
                continue;
            }
            let p_lab = Oklab::from_srgb8(p);
            let mut c = 0.0f32;
            for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let nx = x as i64 + dx;
                let ny = y as i64 + dy;
                if nx < 0 || ny < 0 || nx >= reference.width as i64 || ny >= reference.height as i64
                {
                    continue;
                }
                if let Some(q) = reference.get(nx as u32, ny as u32) {
                    if opaque(q) {
                        c = c.max(p_lab.delta_e(&Oklab::from_srgb8(q)));
                    }
                }
            }
            {
                let i = out.idx(x, y);
                out.data[i] = (0.2 + 2.5 * c).clamp(0.2, 1.0);
            }
        }
    }
    out
}

/// Metric 2: Importance-weighted mean Oklab delta-E between reference and
/// output, following the ARCHITECTURE.md section 4 formula
/// `sum w(p) * e(p) / sum w(p)` summed over *all* pixels. A pixel
/// transparent in both contributes `e = 0` but its weight stays in the
/// denominator (there is no skip: the formula sums over every pixel, so
/// jointly-transparent regions dilute the error exactly as the spec
/// prescribes). An alpha-class mismatch costs exactly 1.0 (a full-unit
/// Oklab error, far above any hue mistake). A dimension mismatch returns
/// 1.0 — the worst-case alpha-mismatch cost — never 0.0, which would be a
/// perfect score for a lower-is-better metric; a zero denominator (no
/// weighted pixels at all, including the all-both-transparent case with all
/// weights zero) returns 0.0. Lower is better (target < 0.085).
pub fn importance_weighted_delta_e(
    reference: &Grid<Srgb8>,
    output: &Grid<Srgb8>,
    importance: &Grid<f32>,
) -> f32 {
    if reference.width != output.width
        || reference.height != output.height
        || importance.width != reference.width
        || importance.height != reference.height
    {
        return 1.0;
    }
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for i in 0..reference.data.len() {
        let Some(w) = importance.data.get(i) else {
            continue;
        };
        let Some(rp) = reference.data.get(i) else {
            continue;
        };
        let Some(op) = output.data.get(i) else {
            continue;
        };
        let (ro, oo) = (opaque(rp), opaque(op));
        // Both-transparent: e = 0, but the weight stays in the denominator
        // (ARCHITECTURE sum over all pixels — no skip).
        let e = if !ro && !oo {
            0.0
        } else if ro != oo {
            1.0
        } else {
            Oklab::from_srgb8(rp).delta_e(&Oklab::from_srgb8(op))
        };
        num += w * e;
        den += w;
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Metric 3: Stray-pixel ratio (%). A pixel is stray when none of its
/// in-bounds 8-neighbors has exactly the same color; pixels locked by the
/// optional protection mask are excluded from the numerator *and* from the
/// denominator (the ratio is taken over the unprotected pixels actually
/// evaluated; 0.0 when there are none, e.g. every pixel protected). Lower
/// is better (< 1.5%).
pub fn stray_pixel_ratio(output: &Grid<Srgb8>, protection: Option<&Grid<bool>>) -> f32 {
    let total = output.data.len();
    if total == 0 {
        return 0.0;
    }
    let mut stray = 0u64;
    let mut evaluated = 0u64;
    for y in 0..output.height {
        for x in 0..output.width {
            let Some(p) = output.get(x, y) else { continue };
            let protected = protection
                .and_then(|m| m.get(x, y))
                .copied()
                .unwrap_or(false);
            if protected {
                continue;
            }
            evaluated += 1;
            let mut has_match = false;
            'nbr: for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx < 0 || ny < 0 || nx >= output.width as i64 || ny >= output.height as i64 {
                        continue;
                    }
                    if let Some(q) = output.get(nx as u32, ny as u32) {
                        if q == p {
                            has_match = true;
                            break 'nbr;
                        }
                    }
                }
            }
            if !has_match {
                stray += 1;
            }
        }
    }
    if evaluated == 0 {
        0.0
    } else {
        stray as f32 * 100.0 / evaluated as f32
    }
}

/// Metric 4: Jaggy / double-pixel density (% of contour pixels).
///
/// Definition (precise): a *contour* pixel has at least one in-bounds
/// 4-neighbor of a different exact color. A contour pixel `p` is *flagged*
/// when it is the singleton of some fully in-bounds 2x2 block in which the
/// other three cells share one color different from `p` — the classic
/// L-corner / double-pixel step on a diagonal contour. The metric is
/// `100 * flagged / contour` (0 when there is no contour). Lower is better
/// (target < 4%).
pub fn jaggy_density(output: &Grid<Srgb8>) -> f32 {
    if output.width < 2 || output.height < 2 || output.data.is_empty() {
        return 0.0;
    }
    let (w, h) = (output.width, output.height);
    let at = |x: u32, y: u32| output.get(x, y).copied();

    // Contour mask: any exact-different in-bounds 4-neighbor.
    let mut contour = Grid::new(w, h, false).expect("grid dims validated");
    for y in 0..h {
        for x in 0..w {
            let Some(p) = at(x, y) else { continue };
            let is_c = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|(dx, dy)| {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        return false;
                    }
                    at(nx as u32, ny as u32).map(|q| q != p).unwrap_or(false)
                });
            {
                let i = contour.idx(x, y);
                contour.data[i] = is_c;
            }
        }
    }
    let contour_count = contour.data.iter().filter(|c| **c).count();
    if contour_count == 0 {
        return 0.0;
    }

    // Flag singletons of 3+1 blocks.
    let mut flagged = Grid::new(w, h, false).expect("grid dims validated");
    for by in 0..h - 1 {
        for bx in 0..w - 1 {
            let cells = [(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)];
            let cols: Vec<Option<Srgb8>> = cells.iter().map(|(x, y)| at(*x, *y)).collect();
            for i in 0..4 {
                let Some(c) = cols[i] else { continue };
                let others: Vec<Srgb8> =
                    (0..4).filter(|k| *k != i).filter_map(|k| cols[k]).collect();
                if others.len() == 3
                    && others[0] == others[1]
                    && others[1] == others[2]
                    && others[0] != c
                {
                    let (x, y) = cells[i];
                    {
                        let i = flagged.idx(x, y);
                        flagged.data[i] = true;
                    }
                }
            }
        }
    }

    let mut n_flag = 0u64;
    for (cv, fv) in contour.data.iter().zip(flagged.data.iter()) {
        if *cv && *fv {
            n_flag += 1;
        }
    }
    n_flag as f32 * 100.0 / contour_count as f32
}

/// True when Oklab point `p` lies on the interior of segment `a`-`b`: the
/// projection parameter `t` is in [ABSI_T_MIN, ABSI_T_MAX] and the distance
/// to the clamped segment point is below ABSI_DISTANCE_MAX.
fn in_between(p: &Oklab, a: &Oklab, b: &Oklab) -> bool {
    let ab = (b.l - a.l, b.a - a.a, b.b - a.b);
    let ap = (p.l - a.l, p.a - a.a, p.b - a.b);
    let len2 = ab.0 * ab.0 + ab.1 * ab.1 + ab.2 * ab.2;
    if len2 <= 0.0 {
        return false;
    }
    let t_raw = (ap.0 * ab.0 + ap.1 * ab.1 + ap.2 * ab.2) / len2;
    let t = t_raw.clamp(0.0, 1.0);
    let proj = Oklab {
        l: a.l + ab.0 * t,
        a: a.a + ab.1 * t,
        b: a.b + ab.2 * t,
    };
    (ABSI_T_MIN..=ABSI_T_MAX).contains(&t_raw) && p.delta_e(&proj) < ABSI_DISTANCE_MAX
}

/// Metric 5: Anti-Blur Sharpness Index (%). A pixel is a *candidate* when it
/// is opaque and has an opposite neighbor pair (left/right or up/down, both
/// in bounds and opaque) whose Oklab distance exceeds 2 JNDs — i.e. it sits
/// on a real step edge. It is counted as blurred when its color lies strictly
/// between that opposite pair in Oklab space (see [`in_between`]), the
/// signature of box-average smearing. The metric is `100 * blurred /
/// candidates` (0 when no candidates). Lower (approx 0) is better (< 2%).
pub fn anti_blur_sharpness_index(output: &Grid<Srgb8>) -> f32 {
    let (w, h) = (output.width, output.height);
    if w == 0 || h == 0 {
        return 0.0;
    }
    let lab_at = |x: u32, y: u32| output.get(x, y).map(|p| (Oklab::from_srgb8(p), opaque(p)));

    let mut candidates = 0u64;
    let mut blurred = 0u64;
    for y in 0..h {
        for x in 0..w {
            let Some((p_lab, true)) = lab_at(x, y) else {
                continue;
            };
            let mut is_candidate = false;
            let mut is_blurred = false;
            // Horizontal opposite pair (L, R).
            if x > 0 && x + 1 < w {
                let l_op = lab_at(x - 1, y);
                let r_op = lab_at(x + 1, y);
                if let (Some((l_lab, true)), Some((r_lab, true))) = (l_op, r_op) {
                    if l_lab.delta_e(&r_lab) > 2.0 * EDGE_JND {
                        is_candidate = true;
                        if in_between(&p_lab, &l_lab, &r_lab) {
                            is_blurred = true;
                        }
                    }
                }
            }
            // Vertical opposite pair (U, D).
            if y > 0 && y + 1 < h {
                let u_op = lab_at(x, y - 1);
                let d_op = lab_at(x, y + 1);
                if let (Some((u_lab, true)), Some((d_lab, true))) = (u_op, d_op) {
                    if u_lab.delta_e(&d_lab) > 2.0 * EDGE_JND {
                        is_candidate = true;
                        if in_between(&p_lab, &u_lab, &d_lab) {
                            is_blurred = true;
                        }
                    }
                }
            }
            if is_candidate {
                candidates += 1;
                if is_blurred {
                    blurred += 1;
                }
            }
        }
    }
    if candidates == 0 {
        0.0
    } else {
        blurred as f32 * 100.0 / candidates as f32
    }
}

/// Median of a slice (sorted in place). Empty input yields 0.0; even-length
/// input averages the two middle values as `a * 0.5 + b * 0.5` so a pair of
/// large finite values (e.g. `f32::MAX`) cannot overflow to `inf`. Ordering
/// uses `f32::total_cmp`, a total order in which positive NaN sorts greatest
/// (after `+inf`): non-finite entries therefore sort last deterministically
/// instead of breaking the comparator.
pub fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        values[n / 2 - 1] * 0.5 + values[n / 2] * 0.5
    }
}

/// Metric 6 helper: median wall-clock runtime in milliseconds of `f`,
/// single-threaded. Runs 3 warmup iterations (uncounted, so caches/JIT-free
/// first-call costs do not skew the result) then 11 timed iterations and
/// reports their median — 11 is odd so the median is always an observed run.
pub fn median_runtime_ms<F: FnMut()>(mut f: F) -> f32 {
    for _ in 0..3 {
        f();
    }
    let mut samples = Vec::with_capacity(11);
    for _ in 0..11 {
        let start = Instant::now();
        f();
        samples.push(start.elapsed().as_secs_f32() * 1000.0);
    }
    median(&mut samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(w: u32, h: u32, rows: &[&[Srgb8]]) -> Grid<Srgb8> {
        let mut g = Grid::new(w, h, Srgb8::TRANSPARENT).expect("grid dims validated");
        for (y, row) in rows.iter().enumerate() {
            for (x, p) in row.iter().enumerate() {
                {
                    let i = g.idx(x as u32, y as u32);
                    g.data[i] = *p;
                }
            }
        }
        g
    }

    /// Vertical hard boundary at column `boundary`: black left of it,
    /// white from it onward.
    fn boundary_grid(w: u32, h: u32, boundary: u32) -> Grid<Srgb8> {
        let mut g = Grid::new(w, h, Srgb8::WHITE).expect("grid dims validated");
        for y in 0..h {
            for x in 0..boundary {
                let i = g.idx(x, y);
                g.data[i] = Srgb8::BLACK;
            }
        }
        g
    }

    #[test]
    fn median_cases() {
        assert_eq!(median(&mut []), 0.0);
        assert_eq!(median(&mut [7.0]), 7.0);
        assert!((median(&mut [1.0, 3.0, 2.0]) - 2.0).abs() < 1e-6);
        assert!((median(&mut [1.0, 2.0, 3.0, 4.0]) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn median_nan_and_overflow_cases() {
        // total_cmp places +NaN greatest, so it sorts last and the median
        // of [1.0, NaN, 100.0] lands on 100.0.
        let m = median(&mut [1.0, f32::NAN, 100.0]);
        assert_eq!(m, 100.0, "median with NaN was {m}");
        // a * 0.5 + b * 0.5 must not overflow to inf for f32::MAX pairs.
        let m = median(&mut [f32::MAX, f32::MAX]);
        assert!(m.is_finite(), "median of MAX pair must stay finite");
        assert_eq!(m, f32::MAX);
    }

    #[test]
    fn iou_cases() {
        let edge = grid(
            4,
            4,
            &[
                &[Srgb8::BLACK, Srgb8::BLACK, Srgb8::WHITE, Srgb8::WHITE],
                &[Srgb8::BLACK, Srgb8::BLACK, Srgb8::WHITE, Srgb8::WHITE],
                &[Srgb8::BLACK, Srgb8::BLACK, Srgb8::WHITE, Srgb8::WHITE],
                &[Srgb8::BLACK, Srgb8::BLACK, Srgb8::WHITE, Srgb8::WHITE],
            ],
        );
        let uniform = Grid::new(4, 4, Srgb8::BLACK).expect("grid dims validated");
        // Symmetric tolerant IoU: identical edge maps match on both sides
        // (every edge pixel is within 1px of the other set, itself), so a
        // perfect replica scores a perfect 1.0.
        let identical = silhouette_iou(&edge, &edge);
        assert!(
            (identical - 1.0).abs() < 1e-6,
            "identical edges scored {identical}"
        );
        assert!((silhouette_iou(&uniform, &uniform) - 1.0).abs() < 1e-6);
        assert_eq!(silhouette_iou(&edge, &uniform), 0.0);
    }

    #[test]
    fn iou_shift_tolerance_cases() {
        // 16x8 vertical black/white boundary: reference at column 8.
        let reference = boundary_grid(16, 8, 8);
        // Output shifted by 1px (boundary at column 9): its undilated edges
        // lie inside dilate(ref_edges) -> positive score.
        let shifted1 = boundary_grid(16, 8, 9);
        let s1 = silhouette_iou(&reference, &shifted1);
        assert!(s1 > 0.0, "1px shift scored {s1}");
        // Output shifted by 3px (boundary at column 12): outside the 1px
        // dilation -> disjoint -> exactly 0.0 (the guard against the old
        // double-dilation, which would still have scored > 0 here).
        let shifted3 = boundary_grid(16, 8, 12);
        assert_eq!(silhouette_iou(&reference, &shifted3), 0.0);
    }

    #[test]
    fn weighted_delta_e_cases() {
        let a = Grid::new(2, 1, Srgb8::rgb(200, 40, 40)).expect("grid dims validated");
        let ones = Grid::new(2, 1, 1.0f32).expect("grid dims validated");
        assert_eq!(importance_weighted_delta_e(&a, &a, &ones), 0.0);
        // ref opaque + out transparent at pixel 1 (e = 1.0); pixel 0 is
        // identical (e = 0). Both weights stay in the denominator -> 0.5,
        // the exact ARCHITECTURE sum-over-all-pixels value.
        let mut out1 = a.clone();
        out1.data[1] = Srgb8::TRANSPARENT;
        assert!((importance_weighted_delta_e(&a, &out1, &ones) - 0.5).abs() < 1e-6);
        // Dilution proof: a third, both-transparent pixel (e = 0, weight
        // kept) also counts -> (1.0) / 3.0, not the old skip-value 1.0.
        let a3 = Grid::new(3, 1, Srgb8::rgb(200, 40, 40)).expect("grid dims validated");
        let ones3 = Grid::new(3, 1, 1.0f32).expect("grid dims validated");
        let mut ref3 = a3.clone();
        let mut out3 = a3.clone();
        ref3.data[2] = Srgb8::TRANSPARENT;
        out3.data[1] = Srgb8::TRANSPARENT;
        out3.data[2] = Srgb8::TRANSPARENT;
        assert!(
            (importance_weighted_delta_e(&ref3, &out3, &ones3) - 1.0f32 / 3.0).abs() < 1e-6,
            "both-transparent weight must dilute: {}",
            importance_weighted_delta_e(&ref3, &out3, &ones3)
        );
        // single-pixel 1x1 mismatch -> 1.0
        let r1 = Grid::new(1, 1, Srgb8::BLACK).expect("grid dims validated");
        let o1 = Grid::new(1, 1, Srgb8::TRANSPARENT).expect("grid dims validated");
        let w1 = Grid::new(1, 1, 1.0f32).expect("grid dims validated");
        assert!((importance_weighted_delta_e(&r1, &o1, &w1) - 1.0).abs() < 1e-6);
        // both transparent everywhere -> e = 0 over all pixels -> 0.0
        let mut ref1 = a.clone();
        ref1.data[1] = Srgb8::TRANSPARENT;
        assert_eq!(importance_weighted_delta_e(&ref1, &ref1, &ones), 0.0);
        // dimension mismatch -> worst case 1.0, never a perfect 0.0
        let other = Grid::new(1, 1, Srgb8::BLACK).expect("grid dims validated");
        assert_eq!(importance_weighted_delta_e(&a, &other, &ones), 1.0);
        let short_imp = Grid::new(1, 1, 1.0f32).expect("grid dims validated");
        assert_eq!(importance_weighted_delta_e(&a, &a, &short_imp), 1.0);
    }

    #[test]
    fn stray_cases() {
        let uniform = Grid::new(4, 4, Srgb8::WHITE).expect("grid dims validated");
        assert_eq!(stray_pixel_ratio(&uniform, None), 0.0);

        let mut g = uniform.clone();
        {
            let i = g.idx(1, 1);
            g.data[i] = Srgb8::BLACK;
        }
        assert!((stray_pixel_ratio(&g, None) - 6.25).abs() < 1e-4);

        let mut prot = Grid::new(4, 4, false).expect("grid dims validated");
        {
            let i = prot.idx(1, 1);
            prot.data[i] = true;
        }
        assert_eq!(stray_pixel_ratio(&g, Some(&prot)), 0.0);

        // Denominator excludes protected pixels: protect 8 of the 15 white
        // pixels (none of them the stray black at (1,1)). Every remaining
        // unprotected white still has a white neighbor, so the only stray
        // is (1,1): 1 stray over 16 - 8 = 8 evaluated pixels -> 12.5.
        let mut prot8 = Grid::new(4, 4, false).expect("grid dims validated");
        for (x, y) in [
            (0, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (2, 1),
            (0, 2),
            (2, 2),
            (3, 2),
        ] {
            let i = prot8.idx(x, y);
            prot8.data[i] = true;
        }
        let spr = stray_pixel_ratio(&g, Some(&prot8));
        assert!((spr - 12.5).abs() < 1e-4, "expected 12.5, got {spr}");

        // Every pixel protected -> zero evaluated -> 0.0 (no divide-by-zero).
        let all_prot = Grid::new(4, 4, true).expect("grid dims validated");
        assert_eq!(stray_pixel_ratio(&g, Some(&all_prot)), 0.0);
    }

    #[test]
    fn jaggy_cases() {
        // Single black pixel in a 4x4 white field: contour = the black pixel
        // plus its 4 orthogonal white neighbors (5); only the black pixel is
        // a 3+1 singleton -> 1/5 = 20%.
        let mut g = Grid::new(4, 4, Srgb8::WHITE).expect("grid dims validated");
        {
            let i = g.idx(1, 1);
            g.data[i] = Srgb8::BLACK;
        }
        assert!((jaggy_density(&g) - 20.0).abs() < 0.01);

        // Straight vertical hard edge has no L-corners.
        let mut e = Grid::new(8, 8, Srgb8::WHITE).expect("grid dims validated");
        for y in 0..8 {
            for x in 0..4 {
                {
                    let i = e.idx(x, y);
                    e.data[i] = Srgb8::BLACK;
                }
            }
        }
        assert_eq!(jaggy_density(&e), 0.0);
    }

    #[test]
    fn absi_cases() {
        // Hard edge: no in-between colors at all.
        let mut e = Grid::new(8, 8, Srgb8::WHITE).expect("grid dims validated");
        for y in 0..8 {
            for x in 0..4 {
                {
                    let i = e.idx(x, y);
                    e.data[i] = Srgb8::BLACK;
                }
            }
        }
        assert_eq!(anti_blur_sharpness_index(&e), 0.0);
        assert_eq!(
            anti_blur_sharpness_index(&Grid::new(4, 4, Srgb8::WHITE).expect("grid dims validated")),
            0.0
        );

        // Gray column x=4 between black (left) and white (right): the gray
        // pixels lie on the black-white Oklab segment -> ABSI > 5%.
        let mut b = Grid::new(8, 8, Srgb8::WHITE).expect("grid dims validated");
        for y in 0..8 {
            for x in 0..4 {
                {
                    let i = b.idx(x, y);
                    b.data[i] = Srgb8::BLACK;
                }
            }
            {
                let i = b.idx(4, y);
                b.data[i] = Srgb8::rgb(128, 128, 128);
            }
        }
        assert!(
            anti_blur_sharpness_index(&b) > 5.0,
            "gray column must read as blur"
        );
    }

    #[test]
    fn importance_range_and_edge_weight() {
        let mut g = Grid::new(4, 4, Srgb8::WHITE).expect("grid dims validated");
        {
            let i = g.idx(1, 1);
            g.data[i] = Srgb8::BLACK;
        }
        let imp = importance_from_reference(&g);
        assert_eq!((imp.width, imp.height), (4, 4));
        for v in &imp.data {
            assert!((0.2..=1.0).contains(v), "weight {} out of [0.2, 1.0]", v);
        }
        let flat = imp.data[imp.idx(3, 3)];
        let edge = imp.data[imp.idx(1, 1)];
        assert!(
            edge > flat,
            "edge weight {edge} must exceed flat weight {flat}"
        );
    }
}
