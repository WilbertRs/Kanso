//! Milestone 6 offline semantic simulation: ground-truth `ExternalMaps`
//! for the `foliage_landscape` fixture, built directly from the fixture
//! geometry.
//!
//! This is the *oracle* counterpart of the browser SegFormer path
//! (`apps/web/src/worker/ade20k.ts`): same bucket params, same synthesis
//! rules (neighbour class/bucket diffs → edge 1.0/0.65 stamped on both
//! pixels, flatten carved by `(1 − edge)`, importance boosted along
//! edges), but at full 512² source resolution with perfect boundaries.
//! The `kanso_semantic_sim` bench column therefore measures the ceiling
//! of semantic guidance — the shipping web path (128² logits → letterbox
//! crop → bilinear resize) lands somewhere between pure-math `kanso_m5`
//! and this column. It needs no network, so CI/README numbers are
//! reproducible offline.

use kanso_core::{ExternalMaps, Grid};

use crate::fixtures::{hill_polygon, point_in_polygon};

/// Semantic buckets mirroring `BUCKET_INFO` in `apps/web/src/lib/types.ts`
/// (flatten/importance per bucket). Keep the two in sync. The foliage
/// fixture has no Architecture region, so that variant is omitted here —
/// the web-side table still defines it for real photos.
#[derive(Clone, Copy, PartialEq)]
enum Bucket {
    Hero,
    Foliage,
    Background,
}

impl Bucket {
    fn flatten(self) -> f32 {
        match self {
            Bucket::Hero => 0.08,
            Bucket::Foliage => 0.85,
            Bucket::Background => 0.95,
        }
    }
    fn importance(self) -> f32 {
        match self {
            Bucket::Hero => 0.98,
            Bucket::Foliage => 0.60,
            Bucket::Background => 0.18,
        }
    }
}

/// Signpost polygons — MUST mirror `foliage_landscape()` in fixtures.rs
/// (post trapezoid + two boards). Drawn last in the fixture, hence they
/// win the ground-truth precedence here too.
const POST: [(f32, f32); 4] = [
    (356.0, 330.0),
    (372.0, 330.0),
    (374.0, 492.0),
    (354.0, 492.0),
];
const BOARD_TOP: [(f32, f32); 4] = [
    (318.0, 336.0),
    (428.0, 336.0),
    (428.0, 362.0),
    (318.0, 362.0),
];
const BOARD_BOT: [(f32, f32); 4] = [
    (330.0, 372.0),
    (414.0, 372.0),
    (414.0, 396.0),
    (330.0, 396.0),
];

fn in_ellipse(px: f32, py: f32, cx: f32, cy: f32, rx: f32, ry: f32) -> bool {
    let ex = (px - cx) / rx;
    let ey = (py - cy) / ry;
    ex * ex + ey * ey < 1.0
}

/// Ground-truth (ADE20K class index, bucket) at pixel-centre `(px, py)`,
/// in the fixture's paint order (later draws win): signpost → canopy →
/// trunk → grass → hill → sky.
fn gt_class(px: f32, py: f32, hill: &[(f32, f32)]) -> (u16, Bucket) {
    if point_in_polygon(px, py, &POST)
        || point_in_polygon(px, py, &BOARD_TOP)
        || point_in_polygon(px, py, &BOARD_BOT)
    {
        return (43, Bucket::Hero); // signboard
    }
    // Canopy: union of the two ellipses (strict < 1, as in the fixture).
    // The speckle rim band stays `tree` — a same-bucket internal ring
    // would be semantically false.
    if in_ellipse(px, py, 300.0, 185.0, 185.0, 118.0)
        || in_ellipse(px, py, 415.0, 230.0, 105.0, 82.0)
    {
        return (4, Bucket::Foliage); // tree
    }
    let in_trunk = (352.0..=368.0).contains(&px) && (250.0..=492.0).contains(&py);
    if in_trunk {
        return (4, Bucket::Foliage);
    }
    if py >= 300.0 {
        return (9, Bucket::Foliage); // grass
    }
    if point_in_polygon(px, py, hill) {
        return (68, Bucket::Foliage); // hill
    }
    (2, Bucket::Background) // sky
}

/// Build the ground-truth semantic maps for `foliage_landscape` at 512²:
/// per-pixel class/bucket labels, then edge/flatten/importance synthesis
/// mirroring `ade20k.ts::synthesizeMaps` exactly (right+down neighbour
/// pairs, both pixels stamped, flatten carved by `(1 − edge)`,
/// importance boosted by `0.15·edge`).
pub fn foliage_ground_truth_maps() -> ExternalMaps {
    const SIZE: u32 = 512;
    let hill = hill_polygon();
    let mut labels = vec![0u16; (SIZE * SIZE) as usize];
    let mut buckets = vec![Bucket::Background; (SIZE * SIZE) as usize];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (cls, bucket) = gt_class(x as f32 + 0.5, y as f32 + 0.5, &hill);
            let i = (y * SIZE + x) as usize;
            labels[i] = cls;
            buckets[i] = bucket;
        }
    }
    let mut edge = vec![0.0f32; labels.len()];
    let mut importance = vec![0.0f32; labels.len()];
    let mut flatten = vec![0.0f32; labels.len()];
    for i in 0..labels.len() {
        importance[i] = buckets[i].importance();
        flatten[i] = buckets[i].flatten();
    }
    let stamp = |edge: &mut [f32], a: usize, b: usize, v: f32| {
        if v > edge[a] {
            edge[a] = v;
        }
        if v > edge[b] {
            edge[b] = v;
        }
    };
    for y in 0..SIZE as usize {
        for x in 0..SIZE as usize {
            let p = y * SIZE as usize + x;
            let neighbours = [
                if x + 1 < SIZE as usize {
                    Some(p + 1)
                } else {
                    None
                },
                if y + 1 < SIZE as usize {
                    Some(p + SIZE as usize)
                } else {
                    None
                },
            ];
            for q in neighbours.into_iter().flatten() {
                if labels[q] == labels[p] {
                    continue;
                }
                let v = if buckets[q] != buckets[p] { 1.0 } else { 0.65 };
                stamp(&mut edge, p, q, v);
            }
        }
    }
    for i in 0..labels.len() {
        flatten[i] *= 1.0 - edge[i];
        importance[i] = (importance[i] + 0.15 * edge[i]).min(1.0);
    }
    // Sizes are construction-guaranteed (512*512 == len by the loops
    // above), so from_vec cannot fail here.
    let mk = |data: Vec<f32>| Grid::from_vec(SIZE, SIZE, data).expect("512x512 map");
    ExternalMaps {
        edge_map: Some(mk(edge)),
        importance_map: Some(mk(importance)),
        flatten_map: Some(mk(flatten)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(maps: &ExternalMaps, x: u32, y: u32) -> (f32, f32, f32) {
        let get = |g: &Option<Grid<f32>>| {
            g.as_ref()
                .and_then(|g| g.get(x, y).copied())
                .unwrap_or(f32::NAN)
        };
        (
            get(&maps.edge_map),
            get(&maps.importance_map),
            get(&maps.flatten_map),
        )
    }

    #[test]
    fn ground_truth_probes() {
        let maps = foliage_ground_truth_maps();
        // Dims + values contract.
        for g in [&maps.edge_map, &maps.importance_map, &maps.flatten_map] {
            let g = g.as_ref().expect("map present");
            assert_eq!((g.width, g.height), (512, 512));
            assert!(
                g.data.iter().all(|v| (0.0..=1.0).contains(v)),
                "values in [0,1]"
            );
        }
        assert!(maps.validate_against(512, 512).is_ok());
        // Sky probe (60,30): Background bucket, flatten 0.95, no edge.
        let (e, imp, flat) = at(&maps, 60, 30);
        assert_eq!(e, 0.0);
        assert!((flat - 0.95).abs() < 1e-6, "sky flatten {flat}");
        assert!((imp - 0.18).abs() < 1e-6, "sky importance {imp}");
        // Canopy interior (300,185): Foliage, flatten 0.85 (no edge inside).
        let (e, imp, flat) = at(&maps, 300, 185);
        assert_eq!(e, 0.0);
        assert!((flat - 0.85).abs() < 1e-6, "canopy flatten {flat}");
        assert!((imp - 0.60).abs() < 1e-6, "canopy importance {imp}");
        // Signboard interior (364,349): Hero, flatten 0.08.
        let (_, imp, flat) = at(&maps, 364, 349);
        assert!((flat - 0.08).abs() < 1e-6, "signboard flatten {flat}");
        assert!(imp >= 0.98, "signboard importance {imp}");
        // Grass (100,480): Foliage.
        let (_, _, flat) = at(&maps, 100, 480);
        assert!((flat - 0.85).abs() < 1e-6, "grass flatten {flat}");
        // Trunk below canopy (360,310): Foliage (outside ellipses, above post).
        let (_, _, flat) = at(&maps, 360, 310);
        assert!((flat - 0.85).abs() < 1e-6, "trunk flatten {flat}");
        // Hill (100,240): Foliage bucket (class 68).
        let (_, imp, _) = at(&maps, 100, 240);
        assert!((imp - 0.60).abs() < 1e-6, "hill importance {imp}");
        // Canopy silhouette: the first outside pixel above the canopy
        // (300,66) is stamped edge=1.0 by its inside down-neighbour
        // (canopy top at x=300 is y≈67).
        let (e, _, _) = at(&maps, 300, 66);
        assert_eq!(e, 1.0, "canopy silhouette edge");
        // Signpost boundary: Hero vs Foliage → edge 1.0 on the board rim.
        let (e, _, _) = at(&maps, 318, 349);
        assert_eq!(e, 1.0, "signpost rim edge");
    }
}
