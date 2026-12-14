//! Core data structures: [`Grid<T>`], [`ExternalMaps`], [`DebugArtifacts`],
//! [`ConvertResult`], plus the deterministic hashing helpers
//! [`splitmix64`] and [`GridHash`].
//!
//! Determinism (CLAUDE.md invariant 3): `hash64` exists so tests and the
//! bench harness can assert bit-identical output across runs/platforms
//! without comparing whole buffers. It folds dimensions and every element
//! through SplitMix64 — a fixed, seedable, platform-independent mixer —
//! never through `HashMap`/`RandomState`.

use crate::color::Srgb8;
use crate::error::KansoError;

/// SplitMix64 finaliser: a bijective 64-bit mix (Stafford variant 13
/// multipliers `0xBF58476D1CE4E5B9` / `0x94D049BB133111EB`, shifts 30/27/31)
/// with the golden-gamma increment `0x9E3779B97F4A7C15` (= `2^64 / φ`, the
/// best-spread odd increment). Pure function of its input: same input bits
/// always give the same output bits on every platform.
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Element mixer for [`Grid::hash64`]. Implementors fold one element into a
/// running state deterministically; provided impls cover every element type
/// used by the pipeline (`Srgb8`, `f32`, `bool`, `u8`).
pub trait GridHash {
    /// Fold `self` into `state`, returning the new state.
    fn mix(&self, state: u64) -> u64;
}

impl GridHash for Srgb8 {
    fn mix(&self, state: u64) -> u64 {
        // FNV-1a style byte fold (FNV prime 0x100000001b3 = 2^40 + 2^8 + 0xb3;
        // offset basis is applied by the caller). Byte order r,g,b,a is fixed.
        let mut s = state;
        for byte in [self.r, self.g, self.b, self.a] {
            s ^= u64::from(byte);
            s = s.wrapping_mul(0x0000_0100_0000_01B3);
        }
        s
    }
}

impl GridHash for f32 {
    fn mix(&self, state: u64) -> u64 {
        // Bit pattern (not value) so NaN payloads / -0.0 hash stably.
        splitmix64(state ^ u64::from(self.to_bits()))
    }
}

impl GridHash for bool {
    fn mix(&self, state: u64) -> u64 {
        splitmix64(state ^ u64::from(*self as u8))
    }
}

impl GridHash for u8 {
    fn mix(&self, state: u64) -> u64 {
        splitmix64(state ^ u64::from(*self))
    }
}

/// A row-major 2D buffer: `data[y * width + x]` is pixel `(x, y)`.
///
/// Invariant maintained by the constructors: `data.len() == width * height`
/// (for `from_vec` this is validated; `new` allocates exactly that many).
/// Fields are public for hot-loop access; use `get`/`get_mut`/`index` when
/// coordinates come from untrusted input.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid<T> {
    /// Number of columns.
    pub width: u32,
    /// Number of rows.
    pub height: u32,
    /// Row-major elements, length `width * height`.
    pub data: Vec<T>,
}

impl<T> Grid<T> {
    /// Allocate a `w`×`h` grid filled with clones of `fill`.
    ///
    /// Returns [`KansoError::DimensionMismatch`] instead of panicking when
    /// `w * h` overflows `usize` (e.g. `u32::MAX` × `u32::MAX` on a 32-bit
    /// target) or exceeds the maximum byte length a `Vec<T>` may hold
    /// (`isize::MAX` bytes, the allocator's limit) — the previous
    /// saturating allocation aborted with a capacity-overflow panic on
    /// such inputs. Callers in `kanso-core` only allocate pipeline-sized
    /// buffers, so both errors indicate a bogus caller-supplied shape.
    pub fn new(w: u32, h: u32, fill: T) -> Result<Grid<T>, KansoError>
    where
        T: Clone,
    {
        let len = (w as usize)
            .checked_mul(h as usize)
            .ok_or_else(|| KansoError::DimensionMismatch(format!("grid too large: {w}x{h}")))?;
        // `Vec` byte length must fit in `isize`; guard before allocating so
        // `vec!` surfaces a recoverable error rather than a capacity panic.
        let max_len = (isize::MAX as usize) / std::mem::size_of::<T>().max(1);
        if len > max_len {
            return Err(KansoError::DimensionMismatch(format!(
                "grid too large: {w}x{h} ({len} elements exceeds maximum of {max_len})"
            )));
        }
        Ok(Grid {
            width: w,
            height: h,
            data: vec![fill; len],
        })
    }

    /// Build a grid from an existing buffer, validating
    /// `data.len() == w * h`. On mismatch returns
    /// [`KansoError::DimensionMismatch`] naming expected vs. actual counts.
    pub fn from_vec(w: u32, h: u32, data: Vec<T>) -> Result<Grid<T>, KansoError> {
        let expected = (w as usize).saturating_mul(h as usize);
        if data.len() != expected {
            return Err(KansoError::DimensionMismatch(format!(
                "expected {expected} elements for {w}x{h} grid, got {}",
                data.len()
            )));
        }
        Ok(Grid {
            width: w,
            height: h,
            data,
        })
    }

    /// Flat index of `(x, y)` if `(x, y)` is inside the grid, else `None`.
    pub fn index(&self, x: u32, y: u32) -> Option<usize> {
        if x < self.width && y < self.height {
            Some((y as usize) * (self.width as usize) + (x as usize))
        } else {
            None
        }
    }

    /// Borrow the element at `(x, y)`; `None` when out of bounds.
    pub fn get(&self, x: u32, y: u32) -> Option<&T> {
        self.index(x, y).and_then(|i| self.data.get(i))
    }

    /// Mutably borrow the element at `(x, y)`; `None` when out of bounds.
    pub fn get_mut(&mut self, x: u32, y: u32) -> Option<&mut T> {
        match self.index(x, y) {
            Some(i) => self.data.get_mut(i),
            None => None,
        }
    }

    /// Flat index of `(x, y)`: `y * width + x`.
    ///
    /// # Precondition
    /// `x < width` and `y < height`. Violating it in a debug build trips a
    /// `debug_assert!`; in release the precondition check is compiled away,
    /// so this returns a meaningless *aliased* index — a value that may
    /// silently fall inside the buffer and point at an unrelated pixel
    /// (wrong result, no panic), or beyond it (a later index into `data`
    /// panics). It never panics by itself. Prefer [`Grid::index`] /
    /// [`Grid::get`] when coordinates are untrusted.
    pub fn idx(&self, x: u32, y: u32) -> usize {
        debug_assert!(
            x < self.width && y < self.height,
            "idx precondition violated: ({x},{y}) outside {}x{}",
            self.width,
            self.height
        );
        (y as usize) * (self.width as usize) + (x as usize)
    }

    /// Apply `f` to every element, producing a new grid of the same shape.
    pub fn map<U>(&self, f: impl Fn(T) -> U) -> Grid<U>
    where
        T: Clone,
    {
        Grid {
            width: self.width,
            height: self.height,
            data: self.data.iter().cloned().map(f).collect(),
        }
    }

    /// Overwrite every element with a clone of `v`.
    pub fn fill(&mut self, v: T)
    where
        T: Clone,
    {
        self.data.fill(v);
    }
}

impl<T> Grid<T> {
    /// Deterministic 64-bit fingerprint of shape + contents.
    ///
    /// Starts from the FNV-1a 64-bit offset basis `0xcbf29ce484222325`
    /// (the standard FNV initial state, chosen for its odd, well-spread
    /// bits), folds in width then height via [`splitmix64`], then folds
    /// each element via [`GridHash::mix`] in row-major order. Identical
    /// grids always hash identically, on every platform.
    pub fn hash64(&self) -> u64
    where
        T: GridHash,
    {
        let mut state: u64 = 0xcbf2_9ce4_8422_2325;
        state = splitmix64(state ^ u64::from(self.width));
        state = splitmix64(state ^ u64::from(self.height));
        for el in &self.data {
            state = el.mix(state);
        }
        state
    }
}

/// Optional per-pixel maps injected from outside the core (e.g. ONNX edge /
/// saliency / segmentation outputs; CLAUDE.md invariant 5: AI provides maps
/// only, never pixels). `None` means "compute this map with the pure-math
/// path".
///
/// Maps may be supplied at **any resolution ≥1×1** (e.g. a SegFormer-style
/// model emitting 128×128 maps for a 512×512 photo): [`crate::convert`]
/// bilinearly resamples each present map to the working resolution before
/// any stage consumes it. Bilinear is used only for these metadata maps,
/// never for image/cell colours (invariant 2).
#[derive(Clone, Debug, Default)]
pub struct ExternalMaps {
    /// Optional edge-strength map in `[0.0, 1.0]`, any resolution ≥1×1.
    pub edge_map: Option<Grid<f32>>,
    /// Optional importance/saliency map in `[0.0, 1.0]`, any resolution ≥1×1.
    pub importance_map: Option<Grid<f32>>,
    /// Optional texture-flattening guidance in `[0.0, 1.0]`, any resolution
    /// ≥1×1: 0 = preserve crisp internal detail, 1 = homogeneous texture
    /// (foliage, grass, water) safe to clump into bold colour blocks. Carved
    /// to ~0 along semantic boundaries by the map provider so outer
    /// silhouettes stay razor sharp while interiors clump.
    pub flatten_map: Option<Grid<f32>>,
}

impl ExternalMaps {
    /// Validate that any present map is at least 1×1, internally consistent
    /// (`data.len() == width * height` for its *own* dims), and contains only
    /// finite values in `[0.0, 1.0]`. The map's resolution is **not** checked
    /// against `w`×`h` — external maps may be arbitrary resolution and are
    /// resampled to the working resolution inside [`crate::convert`]; the
    /// parameters are retained so callers keep passing the image dims for
    /// context/diagnostics. Returns [`KansoError::DimensionMismatch`] on
    /// shape problems and [`KansoError::InvalidConfig`] on non-finite or
    /// out-of-range values (NaN/inf would silently poison every downstream
    /// weighted sum, and values outside `[0.0, 1.0]` violate the
    /// normalized-map contract that pipeline stages rely on).
    pub fn validate_against(&self, _w: u32, _h: u32) -> Result<(), KansoError> {
        Self::validate_one("edge_map", &self.edge_map)?;
        Self::validate_one("importance_map", &self.importance_map)?;
        Self::validate_one("flatten_map", &self.flatten_map)?;
        Ok(())
    }

    fn validate_one(name: &str, map: &Option<Grid<f32>>) -> Result<(), KansoError> {
        if let Some(grid) = map {
            if grid.width == 0 || grid.height == 0 {
                return Err(KansoError::DimensionMismatch(format!(
                    "{name} is {}x{}, expected at least 1x1",
                    grid.width, grid.height
                )));
            }
            // Guard the internal invariant in case a caller hand-built a
            // Grid with a short buffer (fields are public).
            let expected = (grid.width as usize).saturating_mul(grid.height as usize);
            if grid.data.len() != expected {
                return Err(KansoError::DimensionMismatch(format!(
                    "{name} has {} elements, expected {expected} for {}x{}",
                    grid.data.len(),
                    grid.width,
                    grid.height
                )));
            }
            if let Some(pos) = grid.data.iter().position(|v| !v.is_finite()) {
                return Err(KansoError::InvalidConfig(format!(
                    "{name}[{pos}] is not finite ({})",
                    grid.data[pos]
                )));
            }
            if let Some(pos) = grid.data.iter().position(|v| !(0.0..=1.0).contains(v)) {
                return Err(KansoError::InvalidConfig(format!(
                    "{name}[{pos}] is outside [0.0, 1.0] ({})",
                    grid.data[pos]
                )));
            }
        }
        Ok(())
    }
}

/// Per-stage intermediate buffers, populated only when
/// `PipelineConfig::debug` is true. Lets the bench/web inspector show the
/// flattened image, edge/importance maps and protection mask at each stage.
#[derive(Clone, Debug)]
pub struct DebugArtifacts {
    /// Stage 1 output: edge-preserving flattened RGBA at working resolution.
    pub flattened_rgba: Grid<Srgb8>,
    /// Stage 2 edge-strength map at working resolution.
    pub edge_map: Grid<f32>,
    /// Stage 2 importance map at working resolution.
    pub importance_map: Grid<f32>,
    /// Stage 6 protection mask (target resolution; `true` = locked pixel).
    pub protection_mask: Grid<bool>,
    /// Target-resolution RGBA just before Stage 5 refinement.
    pub pre_refine_rgba: Grid<Srgb8>,
    /// Target-resolution RGBA just before Stage 6 cleanup.
    pub pre_cleanup_rgba: Grid<Srgb8>,
    /// Synthesised palette (Stage 4).
    pub palette: Vec<Srgb8>,
}

impl DebugArtifacts {
    /// Empty artifacts at `w`×`h`: transparent pixels, zero maps, all-false
    /// protection mask, empty palette. Shape-correct placeholder so callers
    /// can allocate once and fill stage by stage.
    ///
    /// Returns [`KansoError::DimensionMismatch`] (via [`Grid::new`]) for
    /// shapes too large to allocate, e.g. `u32::MAX` × `u32::MAX`.
    pub fn empty(w: u32, h: u32) -> Result<DebugArtifacts, KansoError> {
        Ok(DebugArtifacts {
            flattened_rgba: Grid::new(w, h, Srgb8::TRANSPARENT)?,
            edge_map: Grid::new(w, h, 0.0)?,
            importance_map: Grid::new(w, h, 0.0)?,
            protection_mask: Grid::new(w, h, false)?,
            pre_refine_rgba: Grid::new(w, h, Srgb8::TRANSPARENT)?,
            pre_cleanup_rgba: Grid::new(w, h, Srgb8::TRANSPARENT)?,
            palette: Vec::new(),
        })
    }
}

/// Result of a successful conversion: final pixel-art grid, its palette,
/// and (only when `debug: true`) the stage artifacts.
#[derive(Clone, Debug)]
pub struct ConvertResult {
    /// Final target-resolution RGBA pixel art.
    pub pixels: Grid<Srgb8>,
    /// Palette the pixels were snapped to (order is deterministic).
    pub palette: Vec<Srgb8>,
    /// Stage intermediates; `Some` iff `PipelineConfig::debug` was true.
    pub debug: Option<Box<DebugArtifacts>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_vec_mismatch_errors_without_panic() {
        let err = Grid::<u8>::from_vec(2, 2, vec![1, 2, 3]);
        assert!(matches!(err, Err(KansoError::DimensionMismatch(_))));
        let msg = err.unwrap_err().to_string();
        assert!(msg.contains("expected 4") && msg.contains("got 3"), "{msg}");
        assert!(Grid::<u8>::from_vec(2, 2, vec![1, 2, 3, 4]).is_ok());
        assert!(Grid::<u8>::from_vec(0, 0, vec![]).is_ok());
    }

    #[test]
    fn get_oob_is_none() {
        let mut g = Grid::new(3, 2, 7u8).expect("test grid");
        assert_eq!(g.get(0, 0), Some(&7));
        assert_eq!(g.get(2, 1), Some(&7));
        assert_eq!(g.get(3, 0), None);
        assert_eq!(g.get(0, 2), None);
        assert_eq!(g.get(u32::MAX, u32::MAX), None);
        assert_eq!(g.get_mut(3, 0), None);
        if let Some(v) = g.get_mut(1, 1) {
            *v = 9;
        }
        assert_eq!(g.get(1, 1), Some(&9));
        assert_eq!(g.index(3, 0), None);
        assert_eq!(g.index(0, 2), None);
    }

    #[test]
    fn idx_math_on_3x2() {
        let g = Grid::new(3, 2, 0u8).expect("test grid");
        assert_eq!(g.idx(0, 0), 0);
        assert_eq!(g.idx(1, 0), 1);
        assert_eq!(g.idx(2, 0), 2);
        assert_eq!(g.idx(0, 1), 3);
        assert_eq!(g.idx(2, 1), 5);
        assert_eq!(g.index(2, 1), Some(5));
    }

    #[test]
    fn map_correctness() {
        let g = Grid::from_vec(2, 2, vec![1u8, 2, 3, 4]).unwrap();
        let doubled = g.map(|v| v * 2);
        assert_eq!(doubled.width, 2);
        assert_eq!(doubled.height, 2);
        assert_eq!(doubled.data, vec![2, 4, 6, 8]);
        // Original untouched.
        assert_eq!(g.data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn hash64_determinism() {
        let a = Grid::from_vec(
            2,
            2,
            vec![
                Srgb8::rgb(1, 2, 3),
                Srgb8::BLACK,
                Srgb8::WHITE,
                Srgb8::TRANSPARENT,
            ],
        )
        .unwrap();
        let b = a.clone();
        assert_eq!(a.hash64(), b.hash64(), "same grid, same hash");
        let mut c = a.clone();
        c.data[0] = Srgb8::rgb(9, 2, 3);
        assert_ne!(a.hash64(), c.hash64(), "different pixel, different hash");
        // 1x1 grids hash stably and distinguish their single pixel.
        let one_black = Grid::new(1, 1, Srgb8::BLACK).expect("test grid");
        let one_white = Grid::new(1, 1, Srgb8::WHITE).expect("test grid");
        assert_eq!(
            one_black.hash64(),
            Grid::new(1, 1, Srgb8::BLACK).expect("test grid").hash64()
        );
        assert_ne!(one_black.hash64(), one_white.hash64());
        // Shape participates: same bytes, different shape -> different hash.
        let flat = Grid::from_vec(4, 1, a.data.clone()).unwrap();
        assert_ne!(flat.hash64(), a.hash64());
        // f32 / bool / u8 grids also hash.
        let _ = Grid::new(2, 1, 0.5f32).expect("test grid").hash64();
        let _ = Grid::new(2, 1, true).expect("test grid").hash64();
        let _ = Grid::new(2, 1, 3u8).expect("test grid").hash64();
    }

    #[test]
    fn splitmix64_is_pure_and_injective_on_samples() {
        assert_eq!(splitmix64(42), splitmix64(42));
        assert_ne!(splitmix64(42), splitmix64(43));
        assert_ne!(splitmix64(0), 0);
    }

    #[test]
    fn fill_overwrites_all() {
        let mut g = Grid::new(2, 2, 1u8).expect("test grid");
        g.fill(5);
        assert_eq!(g.data, vec![5, 5, 5, 5]);
    }

    #[test]
    fn new_allocates_exact_len() {
        let g = Grid::new(3, 4, 0u8).expect("test grid");
        assert_eq!(g.data.len(), 12);
        let empty = Grid::new(0, 5, 0u8).expect("test grid");
        assert_eq!(empty.data.len(), 0);
        assert_eq!(empty.get(0, 0), None);
    }

    #[test]
    fn new_overflow_dim_errors_without_panic() {
        // u32::MAX x u32::MAX overflowed usize on 32-bit targets and made
        // `vec![fill; saturating_len]` abort with capacity-overflow.
        let err = Grid::<u8>::new(u32::MAX, u32::MAX, 0);
        assert!(
            matches!(err, Err(KansoError::DimensionMismatch(_))),
            "{err:?}"
        );
        // On 64-bit the product fits usize but exceeds the isize byte cap
        // for wider elements: still a clean error, never an allocation.
        let err = Grid::<u128>::new(u32::MAX, u32::MAX, 0);
        assert!(
            matches!(err, Err(KansoError::DimensionMismatch(_))),
            "{err:?}"
        );
        assert!(matches!(
            DebugArtifacts::empty(u32::MAX, u32::MAX),
            Err(KansoError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn validate_against_rejects_bad_maps_but_accepts_any_resolution() {
        let none = ExternalMaps::default();
        assert!(none.validate_against(4, 4).is_ok());

        // Arbitrary resolution is accepted (Milestone 5): a 128x128 semantic
        // map against a 512x512 image validates; core resamples it later.
        let small = ExternalMaps {
            edge_map: Some(Grid::new(2, 2, 0.5).expect("test grid")),
            importance_map: None,
            flatten_map: Some(Grid::new(128, 128, 0.85).expect("test grid")),
        };
        assert!(small.validate_against(512, 512).is_ok());

        // Zero-sized map (hand-built Grid literal) is still a shape error.
        let zero = ExternalMaps {
            edge_map: Some(Grid {
                width: 0,
                height: 4,
                data: Vec::new(),
            }),
            importance_map: None,
            flatten_map: None,
        };
        assert!(matches!(
            zero.validate_against(4, 4),
            Err(KansoError::DimensionMismatch(_))
        ));

        // Hand-built grid whose buffer disagrees with its own dims.
        let short = ExternalMaps {
            edge_map: Some(Grid {
                width: 4,
                height: 4,
                data: vec![0.5; 7],
            }),
            importance_map: None,
            flatten_map: None,
        };
        assert!(matches!(
            short.validate_against(4, 4),
            Err(KansoError::DimensionMismatch(_))
        ));

        let mut nan_data = vec![0.5f32; 16];
        nan_data[7] = f32::NAN;
        let nan_map = ExternalMaps {
            edge_map: None,
            importance_map: Some(Grid::from_vec(4, 4, nan_data).unwrap()),
            flatten_map: None,
        };
        assert!(nan_map.validate_against(4, 4).is_err());

        let inf_map = ExternalMaps {
            edge_map: Some(Grid::new(4, 4, f32::INFINITY).expect("test grid")),
            importance_map: None,
            flatten_map: None,
        };
        assert!(inf_map.validate_against(4, 4).is_err());

        let good = ExternalMaps {
            edge_map: Some(Grid::new(4, 4, 0.25).expect("test grid")),
            importance_map: Some(Grid::new(4, 4, 1.0).expect("test grid")),
            flatten_map: Some(Grid::new(3, 5, 0.0).expect("test grid")),
        };
        assert!(good.validate_against(4, 4).is_ok());

        // Finite but outside the normalized [0.0, 1.0] map contract.
        for bad_value in [-0.25f32, 1.5] {
            let mut bad_data = vec![0.5f32; 16];
            bad_data[3] = bad_value;
            let out_of_range = ExternalMaps {
                edge_map: None,
                importance_map: Some(Grid::from_vec(4, 4, bad_data).unwrap()),
                flatten_map: None,
            };
            let err = out_of_range.validate_against(4, 4).unwrap_err();
            assert!(
                matches!(err, KansoError::InvalidConfig(_)),
                "{bad_value}: {err:?}"
            );
            assert!(
                err.to_string().contains("importance_map[3]"),
                "{bad_value}: {err}"
            );
        }
        // Boundary values 0.0 and 1.0 remain valid.
        let bounds = ExternalMaps {
            edge_map: Some(Grid::new(4, 4, 0.0).expect("test grid")),
            importance_map: Some(Grid::new(4, 4, 1.0).expect("test grid")),
            flatten_map: None,
        };
        assert!(bounds.validate_against(4, 4).is_ok());
    }

    #[test]
    fn debug_artifacts_empty_shapes() {
        let d = DebugArtifacts::empty(3, 2).expect("test artifacts");
        assert_eq!(d.flattened_rgba.data.len(), 6);
        assert_eq!(d.flattened_rgba.data[0], Srgb8::TRANSPARENT);
        assert_eq!(d.edge_map.data, vec![0.0; 6]);
        assert_eq!(d.importance_map.data, vec![0.0; 6]);
        assert_eq!(d.protection_mask.data, vec![false; 6]);
        assert_eq!(d.pre_refine_rgba.width, 3);
        assert_eq!(d.pre_cleanup_rgba.height, 2);
        assert!(d.palette.is_empty());
    }
}
