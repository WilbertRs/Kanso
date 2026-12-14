//! Kanso core: deterministic, semantics-aware image-to-pixel-art conversion.
//!
//! Milestone 2 scope: colour math ([`color`]), grid/config/error types
//! ([`types`], [`config`], [`error`]), the Stage 0–4 pure-math pipeline
//! ([`preprocess`], [`analysis`], [`sampling`], [`palette`]) behind the
//! [`convert`] entry point. Stages 5–6 (joint refinement, mask-protected
//! cleanup) land in Milestone 3 behind this same signature.
//!
//! Invariants enforced here (CLAUDE.md):
//! * all colour math in Linear/Oklab/Oklch, never sRGB ([`color`]);
//! * 100% deterministic output — no unordered iteration, seeded mixing only
//!   ([`types::splitmix64`]);
//! * zero panics on user input — everything fallible returns
//!   `Result<_, KansoError>`.
//!
//! This crate has zero dependencies and no filesystem/network/ONNX access,
//! so it compiles cleanly to `wasm32-unknown-unknown`.

pub mod analysis;
pub mod cleanup;
pub mod color;
pub mod config;
pub mod dither;
pub mod error;
pub mod palette;
pub mod palettes;
pub mod preprocess;
pub mod refine;
pub mod resize;
pub mod sampling;
pub mod types;

pub use color::{LinearRgb, Oklab, Oklch, Srgb8, JND_OKLAB};
pub use config::{DitherMode, PaletteMode, PalettePreset, PipelineConfig, Profile};
pub use error::KansoError;
pub use types::{ConvertResult, DebugArtifacts, ExternalMaps, Grid};

/// Crate version (from `Cargo.toml`), for CLI/WASM banners and bench reports.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Convert an input image to pixel art under `config`, with optional
/// externally supplied maps (e.g. ONNX edge/importance outputs).
///
/// Milestone 2 behaviour: runs Stages 0–4 (pre-scale guard, Kuwahara
/// flattening, XDoG/polarity/importance analysis, non-average medoid
/// seeding, Wu palette synthesis + nearest-palette mapping). Stage 5
/// joint refinement and Stage 6 cleanup land in Milestone 3 behind this
/// same signature; until then `pre_refine_rgba`/`pre_cleanup_rgba` debug
/// buffers both hold the Stage 4 result.
///
/// # Errors
/// * [`KansoError::InvalidConfig`] — `config.validate()` failed.
/// * [`KansoError::InvalidImageData`] — empty input or `data.len()` does not
///   match `width * height`.
/// * [`KansoError::DimensionMismatch`] / [`KansoError::InvalidConfig`] —
///   external maps are internally inconsistent (zero-sized or short buffer),
///   non-finite, or outside `[0.0, 1.0]`. Map *resolution* is free: any
///   ≥1×1 map is bilinearly resampled to the working resolution (Milestone 5).
pub fn convert(
    input: &Grid<Srgb8>,
    config: &PipelineConfig,
    maps: &ExternalMaps,
) -> Result<ConvertResult, KansoError> {
    config.validate()?;

    if input.width == 0 || input.height == 0 {
        return Err(KansoError::InvalidImageData(format!(
            "input image is empty ({}x{})",
            input.width, input.height
        )));
    }
    let expected = (input.width as usize).saturating_mul(input.height as usize);
    if input.data.len() != expected {
        return Err(KansoError::InvalidImageData(format!(
            "input data has {} pixels, expected {expected} for {}x{}",
            input.data.len(),
            input.width,
            input.height
        )));
    }

    maps.validate_against(input.width, input.height)?;

    // Stage 0: cap working resolution (Linear-RGB alpha-weighted).
    // Adaptive tightening (Milestone 3 runtime): keeping more than ~4×
    // the target resolution through Stages 1–2 buys nothing measurable
    // (flattening/edge detection are consumed at cell granularity) but
    // costs quadratically. Only inputs above 512px are tightened, so
    // the 512² Convert-Bench fixtures run at full working resolution.
    let (tw0, th0) = sampling::resolve_target_dims(input.width, input.height, config);
    let input_long = input.width.max(input.height);
    let target_long = tw0.max(th0);
    let effective_cap = if input_long > 512 {
        config.max_working_long_edge.min((4 * target_long).max(384))
    } else {
        config.max_working_long_edge
    };
    let work = preprocess::working_image(input, effective_cap)?;

    // Target geometry + stride (working -> target downscale ratio).
    let (tw, th) = sampling::resolve_target_dims(work.width, work.height, config);
    let stride = ((work.width as f32 / tw.max(1) as f32)
        .max(work.height as f32 / th.max(1) as f32))
    .max(1.0);

    // Stage 1: normalise to Oklab, summed-area Kuwahara flattening.
    // r_eff scale: stride 8 (512->64 fixtures) reproduces the profile
    // radius; larger downscales flatten proportionally more, capped at
    // r=5 (was 12): the centre-weighted output loop costs (r+1)² taps,
    // and beyond r=5 the marginal flattening is invisible at target
    // resolution while the quadratic tap growth dominated the 1024²
    // runtime (Milestone 3 profiling).
    //
    // Milestone 5: external maps are resampled to working resolution ONCE
    // here (any input resolution ≥1×1 accepted, bilinear on metadata only)
    // so Stage 1 can consume flatten/edge guidance via the per-pixel
    // effective suppress grid. When texture_suppress == 0 and no maps are
    // present, suppress is None and Stage 1 runs the pre-M5 path
    // bit-for-bit.
    let edge_work = resize::resize_map_to(&maps.edge_map, work.width, work.height);
    let imp_work = resize::resize_map_to(&maps.importance_map, work.width, work.height);
    let flatten_work = resize::resize_map_to(&maps.flatten_map, work.width, work.height);
    let suppress = preprocess::effective_suppress(
        config.texture_suppress,
        flatten_work.as_ref(),
        edge_work.as_ref(),
        work.width,
        work.height,
    );

    let (lab_raw, alpha) = preprocess::to_oklab_and_alpha(&work);
    let r_eff = if config.kuwahara_radius == 0 {
        0
    } else {
        let scaled = (config.kuwahara_radius as f32 * (stride / 8.0).max(1.0)).round() as u32;
        scaled.clamp(1, 5)
    };
    let lab_flat = preprocess::kuwahara(&lab_raw, &alpha, r_eff, suppress.as_ref());
    // Stage 1b (Milestone 5): edge-aware bilateral relax on high-suppress
    // pixels clumps foliage speckle into 2–3 tone clusters. Explicit
    // radius 0 is a user crispness opt-out and wins over the relax pass.
    let lab = if config.kuwahara_radius > 0 {
        match suppress.as_ref() {
            Some(s) => preprocess::texture_relax(&lab_flat, &alpha, s),
            None => lab_flat,
        }
    } else {
        lab_flat
    };

    // Stage 2: XDoG + polarity + importance with the Milestone 5 clutter
    // gate, then blend the (already working-resolution) external maps.
    let mut analysis = analysis::analyze_textured(
        &lab,
        &alpha,
        stride,
        config.texture_suppress,
        flatten_work.as_ref(),
    );
    analysis::blend_external(
        &mut analysis,
        edge_work.as_ref(),
        imp_work.as_ref(),
        flatten_work.as_ref(),
    );

    // Stage 3: polarity-aware non-average medoid seeding.
    let seeds = sampling::seed_cells(
        &lab,
        &alpha,
        &analysis.edge_map,
        &analysis.polarity_map,
        &analysis.dog_response,
        &analysis.importance_map,
        tw,
        th,
        stride,
        config,
    )?;

    // Stage 4: palette synthesis (or bypass) + nearest-palette mapping.
    let palette =
        palette::synthesize_palette(&lab, &alpha, &analysis.importance_map, &seeds, config)?;
    let stage4 = palette::map_seeds(&seeds, &palette, config.alpha_strict);

    // Stage 5: joint palette-structure refinement (red-black sweeps).
    let refined = refine::refine(&seeds, &palette, &stage4, config);

    // Stage 6: protection mask + topology cleanup, then edge-gated
    // Bayer dithering (6e, no-op unless profile enables it).
    let protection_mask = cleanup::build_protection_mask(&refined, &seeds, config);
    let mut pixels = cleanup::cleanup(&refined, &seeds, &palette, &protection_mask, config);
    dither::apply_dither(&mut pixels, &seeds, &palette, &protection_mask, config);

    // Debug artifacts: zero overhead when disabled (no extra clones).
    let debug = if config.debug {
        let flattened_rgba = Grid {
            width: work.width,
            height: work.height,
            data: lab
                .data
                .iter()
                .zip(alpha.data.iter())
                .map(|(c, a)| c.to_srgb8((a.clamp(0.0, 1.0) * 255.0).round() as u8))
                .collect(),
        };
        // pre_refine = Stage 4 output (before Stage 5); pre_cleanup =
        // Stage 5 output (before Stage 6); protection_mask from Stage 6.
        Some(Box::new(DebugArtifacts {
            flattened_rgba,
            edge_map: analysis.edge_map,
            importance_map: analysis.importance_map,
            protection_mask,
            pre_refine_rgba: stage4.clone(),
            pre_cleanup_rgba: refined.clone(),
            palette: palette.clone(),
        }))
    } else {
        None
    };

    Ok(ConvertResult {
        pixels,
        palette,
        debug,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_input() -> Grid<Srgb8> {
        Grid::new(4, 4, Srgb8::rgb(120, 80, 200)).expect("grid dims validated")
    }

    #[test]
    fn valid_tiny_grid_converts() {
        let cfg = PipelineConfig {
            target_width: Some(4),
            target_height: Some(4),
            ..PipelineConfig::default()
        };
        let result =
            convert(&tiny_input(), &cfg, &ExternalMaps::default()).expect("4x4 must convert");
        assert_eq!((result.pixels.width, result.pixels.height), (4, 4));
        assert!(result.debug.is_none(), "debug off by default");
        // Solid colour -> single-colour palette, exact pixels.
        assert_eq!(result.palette.len(), 1);
        assert!(result
            .pixels
            .data
            .iter()
            .all(|p| *p == Srgb8::rgb(120, 80, 200)));
    }

    #[test]
    fn determinism_bit_identical_repeated_runs() {
        // Synthetic half/half image with a bright eye: convert twice,
        // require bit-identical pixels + palette (hash64 equality).
        let mut img = Grid::new(64, 64, Srgb8::rgb(180, 60, 60)).expect("grid");
        for y in 0..64 {
            for x in 32..64 {
                let i = img.idx(x, y);
                img.data[i] = Srgb8::rgb(40, 60, 200);
            }
        }
        for &(x, y) in &[(30u32, 30u32), (31, 30), (30, 31), (31, 31)] {
            let i = img.idx(x, y);
            img.data[i] = Srgb8::WHITE;
        }
        let cfg = PipelineConfig {
            target_width: Some(16),
            target_height: Some(16),
            palette_size: 16,
            ..PipelineConfig::default()
        };
        let a = convert(&img, &cfg, &ExternalMaps::default()).expect("run A");
        let b = convert(&img, &cfg, &ExternalMaps::default()).expect("run B");
        assert_eq!(
            a.pixels.hash64(),
            b.pixels.hash64(),
            "pixels must be bit-identical"
        );
        assert_eq!(a.palette, b.palette, "palette must be identical");
    }

    #[test]
    fn debug_artifacts_shapes_and_placeholders() {
        let cfg = PipelineConfig {
            target_width: Some(8),
            target_height: Some(8),
            debug: true,
            ..PipelineConfig::default()
        };
        let img = Grid::new(32, 32, Srgb8::rgb(90, 140, 40)).expect("grid");
        let result = convert(&img, &cfg, &ExternalMaps::default()).expect("convert");
        let d = result.debug.expect("debug on");
        // Working-res buffers at input size (no Stage 0 downscale here).
        assert_eq!((d.flattened_rgba.width, d.flattened_rgba.height), (32, 32));
        assert_eq!((d.edge_map.width, d.edge_map.height), (32, 32));
        assert_eq!((d.importance_map.width, d.importance_map.height), (32, 32));
        // Target-res buffers at 8x8.
        assert_eq!((d.pre_refine_rgba.width, d.pre_refine_rgba.height), (8, 8));
        assert_eq!(
            (d.pre_cleanup_rgba.width, d.pre_cleanup_rgba.height),
            (8, 8)
        );
        assert_eq!((d.protection_mask.width, d.protection_mask.height), (8, 8));
        assert!(
            d.protection_mask.data.iter().all(|v| !v),
            "M2 placeholder mask"
        );
        assert_eq!(d.pre_refine_rgba.data, result.pixels.data);
        assert_eq!(d.pre_cleanup_rgba.data, result.pixels.data);
        assert_eq!(d.palette, result.palette);
    }

    #[test]
    fn transparent_and_grayscale_inputs_convert() {
        let cfg = PipelineConfig {
            target_width: Some(4),
            target_height: Some(4),
            ..PipelineConfig::default()
        };
        // Fully transparent: converts, empty palette, transparent output.
        let clear = Grid::new(16, 16, Srgb8::TRANSPARENT).expect("grid");
        let r = convert(&clear, &cfg, &ExternalMaps::default()).expect("transparent ok");
        assert!(r.palette.is_empty());
        assert!(r.pixels.data.iter().all(|p| *p == Srgb8::TRANSPARENT));
        // Grayscale ramp: converts with a grayscale-ish small palette.
        let mut gray = Grid::new(16, 16, Srgb8::BLACK).expect("grid");
        for y in 0..16 {
            for x in 0..16 {
                let v = (x * 16) as u8;
                let i = gray.idx(x, y);
                gray.data[i] = Srgb8::rgb(v, v, v);
            }
        }
        let r2 = convert(&gray, &cfg, &ExternalMaps::default()).expect("grayscale ok");
        assert!(!r2.palette.is_empty() && r2.palette.len() <= 32);
    }

    #[test]
    fn external_maps_plumb_through_at_any_resolution() {
        let img = Grid::new(16, 16, Srgb8::rgb(200, 40, 40)).expect("grid");
        let cfg = PipelineConfig {
            target_width: Some(8),
            target_height: Some(8),
            debug: true,
            ..PipelineConfig::default()
        };
        // Maps at 4x4 against a 16x16 image: accepted and bilinearly
        // resampled to working resolution (Milestone 5).
        let maps = ExternalMaps {
            edge_map: Some(Grid::new(4, 4, 0.9f32).expect("grid")),
            importance_map: Some(Grid::new(4, 4, 0.2f32).expect("grid")),
            flatten_map: Some(Grid::new(2, 2, 0.1f32).expect("grid")),
        };
        let r = convert(&img, &cfg, &maps).expect("with maps ok");
        let d = r.debug.expect("debug on");
        // Blended edge: flatten is Some, so the spatially-varying floor
        // branch applies: max(0.9, clutter_gated_xdog·(1−0.85·0.1)) = 0.9
        // everywhere on this flat image (xdog = 0).
        assert!(d.edge_map.data.iter().all(|v| (*v - 0.9).abs() < 1e-6));
        // Smooth importance remap: 0.2 -> 0.12 + (0.2/0.3)·0.16 = 0.22667.
        assert!(d
            .importance_map
            .data
            .iter()
            .all(|v| (*v - 0.226_666_68).abs() < 1e-5));
    }

    #[test]
    fn zero_size_input_is_invalid_image_data() {
        let zero_w = Grid::new(0, 4, Srgb8::BLACK).expect("grid dims validated");
        assert!(matches!(
            convert(
                &zero_w,
                &PipelineConfig::default(),
                &ExternalMaps::default()
            ),
            Err(KansoError::InvalidImageData(_))
        ));
        let zero_h = Grid::new(4, 0, Srgb8::BLACK).expect("grid dims validated");
        assert!(matches!(
            convert(
                &zero_h,
                &PipelineConfig::default(),
                &ExternalMaps::default()
            ),
            Err(KansoError::InvalidImageData(_))
        ));
        // Public fields permit a hand-built inconsistent grid; reject it too.
        let short = Grid {
            width: 2,
            height: 2,
            data: vec![Srgb8::BLACK; 3],
        };
        assert!(matches!(
            convert(&short, &PipelineConfig::default(), &ExternalMaps::default()),
            Err(KansoError::InvalidImageData(_))
        ));
    }

    #[test]
    fn bad_config_is_invalid_config() {
        let cfg = PipelineConfig {
            palette_size: 0,
            ..PipelineConfig::default()
        };
        assert!(matches!(
            convert(&tiny_input(), &cfg, &ExternalMaps::default()),
            Err(KansoError::InvalidConfig(_))
        ));
    }

    #[test]
    fn bad_maps_are_rejected_before_not_implemented() {
        // Zero-sized map (hand-built Grid literal) is a shape error.
        let maps = ExternalMaps {
            edge_map: Some(Grid {
                width: 0,
                height: 2,
                data: Vec::new(),
            }),
            importance_map: None,
            flatten_map: None,
        };
        assert!(matches!(
            convert(&tiny_input(), &PipelineConfig::default(), &maps),
            Err(KansoError::DimensionMismatch(_))
        ));
        // NaN in any map is rejected before processing.
        let mut data = vec![0.5f32; 16];
        data[0] = f32::NAN;
        let nan_maps = ExternalMaps {
            edge_map: None,
            importance_map: None,
            flatten_map: Some(Grid::from_vec(4, 4, data).expect("grid")),
        };
        assert!(matches!(
            convert(&tiny_input(), &PipelineConfig::default(), &nan_maps),
            Err(KansoError::InvalidConfig(_))
        ));
    }

    #[test]
    fn version_is_crate_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!VERSION.is_empty());
    }
}
