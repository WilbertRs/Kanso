//! Kanso core: deterministic, semantics-aware image-to-pixel-art conversion.
//!
//! Milestone 0 scope: colour math ([`color`]), grid/config/error types
//! ([`types`], [`config`], [`error`]) and the [`convert`] entry point, which
//! currently validates its inputs and returns [`KansoError::NotImplemented`].
//! Stages 1-6 of ARCHITECTURE.md land in Milestones 2-3.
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

pub mod color;
pub mod config;
pub mod error;
pub mod types;

pub use color::{LinearRgb, Oklab, Oklch, Srgb8, JND_OKLAB};
pub use config::{PipelineConfig, Profile};
pub use error::KansoError;
pub use types::{ConvertResult, DebugArtifacts, ExternalMaps, Grid};

/// Crate version (from `Cargo.toml`), for CLI/WASM banners and bench reports.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Convert an input image to pixel art under `config`, with optional
/// externally supplied maps (e.g. ONNX edge/importance outputs).
///
/// Milestone 0 behaviour: validates `config`, the input grid and `maps`,
/// then returns [`KansoError::NotImplemented`]. Stages 1-6 (flattening,
/// structure/importance mapping, non-average seeding, palette synthesis,
/// joint refinement, mask-protected cleanup) land in Milestones 2-3 behind
/// this same signature, so CLIs/WASM callers written against it keep working.
///
/// # Errors
/// * [`KansoError::InvalidConfig`] — `config.validate()` failed.
/// * [`KansoError::InvalidImageData`] — empty input or `data.len()` does not
///   match `width * height` (fields are public, so a hand-built inconsistent
///   grid is possible).
/// * [`KansoError::DimensionMismatch`] / [`KansoError::InvalidConfig`] —
///   external maps have wrong dimensions or non-finite values.
/// * [`KansoError::NotImplemented`] — inputs are valid; pipeline not yet built.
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

    Err(KansoError::NotImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_input() -> Grid<Srgb8> {
        Grid::new(4, 4, Srgb8::rgb(120, 80, 200)).expect("grid dims validated")
    }

    #[test]
    fn valid_tiny_grid_is_not_implemented() {
        let result = convert(
            &tiny_input(),
            &PipelineConfig::default(),
            &ExternalMaps::default(),
        );
        assert!(matches!(result, Err(KansoError::NotImplemented)));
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
        let maps = ExternalMaps {
            edge_map: Some(Grid::new(2, 2, 0.5).expect("grid dims validated")),
            importance_map: None,
        };
        assert!(matches!(
            convert(&tiny_input(), &PipelineConfig::default(), &maps),
            Err(KansoError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn version_is_crate_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!VERSION.is_empty());
    }
}
