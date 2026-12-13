//! Pipeline configuration: [`Profile`] presets and the full
//! [`PipelineConfig`] with validation.
//!
//! Preset numbers follow ARCHITECTURE.md section 4 ("Preset Profiles") and
//! the shared API contract. `validate` rejects anything that would make a
//! later stage ill-defined (zero/excessive palette, radius or iteration
//! counts, non-finite weights). Note the explicit `is_finite` checks:
//! comparisons like `x < 0.0` are `false` for NaN, so range checks alone
//! would silently admit NaN weights.

use crate::error::KansoError;

/// Named conversion presets. See [`PipelineConfig::from_profile`] for the
/// parameter values each preset expands to.
///
/// [`PipelineConfig::from_profile`]: PipelineConfig::from_profile
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// Default general-purpose preset: strong flattening + importance
    /// weighting, no dithering.
    #[default]
    PhotoAbstract,
    /// Flat-colour illustration/anime: crisp edges, selective outlining.
    IllustrationCrisp,
    /// Hard-limited retro palettes with ordered dithering.
    RetroConsole,
    /// Transparent sprite work: binary alpha, silhouette protection.
    SpriteSheet,
}

impl Profile {
    /// Stable kebab-case name (`photo-abstract`, `illustration-crisp`,
    /// `retro-console`, `sprite-sheet`). Used in CLI flags and manifests.
    pub fn as_str(&self) -> &str {
        match self {
            Profile::PhotoAbstract => "photo-abstract",
            Profile::IllustrationCrisp => "illustration-crisp",
            Profile::RetroConsole => "retro-console",
            Profile::SpriteSheet => "sprite-sheet",
        }
    }

    /// Parse a profile name. Accepts the [`Profile::as_str`] form and the
    /// underscore variant (`photo_abstract`, ...) so CLI/env spellings both
    /// work. Matching is exact (no case folding, no trimming) to keep the
    /// accepted grammar obvious; anything else is an
    /// [`KansoError::InvalidConfig`].
    pub fn parse(s: &str) -> Result<Profile, KansoError> {
        match s {
            "photo-abstract" | "photo_abstract" => Ok(Profile::PhotoAbstract),
            "illustration-crisp" | "illustration_crisp" => Ok(Profile::IllustrationCrisp),
            "retro-console" | "retro_console" => Ok(Profile::RetroConsole),
            "sprite-sheet" | "sprite_sheet" => Ok(Profile::SpriteSheet),
            other => Err(KansoError::InvalidConfig(format!(
                "unknown profile \"{other}\" (expected photo-abstract, \
                 illustration-crisp, retro-console or sprite-sheet)"
            ))),
        }
    }
}

/// Complete, serialisable-by-hand pipeline configuration.
///
/// `target_width`/`target_height` of `None` mean "derive from the other
/// axis / input aspect" in later milestones; `Some(0)` is invalid.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineConfig {
    /// Requested output width in pixels.
    pub target_width: Option<u32>,
    /// Requested output height in pixels.
    pub target_height: Option<u32>,
    /// Maximum palette colours (`1..=256`).
    pub palette_size: u32,
    /// Which preset the remaining fields were/are derived from.
    pub profile: Profile,
    /// Emit `DebugArtifacts` stage buffers when true (small overhead);
    /// `false` skips them entirely.
    pub debug: bool,
    /// Enable edge-gated Bayer dithering (Stage 6e).
    pub dither: bool,
    /// Binary alpha handling: threshold alpha instead of blending.
    pub alpha_strict: bool,
    /// Kuwahara flattening radius in Stage 1 (`0..=16`; 0/1 ≈ near-crisp).
    pub kuwahara_radius: u32,
    /// Weight of the importance map in palette synthesis weights
    /// (`w = 1 + α·importance`); finite, `>= 0`.
    pub importance_weight: f32,
    /// Perceptual palette-merge threshold in Oklab ΔE units
    /// (`0.0..=0.5`; compare `JND_OKLAB = 0.02`, so `0.035` ≈ 1.75 JND).
    pub palette_merge_tau: f32,
    /// Joint palette-structure refinement passes (`0..=16`).
    pub refine_iterations: u32,
    /// Enable anti-jaggy 1px line thinning (Stage 6c).
    pub anti_jaggies: bool,
    /// Enable selective outlining (Stage 6d).
    pub sel_out: bool,
}

impl Default for PipelineConfig {
    /// The default config *is* the `PhotoAbstract` preset.
    fn default() -> Self {
        PipelineConfig::from_profile(Profile::PhotoAbstract)
    }
}

impl PipelineConfig {
    /// Expand a [`Profile`] into a full config. These values are the
    /// ARCHITECTURE.md section-4 presets, fixed by the shared contract:
    ///
    /// | profile | pal | kuw | imp | ref | dith | alpha | aj | sel | tau |
    /// |---|---|---|---|---|---|---|---|---|---|---|
    /// | photo-abstract | 32 | 3 | 3.5 | 3 | off | off | on | off | 0.035 |
    /// | illustration-crisp | 24 | 1 | 3.0 | 3 | off | off | on | on | 0.035 |
    /// | retro-console | 16 | 1 | 2.0 | 2 | on | off | on | off | 0.02 |
    /// | sprite-sheet | 16 | 1 | 3.0 | 3 | off | on | on | on | 0.035 |
    ///
    /// Rationale in brief: photo inputs need radius-3 flattening and the
    /// strongest importance pull (`3.5`) so faces survive a 32-colour
    /// palette; illustration already has flat fills so radius `1` keeps
    /// line art untouched; retro combines the tightest merge tau with
    /// Bayer dithering to fake gradients in 16 colours; sprites need
    /// strict binary alpha and sel-out for readable silhouettes.
    /// All presets leave target dimensions unset (`None`) and `debug` off.
    pub fn from_profile(profile: Profile) -> Self {
        #[allow(clippy::type_complexity)]
        let (
            palette_size,
            kuwahara_radius,
            importance_weight,
            refine_iterations,
            dither,
            alpha_strict,
            sel_out,
            palette_merge_tau,
        ) = match profile {
            Profile::PhotoAbstract => (32, 3, 3.5, 3, false, false, false, 0.035),
            Profile::IllustrationCrisp => (24, 1, 3.0, 3, false, false, true, 0.035),
            Profile::RetroConsole => (16, 1, 2.0, 2, true, false, false, 0.02),
            Profile::SpriteSheet => (16, 1, 3.0, 3, false, true, true, 0.035),
        };
        PipelineConfig {
            target_width: None,
            target_height: None,
            palette_size,
            profile,
            debug: false,
            dither,
            alpha_strict,
            kuwahara_radius,
            importance_weight,
            palette_merge_tau,
            refine_iterations,
            anti_jaggies: true,
            sel_out,
        }
    }

    /// Validate every field. Any violation yields
    /// [`KansoError::InvalidConfig`] naming the field. `convert` calls this
    /// before touching the image, so a bad config can never reach a stage.
    pub fn validate(&self) -> Result<(), KansoError> {
        // Palette upper bound 256: beyond that the palette stops being a
        // meaningful constraint (and byte-indexed palettes break).
        if self.palette_size == 0 || self.palette_size > 256 {
            return Err(KansoError::InvalidConfig(format!(
                "palette_size must be in 1..=256, got {}",
                self.palette_size
            )));
        }
        if self.target_width == Some(0) {
            return Err(KansoError::InvalidConfig(
                "target_width must be positive when set".into(),
            ));
        }
        if self.target_height == Some(0) {
            return Err(KansoError::InvalidConfig(
                "target_height must be positive when set".into(),
            ));
        }
        // Radius cap 16: integral-image Kuwahara cost grows with window
        // area handling downstream; 16 already exceeds any sane flattening
        // need at ≤1024px working resolution.
        if self.kuwahara_radius > 16 {
            return Err(KansoError::InvalidConfig(format!(
                "kuwahara_radius must be <= 16, got {}",
                self.kuwahara_radius
            )));
        }
        // Iteration cap 16: red-black refinement converges in 2-3 passes;
        // the cap is a runaway guard, not a useful operating point.
        if self.refine_iterations > 16 {
            return Err(KansoError::InvalidConfig(format!(
                "refine_iterations must be <= 16, got {}",
                self.refine_iterations
            )));
        }
        // Explicit finiteness: NaN < 0.0 is false, so a range check alone
        // would admit NaN and poison weighted sums downstream.
        if !self.importance_weight.is_finite() || self.importance_weight < 0.0 {
            return Err(KansoError::InvalidConfig(format!(
                "importance_weight must be finite and >= 0.0, got {}",
                self.importance_weight
            )));
        }
        // Merge tau window: 0.5 ΔE is ~25 JNDs (already a very aggressive
        // merge); negative thresholds are meaningless.
        if !self.palette_merge_tau.is_finite() || !(0.0..=0.5).contains(&self.palette_merge_tau) {
            return Err(KansoError::InvalidConfig(format!(
                "palette_merge_tau must be finite and in 0.0..=0.5, got {}",
                self.palette_merge_tau
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::KansoError;

    #[test]
    fn default_is_photo_abstract_preset() {
        assert_eq!(
            PipelineConfig::default(),
            PipelineConfig::from_profile(Profile::PhotoAbstract)
        );
        assert_eq!(Profile::default(), Profile::PhotoAbstract);
    }

    #[test]
    fn presets_match_architecture() {
        let photo = PipelineConfig::from_profile(Profile::PhotoAbstract);
        assert_eq!(photo.profile, Profile::PhotoAbstract);
        assert_eq!(photo.palette_size, 32);
        assert_eq!(photo.kuwahara_radius, 3);
        assert_eq!(photo.importance_weight, 3.5);
        assert_eq!(photo.refine_iterations, 3);
        assert!(!photo.dither);
        assert!(!photo.alpha_strict);
        assert!(photo.anti_jaggies);
        assert!(!photo.sel_out);
        assert_eq!(photo.palette_merge_tau, 0.035);
        assert_eq!(photo.target_width, None);
        assert_eq!(photo.target_height, None);
        assert!(!photo.debug);

        let illo = PipelineConfig::from_profile(Profile::IllustrationCrisp);
        assert_eq!(illo.palette_size, 24);
        assert_eq!(illo.kuwahara_radius, 1);
        assert_eq!(illo.importance_weight, 3.0);
        assert_eq!(illo.refine_iterations, 3);
        assert!(!illo.dither && !illo.alpha_strict);
        assert!(illo.anti_jaggies && illo.sel_out);
        assert_eq!(illo.palette_merge_tau, 0.035);

        let retro = PipelineConfig::from_profile(Profile::RetroConsole);
        assert_eq!(retro.palette_size, 16);
        assert_eq!(retro.kuwahara_radius, 1);
        assert_eq!(retro.importance_weight, 2.0);
        assert_eq!(retro.refine_iterations, 2);
        assert!(retro.dither, "retro-console must dither");
        assert!(!retro.alpha_strict && !retro.sel_out);
        assert!(retro.anti_jaggies);
        assert_eq!(retro.palette_merge_tau, 0.02);

        let sprite = PipelineConfig::from_profile(Profile::SpriteSheet);
        assert_eq!(sprite.palette_size, 16);
        assert_eq!(sprite.kuwahara_radius, 1);
        assert_eq!(sprite.importance_weight, 3.0);
        assert_eq!(sprite.refine_iterations, 3);
        assert!(!sprite.dither);
        assert!(sprite.alpha_strict, "sprite-sheet must be alpha-strict");
        assert!(sprite.anti_jaggies && sprite.sel_out);
        assert_eq!(sprite.palette_merge_tau, 0.035);

        for p in [
            Profile::PhotoAbstract,
            Profile::IllustrationCrisp,
            Profile::RetroConsole,
            Profile::SpriteSheet,
        ] {
            assert!(
                PipelineConfig::from_profile(p).validate().is_ok(),
                "preset {p:?} must validate"
            );
        }
    }

    #[test]
    fn validate_rejects_each_bad_field() {
        let base = PipelineConfig::default();
        let reject = |mutate: &dyn Fn(&mut PipelineConfig)| {
            let mut c = base.clone();
            mutate(&mut c);
            assert!(matches!(c.validate(), Err(KansoError::InvalidConfig(_))));
        };
        reject(&|c| c.palette_size = 0);
        reject(&|c| c.palette_size = 257);
        reject(&|c| c.target_width = Some(0));
        reject(&|c| c.target_height = Some(0));
        reject(&|c| c.kuwahara_radius = 17);
        reject(&|c| c.refine_iterations = 17);
        reject(&|c| c.importance_weight = -0.1);
        reject(&|c| c.importance_weight = f32::NAN);
        reject(&|c| c.importance_weight = f32::INFINITY);
        reject(&|c| c.palette_merge_tau = -0.01);
        reject(&|c| c.palette_merge_tau = 0.51);
        reject(&|c| c.palette_merge_tau = f32::NAN);
        reject(&|c| c.palette_merge_tau = f32::INFINITY);

        // Boundary values that must be accepted.
        let mut edge = base.clone();
        edge.palette_size = 256;
        edge.kuwahara_radius = 16;
        edge.refine_iterations = 16;
        edge.importance_weight = 0.0;
        edge.palette_merge_tau = 0.5;
        assert!(edge.validate().is_ok());
        edge.palette_size = 1;
        edge.palette_merge_tau = 0.0;
        assert!(edge.validate().is_ok());
    }

    #[test]
    fn profile_as_str_parse_round_trip() {
        for p in [
            Profile::PhotoAbstract,
            Profile::IllustrationCrisp,
            Profile::RetroConsole,
            Profile::SpriteSheet,
        ] {
            assert_eq!(Profile::parse(p.as_str()).unwrap(), p);
            // Underscore spelling tolerated.
            let underscored = p.as_str().replace('-', "_");
            assert_eq!(Profile::parse(&underscored).unwrap(), p);
        }
        assert_eq!(Profile::PhotoAbstract.as_str(), "photo-abstract");
        assert_eq!(Profile::IllustrationCrisp.as_str(), "illustration-crisp");
        assert_eq!(Profile::RetroConsole.as_str(), "retro-console");
        assert_eq!(Profile::SpriteSheet.as_str(), "sprite-sheet");
    }

    #[test]
    fn profile_parse_unknown_is_err() {
        assert!(matches!(
            Profile::parse("sepia-dream"),
            Err(KansoError::InvalidConfig(_))
        ));
        assert!(Profile::parse("").is_err());
        // No silent case-folding or trimming tricks.
        assert!(Profile::parse("Photo-Abstract").is_err());
        assert!(Profile::parse(" photo-abstract").is_err());
    }
}
