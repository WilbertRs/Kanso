//! Pipeline configuration: [`Profile`] presets and the full
//! [`PipelineConfig`] with validation.
//!
//! Preset numbers follow ARCHITECTURE.md section 4 ("Preset Profiles") and
//! the shared API contract. `validate` rejects anything that would make a
//! later stage ill-defined (zero/excessive palette, radius or iteration
//! counts, non-finite weights). Note the explicit `is_finite` checks:
//! comparisons like `x < 0.0` are `false` for NaN, so range checks alone
//! would silently admit NaN weights.

use crate::color::Srgb8;
use crate::error::KansoError;

// ---------------------------------------------------------------------------
// Optional serde support (feature `serde`, off by default — the default
// build stays zero-dependency). JSON encoding is designed for the JS bridge:
// enums serialize as their `as_str()` strings (same spellings `parse`
// accepts), PipelineConfig fields keep their Rust names, PaletteMode is a
// tagged object, and custom palette colours are `#RRGGBB` hex strings (the
// format the web UI's paste box and Lospec exports already produce).
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
fn parse_hex_color(s: &str) -> Result<Srgb8, String> {
    let t = s.trim().strip_prefix('#').unwrap_or_else(|| s.trim());
    if t.len() != 6 {
        return Err(format!("invalid hex colour \"{s}\" (expected #RRGGBB)"));
    }
    let v = u32::from_str_radix(t, 16).map_err(|_| format!("invalid hex colour \"{s}\""))?;
    Ok(Srgb8::rgb((v >> 16) as u8, (v >> 8) as u8, v as u8))
}

#[cfg(feature = "serde")]
mod serde_impls {
    use super::*;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    macro_rules! string_enum {
        ($ty:ty, $name:literal) => {
            impl Serialize for $ty {
                fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                    ser.serialize_str(self.as_str())
                }
            }
            impl<'de> Deserialize<'de> for $ty {
                fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
                    let s = String::deserialize(de)?;
                    Self::parse(&s).map_err(serde::de::Error::custom)
                }
            }
            const _: &str = $name;
        };
    }
    string_enum!(PalettePreset, "PalettePreset");
    string_enum!(Profile, "Profile");
    string_enum!(DitherMode, "DitherMode");

    impl Serialize for PaletteMode {
        fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeMap;
            let mut m = ser.serialize_map(None)?;
            match self {
                PaletteMode::Synthesized => {
                    m.serialize_entry("mode", "synthesized")?;
                }
                PaletteMode::Preset(p) => {
                    m.serialize_entry("mode", "preset")?;
                    m.serialize_entry("preset", p.as_str())?;
                }
                PaletteMode::Custom(colors) => {
                    m.serialize_entry("mode", "custom")?;
                    let hexes: Vec<String> = colors
                        .iter()
                        .map(|c| format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b))
                        .collect();
                    m.serialize_entry("colors", &hexes)?;
                }
            }
            m.end()
        }
    }

    impl<'de> Deserialize<'de> for PaletteMode {
        fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            struct Repr {
                mode: String,
                #[serde(default)]
                preset: Option<String>,
                #[serde(default)]
                colors: Option<Vec<String>>,
            }
            let r = Repr::deserialize(de)?;
            match r.mode.as_str() {
                "synthesized" | "auto" => Ok(PaletteMode::Synthesized),
                "preset" => {
                    let name = r.preset.ok_or_else(|| {
                        serde::de::Error::custom("preset palette needs \"preset\"")
                    })?;
                    PalettePreset::parse(&name)
                        .map(PaletteMode::Preset)
                        .map_err(serde::de::Error::custom)
                }
                "custom" => {
                    let hexes = r.colors.ok_or_else(|| {
                        serde::de::Error::custom("custom palette needs \"colors\"")
                    })?;
                    let mut out = Vec::with_capacity(hexes.len());
                    for h in &hexes {
                        out.push(parse_hex_color(h).map_err(serde::de::Error::custom)?);
                    }
                    Ok(PaletteMode::Custom(out))
                }
                other => Err(serde::de::Error::custom(format!(
                    "unknown palette mode \"{other}\""
                ))),
            }
        }
    }

    impl Serialize for PipelineConfig {
        fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeMap;
            let mut m = ser.serialize_map(Some(25))?;
            m.serialize_entry("target_width", &self.target_width)?;
            m.serialize_entry("target_height", &self.target_height)?;
            m.serialize_entry("palette_size", &self.palette_size)?;
            m.serialize_entry("profile", &self.profile)?;
            m.serialize_entry("debug", &self.debug)?;
            m.serialize_entry("dither", &self.dither)?;
            m.serialize_entry("dither_strength", &self.dither_strength)?;
            m.serialize_entry("w_smooth", &self.w_smooth)?;
            m.serialize_entry("w_contour", &self.w_contour)?;
            m.serialize_entry("repair_outline_gaps", &self.repair_outline_gaps)?;
            m.serialize_entry("orphan_prune", &self.orphan_prune)?;
            m.serialize_entry("aa_snap", &self.aa_snap)?;
            m.serialize_entry("alpha_strict", &self.alpha_strict)?;
            m.serialize_entry("kuwahara_radius", &self.kuwahara_radius)?;
            m.serialize_entry("texture_suppress", &self.texture_suppress)?;
            m.serialize_entry("importance_weight", &self.importance_weight)?;
            m.serialize_entry("palette_merge_tau", &self.palette_merge_tau)?;
            m.serialize_entry("refine_iterations", &self.refine_iterations)?;
            m.serialize_entry("anti_jaggies", &self.anti_jaggies)?;
            m.serialize_entry("sel_out", &self.sel_out)?;
            m.serialize_entry("max_working_long_edge", &self.max_working_long_edge)?;
            m.serialize_entry("edge_tau", &self.edge_tau)?;
            m.serialize_entry("strong_edge_tau", &self.strong_edge_tau)?;
            m.serialize_entry("hue_shift", &self.hue_shift)?;
            m.serialize_entry("palette_mode", &self.palette_mode)?;
            m.end()
        }
    }

    impl<'de> Deserialize<'de> for PipelineConfig {
        fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            struct Repr {
                #[serde(default)]
                target_width: Option<u32>,
                #[serde(default)]
                target_height: Option<u32>,
                palette_size: u32,
                profile: Profile,
                #[serde(default)]
                debug: bool,
                #[serde(default)]
                dither: DitherMode,
                #[serde(default = "default_one")]
                dither_strength: f32,
                #[serde(default)]
                w_smooth: f32,
                #[serde(default)]
                w_contour: f32,
                #[serde(default)]
                repair_outline_gaps: bool,
                #[serde(default = "default_true")]
                orphan_prune: bool,
                #[serde(default = "default_true")]
                aa_snap: bool,
                #[serde(default)]
                alpha_strict: bool,
                kuwahara_radius: u32,
                // Milestone 5 backward compat: pre-M5 JSON has no
                // texture_suppress; defaulting to 0.0 reproduces the exact
                // pre-M5 Stage 1/2 behaviour (safeguard always on, no
                // clutter gate) rather than silently enabling clumping.
                #[serde(default)]
                texture_suppress: f32,
                importance_weight: f32,
                palette_merge_tau: f32,
                refine_iterations: u32,
                #[serde(default)]
                anti_jaggies: bool,
                #[serde(default)]
                sel_out: bool,
                #[serde(default = "default_cap")]
                max_working_long_edge: u32,
                edge_tau: f32,
                strong_edge_tau: f32,
                #[serde(default)]
                hue_shift: bool,
                #[serde(default)]
                palette_mode: PaletteMode,
            }
            fn default_one() -> f32 {
                1.0
            }
            fn default_true() -> bool {
                true
            }
            fn default_cap() -> u32 {
                1024
            }
            let r = Repr::deserialize(de)?;
            Ok(PipelineConfig {
                target_width: r.target_width,
                target_height: r.target_height,
                palette_size: r.palette_size,
                profile: r.profile,
                debug: r.debug,
                dither: r.dither,
                dither_strength: r.dither_strength,
                w_smooth: r.w_smooth,
                w_contour: r.w_contour,
                repair_outline_gaps: r.repair_outline_gaps,
                orphan_prune: r.orphan_prune,
                aa_snap: r.aa_snap,
                alpha_strict: r.alpha_strict,
                kuwahara_radius: r.kuwahara_radius,
                texture_suppress: r.texture_suppress,
                importance_weight: r.importance_weight,
                palette_merge_tau: r.palette_merge_tau,
                refine_iterations: r.refine_iterations,
                anti_jaggies: r.anti_jaggies,
                sel_out: r.sel_out,
                max_working_long_edge: r.max_working_long_edge,
                edge_tau: r.edge_tau,
                strong_edge_tau: r.strong_edge_tau,
                hue_shift: r.hue_shift,
                palette_mode: r.palette_mode,
            })
        }
    }
}

/// Named classic palettes usable as a fixed Stage 4 palette instead of
/// Wu synthesis (see [`PaletteMode::Preset`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PalettePreset {
    /// PICO-8 default palette (16 colours).
    Pico8,
    /// Game Boy palette (4 colours).
    GameBoy,
    /// Sweetie-16 palette (16 colours).
    Sweetie16,
    /// Endesga 32 palette (32 colours).
    #[default]
    Endesga32,
}

impl PalettePreset {
    /// Stable lowercase name (`pico8`, `gameboy`, `sweetie16`, `endesga32`).
    pub fn as_str(&self) -> &str {
        match self {
            PalettePreset::Pico8 => "pico8",
            PalettePreset::GameBoy => "gameboy",
            PalettePreset::Sweetie16 => "sweetie16",
            PalettePreset::Endesga32 => "endesga32",
        }
    }

    /// Parse a palette name. Accepts the [`PalettePreset::as_str`] form and
    /// hyphenated spellings (`pico-8`, `sweetie-16`, `endesga-32`,
    /// `game-boy`); matching is exact, anything else is an
    /// [`KansoError::InvalidConfig`].
    pub fn parse(s: &str) -> Result<PalettePreset, KansoError> {
        match s {
            "pico8" | "pico-8" => Ok(PalettePreset::Pico8),
            "gameboy" | "game-boy" => Ok(PalettePreset::GameBoy),
            "sweetie16" | "sweetie-16" => Ok(PalettePreset::Sweetie16),
            "endesga32" | "endesga-32" => Ok(PalettePreset::Endesga32),
            "auto" => Err(KansoError::InvalidConfig(
                "\"auto\" means synthesize a palette (PaletteMode::Synthesized), not a preset"
                    .into(),
            )),
            other => Err(KansoError::InvalidConfig(format!(
                "unknown palette \"{other}\" (expected auto, pico8, gameboy, sweetie16 or endesga32)"
            ))),
        }
    }
}

/// How Stage 4 obtains its palette.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum PaletteMode {
    /// Synthesize from the image with the importance-weighted Wu quantizer.
    #[default]
    Synthesized,
    /// Snap to a built-in classic palette ([`PalettePreset`]).
    Preset(PalettePreset),
    /// Snap to a caller-supplied palette (1..=256 colours, validated).
    Custom(Vec<Srgb8>),
}

/// Stage 6e dithering mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DitherMode {
    /// No dithering (all presets except retro-console).
    #[default]
    None,
    /// Edge-gated ordered Bayer 4×4 (only flat areas, never on contours).
    EdgeGatedBayer4x4,
}

impl DitherMode {
    /// Stable lowercase name (`none`, `bayer`).
    pub fn as_str(&self) -> &str {
        match self {
            DitherMode::None => "none",
            DitherMode::EdgeGatedBayer4x4 => "bayer",
        }
    }

    /// Parse a dither name (`none`/`off`, `bayer`/`bayer4x4`); exact
    /// match, anything else is an [`KansoError::InvalidConfig`].
    pub fn parse(s: &str) -> Result<DitherMode, KansoError> {
        match s {
            "none" | "off" => Ok(DitherMode::None),
            "bayer" | "bayer4x4" | "edge-gated-bayer4x4" => Ok(DitherMode::EdgeGatedBayer4x4),
            other => Err(KansoError::InvalidConfig(format!(
                "unknown dither mode \"{other}\" (expected none or bayer)"
            ))),
        }
    }
}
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
    /// Edge-gated Bayer dithering mode (Stage 6e).
    pub dither: DitherMode,
    /// Dither strength in `0.0..=1.0` (scales the Bayer threshold;
    /// 1.0 = full ordered mix between the two nearest palette colours).
    pub dither_strength: f32,
    /// Stage 5 smoothness weight (neighbour-disagreement penalty in
    /// squared-Oklab units; finite, `>= 0`, default 0.02).
    pub w_smooth: f32,
    /// Stage 5 contour-continuity weight (finite, `>= 0`, default 0.05).
    pub w_contour: f32,
    /// Enable 1px contour gap repair (Stage 6d).
    pub repair_outline_gaps: bool,
    /// Enable orphan/stray-pixel pruning (Stage 6a; on in all presets).
    pub orphan_prune: bool,
    /// Enable Oklab-triangle anti-AA snapping (Stage 6b; on in all presets).
    pub aa_snap: bool,
    /// Binary alpha handling: threshold alpha instead of blending.
    pub alpha_strict: bool,
    /// Kuwahara flattening radius in Stage 1 (`0..=16`; 0/1 ≈ near-crisp).
    pub kuwahara_radius: u32,
    /// Texture-clumping strength in `0.0..=1.0` (Milestone 5): scales how
    /// aggressively busy organic texture (foliage, grass, gravel) is clumped
    /// into bold colour blocks instead of preserved as crisp speckle.
    /// `0.0` = crisp (centre-detail safeguard always on, Stage 2 clutter
    /// gate off). Disabling the safeguard itself requires semantic
    /// evidence (a flatten map lifting f_eff past 0.70) — the scalar alone
    /// drives the relax pass and clutter gate, so pure-math line art is
    /// never destroyed by the scalar. PhotoAbstract ships 0.65,
    /// IllustrationCrisp 0.10, RetroConsole 0.50, SpriteSheet 0.0.
    pub texture_suppress: f32,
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
    /// Stage 0 cap on the working image's long edge in pixels
    /// (`1..=16384`, default 1024). Inputs above the cap are area-downscaled
    /// in LinearRgb; smaller inputs pass through unchanged.
    pub max_working_long_edge: u32,
    /// Stage 3 weak-edge threshold on the normalized XDoG `edge_map`
    /// (`0.0..=1.0`): pixels above it join the polarity-expansion pool.
    pub edge_tau: f32,
    /// Stage 3 strong-edge threshold (`0.0..=1.0`): a patch whose maximum
    /// edge exceeds it (with enough contour coverage) uses edge-medoid
    /// seeding instead of the spatial centre-weighted medoid.
    pub strong_edge_tau: f32,
    /// Enable the optional OKLCh hue shift in Stage 4 (shadows toward cool
    /// violet, highlights toward warm yellow). Off in all presets.
    pub hue_shift: bool,
    /// Palette source for Stage 4 (synthesized, preset, or custom).
    pub palette_mode: PaletteMode,
}

impl Default for PipelineConfig {
    /// The default config *is* the `PhotoAbstract` preset.
    fn default() -> Self {
        PipelineConfig::from_profile(Profile::PhotoAbstract)
    }
}

impl PipelineConfig {
    /// Expand a [`Profile`] into a full config. Preset values follow
    /// ARCHITECTURE.md section 4, retuned in Milestone 3:
    ///
    /// | profile | pal | kuw | imp | ref | dither | alpha | aj | sel | repair | mode | tsupp |
    /// |---|---|---|---|---|---|---|---|---|---|---|---|---|
    /// | photo-abstract | 32 | 3 | 3.5 | 3 | none | off | on | off | on | synth | 0.65 |
    /// | illustration-crisp | 24 | 1 | 3.0 | 2 | none | off | on | on | on | synth | 0.10 |
    /// | retro-console | 16 | 1 | 2.0 | 2 | bayer | off | on | off | off | pico8 | 0.50 |
    /// | sprite-sheet | 16 | 1 | 3.0 | 2 | none | on | on | on | on | synth | 0.0 |
    ///
    /// Rationale in brief: photo inputs need radius-3 flattening, the
    /// strongest importance pull (`3.5`), and 3 refinement sweeps;
    /// illustration keeps radius-1 crispness with a lower edge tau
    /// (stronger polarity response) and 2 sweeps; retro hard-snaps to
    /// PICO-8 with edge-gated Bayer to fake gradients; sprites need
    /// strict binary alpha, gap repair and sel-out. Milestone 5 adds
    /// `tsupp` (texture clumping): photos clump aggressively (0.65 —
    /// safeguard off, relax pass on, foliage merges into 2–3 tone
    /// clusters); illustration keeps 1px line art razor sharp (0.10
    /// stays below the 0.5 safeguard-off threshold without AI maps);
    /// retro keeps moderate clumping (0.50 — relax/clutter scaled, safeguard
    /// intact without AI maps); sprites protect every pixel (0.0). All
    /// presets leave target dimensions unset (`None`) and `debug` off.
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
            repair_outline_gaps,
            palette_merge_tau,
            palette_mode,
            edge_tau,
            texture_suppress,
        ) = match profile {
            Profile::PhotoAbstract => (
                32,
                3,
                3.5,
                3,
                DitherMode::None,
                false,
                false,
                true,
                0.035,
                PaletteMode::Synthesized,
                0.35,
                0.65,
            ),
            Profile::IllustrationCrisp => (
                24,
                1,
                3.0,
                2,
                DitherMode::None,
                false,
                true,
                true,
                0.035,
                PaletteMode::Synthesized,
                0.25,
                0.10,
            ),
            Profile::RetroConsole => (
                16,
                1,
                2.0,
                2,
                DitherMode::EdgeGatedBayer4x4,
                false,
                false,
                false,
                0.02,
                PaletteMode::Preset(PalettePreset::Pico8),
                0.35,
                0.50,
            ),
            Profile::SpriteSheet => (
                16,
                1,
                3.0,
                2,
                DitherMode::None,
                true,
                true,
                true,
                0.035,
                PaletteMode::Synthesized,
                0.35,
                0.0,
            ),
        };
        PipelineConfig {
            target_width: None,
            target_height: None,
            palette_size,
            profile,
            debug: false,
            dither,
            dither_strength: if matches!(dither, DitherMode::EdgeGatedBayer4x4) {
                0.8
            } else {
                1.0
            },
            w_smooth: 0.02,
            w_contour: 0.05,
            repair_outline_gaps,
            orphan_prune: true,
            aa_snap: true,
            alpha_strict,
            kuwahara_radius,
            texture_suppress,
            importance_weight,
            palette_merge_tau,
            refine_iterations,
            anti_jaggies: true,
            sel_out,
            max_working_long_edge: 1024,
            edge_tau,
            strong_edge_tau: 0.60,
            hue_shift: false,
            palette_mode,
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
        // Working-resolution cap: 0 is meaningless; 16384 (16K) is far past
        // any plausible input while still bounding Stage 0 allocations.
        if self.max_working_long_edge == 0 || self.max_working_long_edge > 16384 {
            return Err(KansoError::InvalidConfig(format!(
                "max_working_long_edge must be in 1..=16384, got {}",
                self.max_working_long_edge
            )));
        }
        // Stage 5 energy weights: finite, >= 0 (NaN would poison every
        // energy comparison and silently freeze refinement).
        for (name, v) in [("w_smooth", self.w_smooth), ("w_contour", self.w_contour)] {
            if !v.is_finite() || v < 0.0 {
                return Err(KansoError::InvalidConfig(format!(
                    "{name} must be finite and >= 0.0, got {v}"
                )));
            }
        }
        // Dither strength is a 0..=1 interpolation factor.
        if !self.dither_strength.is_finite() || !(0.0..=1.0).contains(&self.dither_strength) {
            return Err(KansoError::InvalidConfig(format!(
                "dither_strength must be finite and in 0.0..=1.0, got {}",
                self.dither_strength
            )));
        }
        // Edge taus index the normalized [0,1] XDoG map; NaN would silently
        // disable both Stage 3 branches, so finiteness is explicit.
        for (name, v) in [
            ("edge_tau", self.edge_tau),
            ("strong_edge_tau", self.strong_edge_tau),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(KansoError::InvalidConfig(format!(
                    "{name} must be finite and in 0.0..=1.0, got {v}"
                )));
            }
        }
        // Texture clumping strength is a normalized 0..=1 factor.
        if !self.texture_suppress.is_finite() || !(0.0..=1.0).contains(&self.texture_suppress) {
            return Err(KansoError::InvalidConfig(format!(
                "texture_suppress must be finite and in 0.0..=1.0, got {}",
                self.texture_suppress
            )));
        }
        // Custom palettes must be non-empty and byte-indexable (<=256),
        // mirroring the synthesized palette_size bound.
        if let PaletteMode::Custom(colors) = &self.palette_mode {
            if colors.is_empty() || colors.len() > 256 {
                return Err(KansoError::InvalidConfig(format!(
                    "palette_mode custom palette must have 1..=256 colours, got {}",
                    colors.len()
                )));
            }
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
        assert_eq!(photo.dither, DitherMode::None);
        assert!(photo.repair_outline_gaps);
        assert!(!photo.alpha_strict);
        assert!(photo.anti_jaggies);
        assert!(!photo.sel_out);
        assert_eq!(photo.palette_merge_tau, 0.035);
        assert_eq!(photo.texture_suppress, 0.65);
        assert_eq!(photo.target_width, None);
        assert_eq!(photo.target_height, None);
        assert!(!photo.debug);

        let illo = PipelineConfig::from_profile(Profile::IllustrationCrisp);
        assert_eq!(illo.palette_size, 24);
        assert_eq!(illo.kuwahara_radius, 1);
        assert_eq!(illo.importance_weight, 3.0);
        assert_eq!(illo.refine_iterations, 2);
        assert_eq!(illo.dither, DitherMode::None);
        assert!(!illo.alpha_strict && illo.repair_outline_gaps);
        assert!(illo.anti_jaggies && illo.sel_out);
        assert_eq!(illo.palette_merge_tau, 0.035);
        assert_eq!(illo.texture_suppress, 0.10);

        let retro = PipelineConfig::from_profile(Profile::RetroConsole);
        assert_eq!(retro.palette_size, 16);
        assert_eq!(retro.kuwahara_radius, 1);
        assert_eq!(retro.importance_weight, 2.0);
        assert_eq!(retro.refine_iterations, 2);
        assert_eq!(
            retro.dither,
            DitherMode::EdgeGatedBayer4x4,
            "retro-console must dither"
        );
        assert_eq!(
            retro.palette_mode,
            PaletteMode::Preset(PalettePreset::Pico8)
        );
        assert_eq!(retro.dither_strength, 0.8);
        assert!(!retro.repair_outline_gaps);
        assert!(!retro.alpha_strict && !retro.sel_out);
        assert!(retro.anti_jaggies);
        assert_eq!(retro.palette_merge_tau, 0.02);
        assert_eq!(retro.texture_suppress, 0.50);

        let sprite = PipelineConfig::from_profile(Profile::SpriteSheet);
        assert_eq!(sprite.palette_size, 16);
        assert_eq!(sprite.kuwahara_radius, 1);
        assert_eq!(sprite.importance_weight, 3.0);
        assert_eq!(sprite.refine_iterations, 2);
        assert_eq!(sprite.dither, DitherMode::None);
        assert!(sprite.repair_outline_gaps);
        assert!(sprite.alpha_strict, "sprite-sheet must be alpha-strict");
        assert!(sprite.anti_jaggies && sprite.sel_out);
        assert_eq!(sprite.palette_merge_tau, 0.035);
        assert_eq!(sprite.texture_suppress, 0.0);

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
        reject(&|c| c.max_working_long_edge = 0);
        reject(&|c| c.max_working_long_edge = 16385);
        reject(&|c| c.edge_tau = -0.1);
        reject(&|c| c.edge_tau = 1.1);
        reject(&|c| c.edge_tau = f32::NAN);
        reject(&|c| c.strong_edge_tau = f32::INFINITY);
        reject(&|c| c.palette_mode = PaletteMode::Custom(Vec::new()));
        reject(&|c| c.w_smooth = -0.1);
        reject(&|c| c.w_smooth = f32::NAN);
        reject(&|c| c.w_contour = f32::INFINITY);
        reject(&|c| c.dither_strength = 1.1);
        reject(&|c| c.dither_strength = f32::NAN);
        reject(&|c| c.texture_suppress = -0.1);
        reject(&|c| c.texture_suppress = 1.1);
        reject(&|c| c.texture_suppress = f32::NAN);
        reject(&|c| c.texture_suppress = f32::INFINITY);
        reject(&|c| c.palette_mode = PaletteMode::Custom(vec![Srgb8::BLACK; 257]));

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
        // Milestone 2 boundary values.
        let mut ok2 = base.clone();
        ok2.max_working_long_edge = 1;
        ok2.edge_tau = 0.0;
        ok2.strong_edge_tau = 1.0;
        ok2.palette_mode = PaletteMode::Custom(vec![Srgb8::WHITE]);
        assert!(ok2.validate().is_ok());
        ok2.max_working_long_edge = 16384;
        ok2.palette_mode = PaletteMode::Custom(vec![Srgb8::BLACK; 256]);
        assert!(ok2.validate().is_ok());
        // Milestone 5 texture_suppress boundaries.
        let mut ok3 = base.clone();
        ok3.texture_suppress = 0.0;
        assert!(ok3.validate().is_ok());
        ok3.texture_suppress = 1.0;
        assert!(ok3.validate().is_ok());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trips_texture_suppress_and_defaults_missing_to_zero() {
        let cfg = PipelineConfig::from_profile(Profile::PhotoAbstract);
        let json = serde_json::to_string(&cfg).expect("serialize config");
        assert!(json.contains("\"texture_suppress\":0.65"), "{json}");
        let back: PipelineConfig = serde_json::from_str(&json).expect("deserialize config");
        assert_eq!(back, cfg);
        // Pre-M5 JSON without the field defaults to 0.0 (pre-M5 semantics).
        let legacy = json.replace("\"texture_suppress\":0.65,", "");
        assert!(!legacy.contains("texture_suppress"), "{legacy}");
        let back2: PipelineConfig = serde_json::from_str(&legacy).expect("legacy config");
        assert_eq!(back2.texture_suppress, 0.0);
        assert_eq!(back2.palette_size, cfg.palette_size);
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

    #[test]
    fn milestone2_defaults_in_all_presets() {
        for p in [
            Profile::PhotoAbstract,
            Profile::IllustrationCrisp,
            Profile::RetroConsole,
            Profile::SpriteSheet,
        ] {
            let c = PipelineConfig::from_profile(p);
            assert_eq!(c.max_working_long_edge, 1024, "{p:?}");
            assert_eq!(c.strong_edge_tau, 0.60, "{p:?}");
            assert!(!c.hue_shift, "{p:?}");
            assert_eq!(c.w_smooth, 0.02, "{p:?}");
            assert_eq!(c.w_contour, 0.05, "{p:?}");
        }
        // Per-profile deviations from the shared M2 defaults.
        assert_eq!(
            PipelineConfig::from_profile(Profile::IllustrationCrisp).edge_tau,
            0.25
        );
        assert_eq!(
            PipelineConfig::from_profile(Profile::PhotoAbstract).palette_mode,
            PaletteMode::Synthesized
        );
    }

    #[test]
    fn dither_mode_parse_round_trip() {
        assert_eq!(DitherMode::parse("none").unwrap(), DitherMode::None);
        assert_eq!(DitherMode::parse("off").unwrap(), DitherMode::None);
        assert_eq!(
            DitherMode::parse("bayer").unwrap(),
            DitherMode::EdgeGatedBayer4x4
        );
        assert_eq!(DitherMode::parse("bayer").unwrap().as_str(), "bayer");
        assert!(DitherMode::parse("floyd-steinberg").is_err());
        assert!(DitherMode::parse("").is_err());
    }

    #[test]
    fn palette_preset_parse_round_trip() {
        for (p, names) in [
            (PalettePreset::Pico8, ["pico8", "pico-8"]),
            (PalettePreset::GameBoy, ["gameboy", "game-boy"]),
            (PalettePreset::Sweetie16, ["sweetie16", "sweetie-16"]),
            (PalettePreset::Endesga32, ["endesga32", "endesga-32"]),
        ] {
            assert_eq!(PalettePreset::parse(p.as_str()).unwrap(), p);
            for n in names {
                assert_eq!(PalettePreset::parse(n).unwrap(), p, "{n}");
            }
        }
        assert!(PalettePreset::parse("auto").is_err());
        assert!(PalettePreset::parse("resurrect64").is_err());
        assert!(PalettePreset::parse("").is_err());
        assert!(PalettePreset::parse("PICO8").is_err(), "no case folding");
    }
}
