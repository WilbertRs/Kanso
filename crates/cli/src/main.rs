//! Native `kanso` CLI: deterministic image-to-pixel-art conversion.
//!
//! `kanso convert <input> -o <output>` runs the Stage 0–4 pure-math
//! pipeline in `kanso-core`. Image IO (PNG via the `image` crate) lives
//! only here — the core stays dependency-free and WASM-clean. Debug
//! artifacts (`--debug-dir`) export the Stage 1/2/4 buffers as PNGs.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use kanso_core::{
    DebugArtifacts, ExternalMaps, Grid, PaletteMode, PalettePreset, PipelineConfig, Profile, Srgb8,
};

#[derive(Parser)]
#[command(
    name = "kanso",
    version,
    about = "Kanso: deterministic image-to-pixel-art conversion"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Convert an image to pixel art (Stages 0–4).
    Convert {
        /// Input image path (PNG or any format supported by `image`).
        input: PathBuf,
        /// Output image path (PNG).
        #[arg(short, long)]
        output: PathBuf,
        /// Target grid width in pixels (aspect-derived when only one
        /// of width/height is given).
        #[arg(long, visible_alias = "target-width")]
        width: Option<u32>,
        /// Target grid height in pixels.
        #[arg(long, visible_alias = "target-height")]
        height: Option<u32>,
        /// Palette size (1..=256). When omitted, the profile default
        /// applies (previously this defaulted to 32 and silently
        /// overrode every profile preset).
        #[arg(long, visible_alias = "palette-size")]
        colors: Option<u32>,
        /// Preset profile name.
        #[arg(long, default_value = "photo-abstract")]
        profile: String,
        /// Palette source: auto (synthesize), pico8, gameboy,
        /// sweetie16, endesga32.
        #[arg(long, default_value = "auto")]
        palette: String,
        /// Integer nearest-neighbour upscale of the output (1, 4 or 8)
        /// for crisp viewing/sharing.
        #[arg(long, default_value_t = 1)]
        scale: u32,
        /// Write stage debug PNGs into this directory (forces debug on).
        #[arg(long)]
        debug_dir: Option<PathBuf>,
        /// Emit debug artifacts (used with --debug-dir).
        #[arg(long)]
        debug: bool,
    },
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();

    match cli.command {
        Command::Convert {
            input,
            output,
            width,
            height,
            colors,
            profile,
            palette,
            scale,
            debug_dir,
            debug,
        } => {
            if !matches!(scale, 1 | 4 | 8) {
                return Err(format!("--scale must be 1, 4 or 8, got {scale}"));
            }
            let profile =
                Profile::parse(&profile).map_err(|e| format!("invalid --profile: {e}"))?;
            let mut config = PipelineConfig::from_profile(profile);
            config.target_width = width;
            config.target_height = height;
            if let Some(c) = colors {
                config.palette_size = c;
            }
            config.palette_mode = parse_palette_mode(&palette)?;
            config.debug = debug || debug_dir.is_some();

            config
                .validate()
                .map_err(|e| format!("invalid configuration: {e}"))?;

            let img = load_grid(&input)?;
            let result = kanso_core::convert(&img, &config, &ExternalMaps::default())
                .map_err(|e| format!("conversion failed: {e}"))?;

            if let Some(dir) = &debug_dir {
                let artifacts = result
                    .debug
                    .as_ref()
                    .ok_or("internal: --debug-dir requires debug artifacts")?;
                write_debug_dir(dir, artifacts)?;
            }

            let final_grid = if scale == 1 {
                result.pixels.clone()
            } else {
                upscale_nearest(&result.pixels, scale)
            };
            save_grid(&output, &final_grid)?;
            println!(
                "wrote {} ({}x{} -> {}x{}, palette {})",
                output.display(),
                img.width,
                img.height,
                result.pixels.width,
                result.pixels.height,
                result.palette.len(),
            );
            Ok(())
        }
    }
}

/// `--palette` value → [`PaletteMode`]: `auto` synthesizes; anything else
/// must be a preset name ([`PalettePreset::parse`] accepts hyphenated
/// spellings like `pico-8` here too).
fn parse_palette_mode(s: &str) -> Result<PaletteMode, String> {
    if s == "auto" {
        return Ok(PaletteMode::Synthesized);
    }
    PalettePreset::parse(s)
        .map(PaletteMode::Preset)
        .map_err(|e| format!("invalid --palette: {e}"))
}

/// Nearest-neighbour integer upscale (each pixel → `scale×scale` block).
/// `scale == 1` returns a clone. Checked multiplication keeps absurd
/// combos on the error path instead of overflowing.
fn upscale_nearest(grid: &Grid<Srgb8>, scale: u32) -> Grid<Srgb8> {
    if scale <= 1 {
        return grid.clone();
    }
    let (ow, oh) = (
        grid.width.saturating_mul(scale),
        grid.height.saturating_mul(scale),
    );
    let mut out = Grid::new(ow, oh, Srgb8::TRANSPARENT).expect("grid dims validated");
    for y in 0..grid.height {
        for x in 0..grid.width {
            let Some(p) = grid.get(x, y).copied() else {
                continue;
            };
            for dy in 0..scale {
                for dx in 0..scale {
                    let i = out.idx(x * scale + dx, y * scale + dy);
                    out.data[i] = p;
                }
            }
        }
    }
    out
}

/// Load an image file as a straight-alpha RGBA grid (pattern mirrors the
/// bench `load_grid`; the bench is a binary crate, not importable here).
fn load_grid(path: &Path) -> Result<Grid<Srgb8>, String> {
    let img = image::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let rgba = img.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let raw = rgba.into_raw();
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4));
    if expected != Some(raw.len()) {
        return Err(format!(
            "unexpected pixel data length {} for {}x{} image at {}",
            raw.len(),
            width,
            height,
            path.display()
        ));
    }
    let data: Vec<Srgb8> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| Srgb8::new(p[0], p[1], p[2], p[3]))
        .collect();
    Grid::from_vec(width, height, data).map_err(|e| e.to_string())
}

/// Convert a grid to an `image::RgbaImage` (straight alpha).
fn grid_to_image(grid: &Grid<Srgb8>) -> image::RgbaImage {
    let mut img = image::RgbaImage::new(grid.width, grid.height);
    for y in 0..grid.height {
        for x in 0..grid.width {
            if let Some(px) = grid.get(x, y) {
                img.put_pixel(x, y, image::Rgba([px.r, px.g, px.b, px.a]));
            }
        }
    }
    img
}

/// Save a grid as PNG (format inferred from the output extension).
fn save_grid(path: &Path, grid: &Grid<Srgb8>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    grid_to_image(grid)
        .save(path)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Visualise a `[0,1]` map as opaque grayscale.
fn gray_viz(map: &Grid<f32>) -> Grid<Srgb8> {
    Grid {
        width: map.width,
        height: map.height,
        data: map
            .data
            .iter()
            .map(|v| {
                let g = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                Srgb8::rgb(g, g, g)
            })
            .collect(),
    }
}

/// Export debug stage PNGs: flattened, edge map, importance map,
/// pre-refine output, and a palette swatch strip.
fn write_debug_dir(dir: &Path, d: &DebugArtifacts) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    save_grid(&dir.join("flattened.png"), &d.flattened_rgba)?;
    save_grid(&dir.join("edge_map.png"), &gray_viz(&d.edge_map))?;
    save_grid(
        &dir.join("importance_map.png"),
        &gray_viz(&d.importance_map),
    )?;
    save_grid(&dir.join("pre_refine.png"), &d.pre_refine_rgba)?;
    // Palette strip: one 16px-wide cell per colour, 16px tall.
    if !d.palette.is_empty() {
        let strip_w = (d.palette.len() as u32 * 16).max(1);
        let mut strip = Grid::new(strip_w, 16, Srgb8::TRANSPARENT).expect("grid dims validated");
        for (i, c) in d.palette.iter().enumerate() {
            for x in 0..16u32 {
                for y in 0..16u32 {
                    let idx = strip.idx(i as u32 * 16 + x, y);
                    strip.data[idx] = *c;
                }
            }
        }
        save_grid(&dir.join("palette.png"), &strip)?;
    }
    println!("debug artifacts written to {}", dir.display());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("kanso: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_canonical_flags_and_aliases() {
        // Canonical spellings.
        let cli = Cli::try_parse_from([
            "kanso",
            "convert",
            "in.png",
            "-o",
            "out.png",
            "--width",
            "64",
            "--height",
            "32",
            "--colors",
            "16",
            "--profile",
            "sprite-sheet",
            "--palette",
            "pico-8",
            "--scale",
            "4",
            "--debug-dir",
            "dbg",
        ])
        .expect("canonical flags parse");
        let Command::Convert {
            input,
            output,
            width,
            height,
            colors,
            profile,
            palette,
            scale,
            debug_dir,
            debug: _,
        } = cli.command;
        assert_eq!(input, PathBuf::from("in.png"));
        assert_eq!(output, PathBuf::from("out.png"));
        assert_eq!(width, Some(64));
        assert_eq!(height, Some(32));
        assert_eq!(colors, Some(16));
        assert_eq!(profile, "sprite-sheet");
        assert_eq!(palette, "pico-8");
        assert_eq!(scale, 4);
        assert_eq!(debug_dir, Some(PathBuf::from("dbg")));

        // Legacy alias spellings map to the same fields (one at a time —
        // clap rejects the same argument given twice via two names).
        let alias = Cli::try_parse_from([
            "kanso",
            "convert",
            "in.png",
            "-o",
            "out.png",
            "--target-width",
            "64",
            "--target-height",
            "32",
            "--palette-size",
            "16",
        ])
        .expect("alias flags parse");
        let Command::Convert {
            width,
            height,
            colors,
            ..
        } = alias.command;
        assert_eq!(width, Some(64));
        assert_eq!(height, Some(32));
        assert_eq!(colors, Some(16));
    }

    #[test]
    fn parse_palette_mode_variants() {
        assert_eq!(
            parse_palette_mode("auto").unwrap(),
            PaletteMode::Synthesized
        );
        assert_eq!(
            parse_palette_mode("pico8").unwrap(),
            PaletteMode::Preset(PalettePreset::Pico8)
        );
        assert_eq!(
            parse_palette_mode("endesga32").unwrap(),
            PaletteMode::Preset(PalettePreset::Endesga32)
        );
        assert!(parse_palette_mode("nope").is_err());
    }

    #[test]
    fn upscale_nearest_blocks() {
        let mut g = Grid::new(2, 2, Srgb8::WHITE).expect("grid");
        g.data[0] = Srgb8::BLACK;
        let up = upscale_nearest(&g, 4);
        assert_eq!((up.width, up.height), (8, 8));
        // Top-left 4x4 block is the black pixel; rest white.
        assert_eq!(up.get(0, 0), Some(&Srgb8::BLACK));
        assert_eq!(up.get(3, 3), Some(&Srgb8::BLACK));
        assert_eq!(up.get(4, 0), Some(&Srgb8::WHITE));
        assert_eq!(up.get(7, 7), Some(&Srgb8::WHITE));
        // scale 1 is identity.
        assert_eq!(upscale_nearest(&g, 1).data, g.data);
    }

    #[test]
    fn gray_viz_clamps() {
        let m = Grid::from_vec(3, 1, vec![-1.0, 0.5, 2.0]).expect("grid");
        let v = gray_viz(&m);
        assert_eq!(v.data[0], Srgb8::BLACK);
        assert_eq!(v.data[1], Srgb8::rgb(128, 128, 128));
        assert_eq!(v.data[2], Srgb8::WHITE);
    }
}
