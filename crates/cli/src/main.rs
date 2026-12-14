//! Native `kanso` CLI: deterministic image-to-pixel-art conversion.
//!
//! `kanso convert <input> -o <output>` runs the full Stage 0–6 pipeline
//! in `kanso-core` on one file; when `<input>` is a directory, every image
//! in it is converted in parallel (rayon) into the output directory.
//! Image IO (PNG via the `image` crate) lives only here — the core stays
//! dependency-free and WASM-clean. `--debug-dir` exports stage PNGs.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{ArgAction, Parser, Subcommand};
use kanso_core::{
    DebugArtifacts, DitherMode, ExternalMaps, Grid, PaletteMode, PalettePreset, PipelineConfig,
    Profile, Srgb8,
};
use rayon::prelude::*;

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
    /// Convert an image (or a directory of images, in parallel) to pixel art.
    Convert {
        /// Input image path, or a directory (batch mode: every
        /// PNG/JPG/WebP inside is converted into the output directory).
        input: PathBuf,
        /// Output image path (file mode) or directory (batch mode).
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
        /// Dither mode override: none | bayer (edge-gated Bayer 4x4).
        #[arg(long)]
        dither: Option<String>,
        /// Force selective outlining on (overrides profile).
        #[arg(long, action = ArgAction::SetTrue, conflicts_with = "no_sel_out")]
        sel_out: bool,
        /// Force selective outlining off (overrides profile).
        #[arg(long = "no-sel-out", action = ArgAction::SetTrue)]
        no_sel_out: bool,
        /// Write stage debug PNGs into this directory (forces debug on;
        /// in batch mode each file gets a `<stem>/` subdirectory).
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
            dither,
            sel_out,
            no_sel_out,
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
            if let Some(d) = &dither {
                config.dither =
                    DitherMode::parse(d).map_err(|e| format!("invalid --dither: {e}"))?;
            }
            if sel_out {
                config.sel_out = true;
            }
            if no_sel_out {
                config.sel_out = false;
            }
            config.debug = debug || debug_dir.is_some();

            config
                .validate()
                .map_err(|e| format!("invalid configuration: {e}"))?;

            if input.is_dir() {
                run_batch(&input, &output, &config, scale, debug_dir.as_deref())
            } else {
                convert_one(&input, &output, &config, scale, debug_dir.as_deref())
            }
        }
    }
}

/// Convert one image file, optionally exporting debug artifacts.
/// Prints the one-line summary on success.
fn convert_one(
    input: &Path,
    output: &Path,
    config: &PipelineConfig,
    scale: u32,
    debug_dir: Option<&Path>,
) -> Result<(), String> {
    let img = load_grid(input)?;
    let result = kanso_core::convert(&img, config, &ExternalMaps::default())
        .map_err(|e| format!("conversion failed: {e}"))?;

    if let Some(dir) = debug_dir {
        let artifacts = result
            .debug
            .as_ref()
            .ok_or("internal: --debug-dir requires debug artifacts")?;
        write_debug_dir(dir, artifacts, &result.pixels)?;
    }

    let final_grid = if scale == 1 {
        result.pixels.clone()
    } else {
        upscale_nearest(&result.pixels, scale)
    };
    save_grid(output, &final_grid)?;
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

/// Batch mode: convert every `.png` in `input_dir` (sorted, parallel via
/// rayon) into `output_dir/<stem>.png`. Failures are collected and
/// reported after the run; exit is failure if any file failed.
fn run_batch(
    input_dir: &Path,
    output_dir: &Path,
    config: &PipelineConfig,
    scale: u32,
    debug_dir: Option<&Path>,
) -> Result<(), String> {
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("cannot create {}: {e}", output_dir.display()))?;
    let mut entries: Vec<PathBuf> = Vec::new();
    let rd = std::fs::read_dir(input_dir)
        .map_err(|e| format!("cannot read {}: {e}", input_dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", input_dir.display()))?;
        let path = entry.path();
        let is_image = path.extension().is_some_and(|ext| {
            let e = ext.to_string_lossy().to_ascii_lowercase();
            matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp")
        });
        if is_image && path.is_file() {
            entries.push(path);
        }
    }
    entries.sort();
    if entries.is_empty() {
        return Err(format!(
            "no .png/.jpg/.jpeg/.webp images found in {}",
            input_dir.display()
        ));
    }
    let total = entries.len();
    // Deterministic output naming: same-stem inputs with different
    // extensions (photo.png + photo.jpg) would collide on photo.png —
    // later ones (sorted order) get _2, _3, … suffixes.
    let mut used: Vec<String> = Vec::new();
    let planned: Vec<(PathBuf, PathBuf)> = entries
        .iter()
        .map(|input| {
            let stem = input
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "image".to_string());
            let mut name = format!("{stem}.png");
            let mut n = 2u32;
            while used.contains(&name) {
                name = format!("{stem}_{n}.png");
                n += 1;
            }
            used.push(name.clone());
            (input.clone(), output_dir.join(name))
        })
        .collect();
    let results: Vec<(PathBuf, Result<(), String>)> = planned
        .par_iter()
        .map(|(input, out_path)| {
            let stem = input
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "image".to_string());
            let dbg = debug_dir.map(|d| d.join(&stem));
            let r = convert_one(input, out_path, config, scale, dbg.as_deref());
            (input.clone(), r)
        })
        .collect();
    let mut failures: Vec<String> = Vec::new();
    for (input, r) in &results {
        if let Err(e) = r {
            failures.push(format!("{}: {e}", input.display()));
        }
    }
    println!(
        "batch: {}/{} succeeded -> {}",
        total - failures.len(),
        total,
        output_dir.display()
    );
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} file(s) failed:\n{}",
            failures.len(),
            failures.join("\n")
        ))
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

/// Visualise a bool mask as opaque black/white.
fn bool_viz(map: &Grid<bool>) -> Grid<Srgb8> {
    Grid {
        width: map.width,
        height: map.height,
        data: map
            .data
            .iter()
            .map(|&v| if v { Srgb8::WHITE } else { Srgb8::BLACK })
            .collect(),
    }
}

/// Export debug stage PNGs: flattened, edge map, importance map,
/// protection mask, pre-refine (Stage 4), pre-cleanup (Stage 5), final,
/// and a palette swatch strip.
fn write_debug_dir(
    dir: &Path,
    d: &DebugArtifacts,
    final_pixels: &Grid<Srgb8>,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    save_grid(&dir.join("flattened.png"), &d.flattened_rgba)?;
    save_grid(&dir.join("edge_map.png"), &gray_viz(&d.edge_map))?;
    save_grid(
        &dir.join("importance_map.png"),
        &gray_viz(&d.importance_map),
    )?;
    save_grid(
        &dir.join("protection_mask.png"),
        &bool_viz(&d.protection_mask),
    )?;
    save_grid(&dir.join("pre_refine.png"), &d.pre_refine_rgba)?;
    save_grid(&dir.join("pre_cleanup.png"), &d.pre_cleanup_rgba)?;
    save_grid(&dir.join("final.png"), final_pixels)?;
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
            "--dither",
            "bayer",
            "--sel-out",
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
            dither,
            sel_out,
            no_sel_out: _,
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
        assert_eq!(dither.as_deref(), Some("bayer"));
        assert!(sel_out);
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
