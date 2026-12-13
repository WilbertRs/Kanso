//! Native `kanso` CLI (Milestone 0 stub).
//!
//! Milestone 3 wires full `kanso-core` conversion with PNG input/output.
//! At Milestone 0 this stub only validates the parsed config and exercises
//! the `kanso-core` stub convert path so the workspace links end to end.
//! No image IO, no rayon batch processing, no ONNX here.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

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
    /// Convert an image to pixel art (Milestone 0 stub: config validation only).
    Convert {
        /// Input image path.
        input: PathBuf,
        /// Output image path.
        output: PathBuf,
        /// Target grid width in pixels.
        #[arg(long)]
        target_width: Option<u32>,
        /// Target grid height in pixels.
        #[arg(long)]
        target_height: Option<u32>,
        /// Palette size (1..=256).
        #[arg(long, default_value_t = 32)]
        palette_size: u32,
        /// Preset profile name.
        #[arg(long, default_value = "photo-abstract")]
        profile: String,
        /// Emit debug artifacts.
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
            target_width,
            target_height,
            palette_size,
            profile,
            debug,
        } => {
            // Kept for the Milestone 3 wiring; the stub does no image IO.
            let _ = (&input, &output);

            let profile = kanso_core::Profile::parse(&profile)
                .map_err(|e| format!("invalid --profile: {e}"))?;

            let mut config = kanso_core::PipelineConfig::from_profile(profile);
            if target_width.is_some() {
                config.target_width = target_width;
            }
            if target_height.is_some() {
                config.target_height = target_height;
            }
            config.palette_size = palette_size;
            config.debug = debug;

            config
                .validate()
                .map_err(|e| format!("invalid configuration: {e}"))?;

            // Exercise the stub path: 1x1 opaque black grid, no external maps.
            let stub_input =
                kanso_core::Grid::new(1, 1, kanso_core::Srgb8::BLACK).expect("grid dims validated");
            let maps = kanso_core::ExternalMaps::default();
            match kanso_core::convert(&stub_input, &config, &maps) {
                Ok(_) => {
                    Err("conversion pipeline is not implemented yet (Milestone 0 stub)".to_string())
                }
                Err(e) => Err(e.to_string()),
            }
        }
    }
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
