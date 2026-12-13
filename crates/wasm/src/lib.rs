//! Thin `wasm-bindgen` bridge over `kanso-core`.
//!
//! Milestone 4 replaces this stub with the real `PipelineConfig` /
//! `convert()` / `DebugArtifacts` bindings exposed to Web Workers.
//! Nothing host-only may live here: no filesystem, network, or std-threading
//! assumptions; the crate must stay `wasm32-unknown-unknown` clean.

use wasm_bindgen::prelude::*;

/// Returns the `kanso-core` crate version (`CARGO_PKG_VERSION`).
#[wasm_bindgen]
pub fn version() -> String {
    kanso_core::VERSION.to_string()
}

/// Formats the default `PipelineConfig` (with its profile name) for JS-side
/// diagnostics and UI defaults.
#[wasm_bindgen]
pub fn config_summary() -> String {
    let config = kanso_core::PipelineConfig::default();
    format!("profile={} {:?}", config.profile.as_str(), config)
}

/// Exercises the stub convert path on a 1x1 opaque black grid with defaults
/// and formats the outcome as a string.
#[wasm_bindgen]
pub fn convert_stub_reply() -> String {
    let input = kanso_core::Grid::new(1, 1, kanso_core::Srgb8::BLACK).expect("grid dims validated");
    let config = kanso_core::PipelineConfig::default();
    let maps = kanso_core::ExternalMaps::default();
    match kanso_core::convert(&input, &config, &maps) {
        Ok(result) => format!(
            "convert ok: {}x{} palette={}",
            result.pixels.width,
            result.pixels.height,
            result.palette.len()
        ),
        Err(e) => format!("convert error: {e}"),
    }
}
