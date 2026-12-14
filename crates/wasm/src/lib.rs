//! `wasm-bindgen` bridge over `kanso-core` for Web Workers.
//!
//! API (all JSON is plain strings — no serde-wasm-bindgen dependency):
//! - [`version`]
//! - [`default_config_for_profile`] — full `PipelineConfig` JSON for a
//!   profile name; the UI edits fields and sends the JSON back verbatim.
//! - [`list_palette_presets`] — preset names + `#RRGGBB` arrays for swatches.
//! - [`convert_image`] — bytes in, [`WasmConvertOutput`] out; optional
//!   external edge/importance/flatten maps (Milestone 5 semantic-AI
//!   injection points; `None` = pure-math path) wired straight into
//!   `ExternalMaps`. Maps may be any resolution ≥1×1 — core resamples.
//!
//! Nothing host-only may live here: no filesystem, network, or
//! std-threading assumptions; the crate stays `wasm32-unknown-unknown` clean.

use kanso_core::{
    ConvertResult, ExternalMaps, Grid, PalettePreset, PipelineConfig, Profile, Srgb8,
};
use wasm_bindgen::prelude::*;

/// Parse a profile name into a `JsValue` error string.
fn err_string(msg: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

/// Returns the `kanso-core` crate version (`CARGO_PKG_VERSION`).
#[wasm_bindgen]
pub fn version() -> String {
    kanso_core::VERSION.to_string()
}

/// Full `PipelineConfig` JSON for a profile name
/// (`photo-abstract` | `illustration-crisp` | `retro-console` |
/// `sprite-sheet`). Errors are returned as `JsValue` strings.
#[wasm_bindgen]
pub fn default_config_for_profile(profile: &str) -> Result<String, JsValue> {
    let prof = Profile::parse(profile).map_err(err_string)?;
    let cfg = PipelineConfig::from_profile(prof);
    serde_json::to_string(&cfg).map_err(err_string)
}

/// JSON array of built-in palette presets:
/// `[{name, label, colors: ["#RRGGBB", …]}, …]` for all four presets.
#[wasm_bindgen]
pub fn list_palette_presets() -> Result<String, JsValue> {
    let presets: Vec<serde_json::Value> = [
        (PalettePreset::Pico8, "PICO-8"),
        (PalettePreset::GameBoy, "Game Boy"),
        (PalettePreset::Sweetie16, "Sweetie 16"),
        (PalettePreset::Endesga32, "Endesga 32"),
    ]
    .iter()
    .map(|(p, label)| {
        let colors: Vec<String> = kanso_core::palettes::preset_palette(*p)
            .iter()
            .map(|c| format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b))
            .collect();
        serde_json::json!({
            "name": p.as_str(),
            "label": label,
            "colors": colors,
        })
    })
    .collect();
    serde_json::to_string(&presets).map_err(err_string)
}

/// Convert an RGBA8 image to pixel art.
///
/// * `rgba` — row-major RGBA bytes, length must be `width*height*4`.
/// * `config_json` — a JSON `PipelineConfig` (see
///   [`default_config_for_profile`]); invalid JSON/fields → `JsValue` error.
///   Includes `texture_suppress` (Milestone 5 clumping strength, 0..=1).
/// * `ext_edge`/`ext_imp`/`ext_flatten` — optional external maps at **any**
///   resolution ≥1×1 (values in `[0,1]`, finite), passed as borrowed
///   `Float32Array` slices (zero-copy); pass an empty array with
///   `w = h = 0` for "absent" (the pure-math path). Core bilinearly
///   resamples them to the working resolution, so a SegFormer-style
///   128×128 output feeds a 512×512 photo directly.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn convert_image(
    rgba: &[u8],
    width: u32,
    height: u32,
    config_json: &str,
    ext_edge: &[f32],
    ext_edge_w: u32,
    ext_edge_h: u32,
    ext_imp: &[f32],
    ext_imp_w: u32,
    ext_imp_h: u32,
    ext_flatten: &[f32],
    ext_flatten_w: u32,
    ext_flatten_h: u32,
) -> Result<WasmConvertOutput, JsValue> {
    // NOTE: no std::time::Instant here — it panics on wasm32-unknown-unknown
    // (unsupported clock), aborting as a bare "unreachable" trap in the browser.
    // Elapsed time is measured by the worker with performance.now() instead.
    if width == 0 || height == 0 {
        return Err(err_string(format!(
            "image dimensions must be positive, got {width}x{height}"
        )));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| err_string(format!("image dimensions too large: {width}x{height}")))?;
    if rgba.len() != expected {
        return Err(err_string(format!(
            "rgba length {} does not match {width}x{height}x4 = {expected}",
            rgba.len()
        )));
    }
    let config: PipelineConfig = serde_json::from_str(config_json)
        .map_err(|e| err_string(format!("invalid config JSON: {e}")))?;
    config.validate().map_err(err_string)?;

    // Length was validated to be exactly width*height*4 above, so the
    // remainder of as_chunks is always empty here.
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for chunk in rgba.as_chunks::<4>().0 {
        pixels.push(Srgb8::new(chunk[0], chunk[1], chunk[2], chunk[3]));
    }
    let input = Grid {
        width,
        height,
        data: pixels,
    };

    // Borrowed Float32Array slices (this wasm-bindgen version has no
    // OptionFromWasmAbi for &[f32]): empty data or 0 dims = absent map.
    let build_map =
        |data: &[f32], w: u32, h: u32, name: &str| -> Result<Option<Grid<f32>>, JsValue> {
            if data.is_empty() && (w == 0 || h == 0) {
                return Ok(None);
            }
            if w == 0 || h == 0 {
                return Err(err_string(format!(
                    "{name} dimensions must be positive when data is supplied, got {w}x{h}"
                )));
            }
            let expect = (w as usize)
                .checked_mul(h as usize)
                .ok_or_else(|| err_string(format!("{name} dimensions too large")))?;
            if data.len() != expect {
                return Err(err_string(format!(
                    "{name} length {} does not match {w}x{h} = {expect}",
                    data.len()
                )));
            }
            Grid::from_vec(w, h, data.to_vec())
                .map(Some)
                .map_err(err_string)
        };
    let maps = ExternalMaps {
        edge_map: build_map(ext_edge, ext_edge_w, ext_edge_h, "ext_edge")?,
        importance_map: build_map(ext_imp, ext_imp_w, ext_imp_h, "ext_imp")?,
        flatten_map: build_map(ext_flatten, ext_flatten_w, ext_flatten_h, "ext_flatten")?,
    };

    let result: ConvertResult = kanso_core::convert(&input, &config, &maps).map_err(err_string)?;
    // Elapsed time is reported by the worker (performance.now()); the bridge
    // keeps this field for API compatibility but no longer measures it.
    Ok(WasmConvertOutput {
        result,
        elapsed_ms: 0.0,
    })
}

/// Result of a successful conversion, exposed via getters to JS.
/// `rgba()` returns a fresh `Uint8Array` copy each call (wasm-bindgen
/// copies `Vec<u8>` returns); large buffers should be read once and
/// transferred by the worker.
#[wasm_bindgen]
pub struct WasmConvertOutput {
    result: ConvertResult,
    elapsed_ms: f64,
}

#[wasm_bindgen]
impl WasmConvertOutput {
    /// Output width in pixels (target grid).
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.result.pixels.width
    }

    /// Output height in pixels (target grid).
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.result.pixels.height
    }

    /// 1× native RGBA bytes of the final pixel art (row-major).
    #[wasm_bindgen(getter)]
    pub fn rgba(&self) -> Vec<u8> {
        grid_to_rgba_bytes(&self.result.pixels)
    }

    /// Palette actually used, as `#RRGGBB` strings (alpha ignored —
    /// palette entries are opaque by construction).
    #[wasm_bindgen(getter)]
    pub fn palette_hex(&self) -> Vec<String> {
        self.result
            .palette
            .iter()
            .map(|c| format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b))
            .collect()
    }

    /// Wall-clock milliseconds spent inside `convert_image` (Rust side).
    #[wasm_bindgen(getter)]
    pub fn elapsed_ms(&self) -> f64 {
        self.elapsed_ms
    }

    /// True when `config.debug` produced stage artifacts.
    #[wasm_bindgen(getter)]
    pub fn has_debug(&self) -> bool {
        self.result.debug.is_some()
    }

    /// Target-grid width for target-res debug buffers
    /// (protection mask, pre-cleanup). 0 when no debug artifacts.
    #[wasm_bindgen(getter)]
    pub fn debug_width(&self) -> u32 {
        self.result
            .debug
            .as_ref()
            .map_or(0, |d| d.protection_mask.width)
    }

    /// Target-grid height for target-res debug buffers.
    #[wasm_bindgen(getter)]
    pub fn debug_height(&self) -> u32 {
        self.result
            .debug
            .as_ref()
            .map_or(0, |d| d.protection_mask.height)
    }

    /// Working-resolution width for working-res debug buffers
    /// (flattened, edge, importance). 0 when no debug artifacts.
    #[wasm_bindgen(getter)]
    pub fn debug_work_width(&self) -> u32 {
        self.result
            .debug
            .as_ref()
            .map_or(0, |d| d.flattened_rgba.width)
    }

    /// Working-resolution height for working-res debug buffers.
    #[wasm_bindgen(getter)]
    pub fn debug_work_height(&self) -> u32 {
        self.result
            .debug
            .as_ref()
            .map_or(0, |d| d.flattened_rgba.height)
    }

    /// Stage 1 flattened image (working res) as RGBA bytes.
    #[wasm_bindgen(getter)]
    pub fn debug_flattened_rgba(&self) -> Option<Vec<u8>> {
        self.result
            .debug
            .as_ref()
            .map(|d| grid_to_rgba_bytes(&d.flattened_rgba))
    }

    /// Stage 2 edge map (working res) visualised as grayscale RGBA.
    #[wasm_bindgen(getter)]
    pub fn debug_edge_rgba(&self) -> Option<Vec<u8>> {
        self.result
            .debug
            .as_ref()
            .map(|d| f32_map_to_gray_rgba(&d.edge_map))
    }

    /// Stage 2 importance map (working res) as grayscale RGBA.
    #[wasm_bindgen(getter)]
    pub fn debug_importance_rgba(&self) -> Option<Vec<u8>> {
        self.result
            .debug
            .as_ref()
            .map(|d| f32_map_to_gray_rgba(&d.importance_map))
    }

    /// Stage 6 protection mask (target res): white = protected.
    #[wasm_bindgen(getter)]
    pub fn debug_protection_rgba(&self) -> Option<Vec<u8>> {
        self.result
            .debug
            .as_ref()
            .map(|d| bool_map_to_rgba(&d.protection_mask))
    }

    /// Stage 5 output before cleanup (target res) as RGBA bytes.
    #[wasm_bindgen(getter)]
    pub fn debug_pre_cleanup_rgba(&self) -> Option<Vec<u8>> {
        self.result
            .debug
            .as_ref()
            .map(|d| grid_to_rgba_bytes(&d.pre_cleanup_rgba))
    }
}

/// Flatten an `Srgb8` grid to row-major RGBA bytes.
fn grid_to_rgba_bytes(grid: &Grid<Srgb8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(grid.data.len() * 4);
    for p in &grid.data {
        out.extend_from_slice(&[p.r, p.g, p.b, p.a]);
    }
    out
}

/// Visualise a `[0,1]` f32 map as opaque grayscale RGBA (clamped).
fn f32_map_to_gray_rgba(map: &Grid<f32>) -> Vec<u8> {
    let mut out = Vec::with_capacity(map.data.len() * 4);
    for v in &map.data {
        let g = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        out.extend_from_slice(&[g, g, g, 255]);
    }
    out
}

/// Visualise a bool mask as white (true) / black (false) RGBA.
fn bool_map_to_rgba(map: &Grid<bool>) -> Vec<u8> {
    let mut out = Vec::with_capacity(map.data.len() * 4);
    for &v in &map.data {
        let g = if v { 255 } else { 0 };
        out.extend_from_slice(&[g, g, g, 255]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kanso_core::{DitherMode, PaletteMode, Profile as CoreProfile};

    #[test]
    fn serde_round_trip_all_profiles() {
        for prof in [
            CoreProfile::PhotoAbstract,
            CoreProfile::IllustrationCrisp,
            CoreProfile::RetroConsole,
            CoreProfile::SpriteSheet,
        ] {
            let cfg = PipelineConfig::from_profile(prof);
            let json = serde_json::to_string(&cfg).expect("serialize");
            let back: PipelineConfig = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, cfg, "round-trip mismatch for {prof:?}: {json}");
        }
    }

    #[test]
    fn serde_custom_palette_hex_and_partial_json() {
        // Custom mode via hex strings; missing optional fields get defaults.
        let json = r##"{"palette_size":8,"profile":"photo-abstract","kuwahara_radius":2,
            "importance_weight":3.0,"palette_merge_tau":0.035,"refine_iterations":2,
            "edge_tau":0.35,"strong_edge_tau":0.6,
            "palette_mode":{"mode":"custom","colors":["#FF0000","#00FF00"]}}"##;
        let cfg: PipelineConfig = serde_json::from_str(json).expect("parse");
        assert_eq!(cfg.palette_size, 8);
        assert_eq!(
            cfg.palette_mode,
            PaletteMode::Custom(vec![Srgb8::rgb(255, 0, 0), Srgb8::rgb(0, 255, 0)])
        );
        assert!(cfg.orphan_prune && cfg.aa_snap, "cleanup defaults on");
        assert_eq!(cfg.dither, DitherMode::None);
        assert_eq!(cfg.max_working_long_edge, 1024);
        // Unknown enum string → error, not silent default.
        let bad = json.replace("photo-abstract", "sepia-dream");
        assert!(serde_json::from_str::<PipelineConfig>(&bad).is_err());
        // Serialize custom back out stable.
        let out = serde_json::to_string(&cfg).expect("serialize");
        assert!(out.contains("#FF0000"), "{out}");
    }

    #[test]
    fn rgba_bytes_round_trip_and_gray_clamp() {
        let g = Grid::from_vec(
            2,
            1,
            vec![Srgb8::rgb(10, 20, 30), Srgb8::new(40, 50, 60, 7)],
        )
        .expect("grid");
        assert_eq!(grid_to_rgba_bytes(&g), vec![10, 20, 30, 255, 40, 50, 60, 7]);
        let m = Grid::from_vec(3, 1, vec![-1.0, 0.5, 2.0]).expect("grid");
        assert_eq!(
            f32_map_to_gray_rgba(&m),
            vec![0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255]
        );
        let b = Grid::from_vec(2, 1, vec![true, false]).expect("grid");
        assert_eq!(bool_map_to_rgba(&b), vec![255, 255, 255, 255, 0, 0, 0, 255]);
    }

    // NOTE: the #[wasm_bindgen] exports themselves cannot run on the host
    // test runner (they abort outside a wasm runtime), so these tests
    // exercise the same logic through the plain-Rust core paths the
    // exports wrap. The wasm-pack build + browser smoke test covers the
    // exported surface end-to-end.
    #[test]
    fn default_config_json_shape() {
        let cfg = PipelineConfig::from_profile(CoreProfile::PhotoAbstract);
        let json = serde_json::to_string(&cfg).expect("serialize");
        let v: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert_eq!(v["profile"], "photo-abstract");
        assert!(v["palette_mode"]["mode"] == "synthesized");
        assert!(CoreProfile::parse("nope").is_err());
    }

    #[test]
    fn presets_json_shape() {
        let presets: Vec<serde_json::Value> = [
            (PalettePreset::Pico8, "PICO-8"),
            (PalettePreset::GameBoy, "Game Boy"),
            (PalettePreset::Sweetie16, "Sweetie 16"),
            (PalettePreset::Endesga32, "Endesga 32"),
        ]
        .iter()
        .map(|(p, label)| {
            let colors: Vec<String> = kanso_core::palettes::preset_palette(*p)
                .iter()
                .map(|c| format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b))
                .collect();
            serde_json::json!({ "name": p.as_str(), "label": label, "colors": colors })
        })
        .collect();
        assert_eq!(presets.len(), 4);
        assert_eq!(presets[0]["name"], "pico8");
        assert_eq!(presets[0]["colors"].as_array().expect("colors").len(), 16);
        assert_eq!(presets[1]["colors"].as_array().expect("colors").len(), 4);
    }
}
