//! Self-contained HTML Convert-Bench report: dark theme, inline CSS,
//! row of five (original / box-blur / nearest / kanso_pre_cleanup / kanso_m5) per fixture with
//! pixelated rendering and a checkerboard behind transparent pixels,
//! plus a debug layer row (flattened, edge map, importance map, palette
//! swatches) for the Kanso run, and a fifth semantic-simulation figure on
//! foliage_landscape (Milestone 6). Images are embedded as base64 PNG data
//! URIs so the report needs no server.

use std::io::Cursor;
use std::path::Path;

use image::ImageEncoder;
use kanso_core::{DebugArtifacts, Grid, Srgb8};

use crate::baselines::sample_nearest;
use crate::fixtures::ManifestEntry;
use crate::metrics::MetricSet;

/// One fixture's inputs, all runner outputs with their metrics, and the
/// Kanso debug artifacts for the debug layer row.
pub struct BenchRow {
    pub entry: ManifestEntry,
    pub original: Grid<Srgb8>,
    pub box_blur: Grid<Srgb8>,
    pub nearest: Grid<Srgb8>,
    pub kanso: Grid<Srgb8>,
    /// Stages 1–4 only (Stage 4 output, before refinement/cleanup).
    pub pre_cleanup: Grid<Srgb8>,
    pub box_metrics: MetricSet,
    pub nearest_metrics: MetricSet,
    pub kanso_metrics: MetricSet,
    pub pre_cleanup_metrics: MetricSet,
    /// Milestone 6 semantic-simulation output (ground-truth maps);
    /// `None` on fixtures without an oracle map builder.
    pub semantic: Option<Grid<Srgb8>>,
    pub semantic_metrics: Option<MetricSet>,
    /// Stage 4 palette, rendered as swatch chips in the debug row.
    pub kanso_palette: Vec<Srgb8>,
    /// Full debug artifacts (flattened / edge / importance thumbnails).
    pub kanso_debug: Option<Box<DebugArtifacts>>,
}

/// RFC 4648 base64 alphabet (standard, with padding).
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode bytes as base64 with padding.
fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | b2 as u32;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Escape the five HTML-special characters for safe interpolation.
fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

/// Percent metrics are printed with two decimals (100.00-style scale).
fn fmt2(v: f32) -> String {
    format!("{v:.2}")
}

/// Optional metric cell: `—` when the runner does not apply to this
/// fixture (semantic-simulation is foliage-only).
fn fmt_opt(v: Option<f32>) -> String {
    match v {
        Some(x) => fmt2(x),
        None => "—".to_string(),
    }
}

/// Visualise a `[0,1]` f32 map (edge/importance) as an opaque grayscale
/// grid: 0 → black, 1 → white, clamped defensively.
pub(crate) fn gray_viz(map: &Grid<f32>) -> Grid<Srgb8> {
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

/// Visualise a bool mask (protection) as black/white.
pub(crate) fn bool_viz(map: &Grid<bool>) -> Grid<Srgb8> {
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

/// Render a palette as inline HTML swatch chips with hex labels.
fn palette_swatches(palette: &[Srgb8]) -> String {
    let mut html = String::from("<div class=\"swatches\">\n");
    for c in palette {
        html.push_str(&format!(
            "<span class=\"swatch\" style=\"background:#{:02X}{:02X}{:02X}\" title=\"#{:02X}{:02X}{:02X}\"></span>\n",
            c.r, c.g, c.b, c.r, c.g, c.b
        ));
    }
    html.push_str("</div>\n");
    html
}

/// Encode a grid as a `data:image/png;base64,...` URI. PNG encoding of a
/// consistent grid cannot fail in practice; on the unexpected error path we
/// fall back to a 1x1 transparent PNG so the report still renders.
fn png_data_uri(grid: &Grid<Srgb8>) -> String {
    let encode = |img: &image::RgbaImage| -> Option<Vec<u8>> {
        let mut cursor = Cursor::new(Vec::new());
        image::codecs::png::PngEncoder::new(&mut cursor)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgba8,
            )
            .ok()?;
        Some(cursor.into_inner())
    };
    let img = crate::fixtures::grid_to_image(grid);
    let bytes = encode(&img).unwrap_or_else(|| {
        let tiny = image::RgbaImage::new(1, 1);
        encode(&tiny).unwrap_or_default()
    });
    format!("data:image/png;base64,{}", base64_encode(&bytes))
}

/// Write `out_dir/index.html` summarizing every row. Creates `out_dir`
/// recursively first.
pub fn write_report(out_dir: &Path, rows: &[BenchRow]) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;

    let mut html = String::new();
    html.push_str(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <title>Kanso Convert-Bench Report</title>\n<style>\n\
         body{background:#111418;color:#e6edf3;font-family:ui-monospace,Menlo,Consolas,monospace;margin:2rem}\n\
         h1{font-size:1.4rem} h2{font-size:1.1rem;margin-top:2.5rem}\n\
         .meta{color:#9aa7b4} table{border-collapse:collapse;margin:1rem 0}\n\
         th,td{border:1px solid #2b333c;padding:.3rem .6rem;text-align:right}\n\
         th:first-child,td:first-child{text-align:left}\n\
         .triptych{display:flex;gap:1.5rem;flex-wrap:wrap;align-items:flex-start}\n\
         figure{margin:0} figcaption{margin-top:.4rem;color:#9aa7b4}\n\
         img.pixelated{image-rendering:pixelated;border:1px solid #2b333c}\n\
         .checkerboard{background:conic-gradient(#3a3f46 25%,#22262c 0 50%,#3a3f46 0 75%,#22262c 0);background-size:16px 16px}\n\
         .swatches{display:flex;flex-wrap:wrap;gap:2px;max-width:384px}\n\
         .swatch{display:inline-block;width:22px;height:22px;border:1px solid #2b333c}\n\
         </style>\n</head>\n<body>\n<h1>Kanso Convert-Bench Report</h1>\n\
         <p class=\"meta\">Milestone 6: Naive Box-Blur vs Nearest Neighbor vs Kanso Pre-Cleanup (S1-4) vs Kanso M5 (S1-6) vs Kanso Semantic-Sim (ground-truth oracle maps, foliage_landscape only), \
         measured against calibrated references. See ARCHITECTURE.md section 4 for metric definitions.</p>\n",
    );

    for row in rows {
        let e = &row.entry;
        html.push_str(&format!(
            "<h2>{}</h2>\n<p class=\"meta\">{} | target {}x{} | palette {} | {}</p>\n",
            escape_html(&e.id),
            escape_html(&e.category),
            e.target_width,
            e.target_height,
            e.palette_size,
            escape_html(&e.description),
        ));

        html.push_str(
            "<table>\n<tr><th>Metric</th><th>Naive Box-Blur</th><th>Nearest Neighbor</th><th>Kanso Pre-Cleanup (S1-4)</th><th>Kanso M5 (S1-6)</th><th>Kanso Semantic-Sim (GT oracle)</th></tr>\n",
        );
        let sem = row.semantic_metrics.as_ref();
        // (name, box, nearest, pre-cleanup, kanso, semantic?)
        type MetricRow = (&'static str, f32, f32, f32, f32, Option<f32>);
        let metric_rows: [MetricRow; 7] = [
            (
                "Silhouette IoU",
                row.box_metrics.silhouette_iou,
                row.nearest_metrics.silhouette_iou,
                row.pre_cleanup_metrics.silhouette_iou,
                row.kanso_metrics.silhouette_iou,
                sem.map(|m| m.silhouette_iou),
            ),
            (
                "Importance-Weighted DeltaE (Oklab)",
                row.box_metrics.weighted_delta_e,
                row.nearest_metrics.weighted_delta_e,
                row.pre_cleanup_metrics.weighted_delta_e,
                row.kanso_metrics.weighted_delta_e,
                sem.map(|m| m.weighted_delta_e),
            ),
            (
                "Stray-Pixel Ratio (%)",
                row.box_metrics.stray_pixel_ratio,
                row.nearest_metrics.stray_pixel_ratio,
                row.pre_cleanup_metrics.stray_pixel_ratio,
                row.kanso_metrics.stray_pixel_ratio,
                sem.map(|m| m.stray_pixel_ratio),
            ),
            (
                "Jaggy Density (%)",
                row.box_metrics.jaggy_density,
                row.nearest_metrics.jaggy_density,
                row.pre_cleanup_metrics.jaggy_density,
                row.kanso_metrics.jaggy_density,
                sem.map(|m| m.jaggy_density),
            ),
            (
                "Anti-Blur Index ABSI (%)",
                row.box_metrics.anti_blur_index,
                row.nearest_metrics.anti_blur_index,
                row.pre_cleanup_metrics.anti_blur_index,
                row.kanso_metrics.anti_blur_index,
                sem.map(|m| m.anti_blur_index),
            ),
            (
                "Palette Utilization (%)",
                row.box_metrics.palette_utilization,
                row.nearest_metrics.palette_utilization,
                row.pre_cleanup_metrics.palette_utilization,
                row.kanso_metrics.palette_utilization,
                sem.map(|m| m.palette_utilization),
            ),
            (
                "Median Runtime (ms)",
                row.box_metrics.median_runtime_ms,
                row.nearest_metrics.median_runtime_ms,
                row.pre_cleanup_metrics.median_runtime_ms,
                row.kanso_metrics.median_runtime_ms,
                sem.map(|m| m.median_runtime_ms),
            ),
        ];
        for (name, bv, nv, pv, kv, sv) in metric_rows {
            html.push_str(&format!(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>\n",
                escape_html(name),
                fmt2(bv),
                fmt2(nv),
                fmt2(pv),
                fmt2(kv),
                fmt_opt(sv)
            ));
        }
        html.push_str("</table>\n");

        let original_thumb = sample_nearest(&row.original, 256, 256);
        html.push_str("<div class=\"triptych\">\n");
        html.push_str(&format!(
            "<figure><img class=\"pixelated checkerboard\" width=\"256\" src=\"{}\" alt=\"Original\">\
             <figcaption>Original</figcaption></figure>\n",
            png_data_uri(&original_thumb)
        ));
        html.push_str(&format!(
            "<figure><img class=\"pixelated checkerboard\" width=\"384\" src=\"{}\" alt=\"Naive Box-Blur\">\
             <figcaption>Naive Box-Blur</figcaption></figure>\n",
            png_data_uri(&row.box_blur)
        ));
        html.push_str(&format!(
            "<figure><img class=\"pixelated checkerboard\" width=\"384\" src=\"{}\" alt=\"Nearest Neighbor\">\
             <figcaption>Nearest Neighbor</figcaption></figure>\n",
            png_data_uri(&row.nearest)
        ));
        html.push_str(&format!(
            "<figure><img class=\"pixelated checkerboard\" width=\"384\" src=\"{}\" alt=\"Kanso Pre-Cleanup\">\
             <figcaption>Kanso Pre-Cleanup (S1-4)</figcaption></figure>\n",
            png_data_uri(&row.pre_cleanup)
        ));
        html.push_str(&format!(
            "<figure><img class=\"pixelated checkerboard\" width=\"384\" src=\"{}\" alt=\"Kanso M5\">\
             <figcaption><strong>Kanso M5</strong></figcaption></figure>\n",
            png_data_uri(&row.kanso)
        ));
        if let Some(sem_out) = &row.semantic {
            html.push_str(&format!(
                "<figure><img class=\"pixelated checkerboard\" width=\"384\" src=\"{}\" alt=\"Kanso Semantic-Sim\">\
                 <figcaption><strong>Kanso Semantic-Sim (ground-truth maps)</strong></figcaption></figure>\n",
                png_data_uri(sem_out)
            ));
        }
        html.push_str("</div>\n");

        // Debug layer row: flattened / edge / importance / protection /
        // pre-cleanup / final + palette swatches.
        if let Some(dbg) = &row.kanso_debug {
            let flat_thumb = sample_nearest(&dbg.flattened_rgba, 256, 256);
            let edge_thumb = sample_nearest(&gray_viz(&dbg.edge_map), 256, 256);
            let imp_thumb = sample_nearest(&gray_viz(&dbg.importance_map), 256, 256);
            let prot_thumb = sample_nearest(&bool_viz(&dbg.protection_mask), 256, 256);
            let preclean_thumb = sample_nearest(&dbg.pre_cleanup_rgba, 256, 256);
            let final_thumb = sample_nearest(&row.kanso, 256, 256);
            html.push_str(
                "<p class=\"meta\">Debug layers (Kanso M5):</p>\n<div class=\"triptych\">\n",
            );
            html.push_str(&format!(
                "<figure><img class=\"pixelated checkerboard\" width=\"256\" src=\"{}\" alt=\"Flattened\">\
                 <figcaption>Flattened (Stage 1)</figcaption></figure>\n",
                png_data_uri(&flat_thumb)
            ));
            html.push_str(&format!(
                "<figure><img class=\"pixelated\" width=\"256\" src=\"{}\" alt=\"Edge Map\">\
                 <figcaption>Edge Map (Stage 2)</figcaption></figure>\n",
                png_data_uri(&edge_thumb)
            ));
            html.push_str(&format!(
                "<figure><img class=\"pixelated\" width=\"256\" src=\"{}\" alt=\"Importance Map\">\
                 <figcaption>Importance Map (Stage 2)</figcaption></figure>\n",
                png_data_uri(&imp_thumb)
            ));
            html.push_str(&format!(
                "<figure><img class=\"pixelated\" width=\"256\" src=\"{}\" alt=\"Protection Mask\">\
                 <figcaption>Protection Mask (Stage 6)</figcaption></figure>\n",
                png_data_uri(&prot_thumb)
            ));
            html.push_str(&format!(
                "<figure><img class=\"pixelated checkerboard\" width=\"256\" src=\"{}\" alt=\"Pre-Cleanup\">\
                 <figcaption>Pre-Cleanup (after S5)</figcaption></figure>\n",
                png_data_uri(&preclean_thumb)
            ));
            html.push_str(&format!(
                "<figure><img class=\"pixelated checkerboard\" width=\"256\" src=\"{}\" alt=\"Final M5\">\
                 <figcaption>Final M5 (S1-6)</figcaption></figure>\n",
                png_data_uri(&final_thumb)
            ));
            html.push_str(&format!(
                "<figure><figcaption>Palette ({})</figcaption>{}</figure>\n",
                row.kanso_palette.len(),
                palette_swatches(&row.kanso_palette)
            ));
            html.push_str("</div>\n");
        }
    }

    html.push_str("</body>\n</html>\n");
    std::fs::write(out_dir.join("index.html"), html)
        .map_err(|e| format!("cannot write {}: {e}", out_dir.join("index.html").display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_rfc4648_vectors() {
        // RFC 4648 section 10 test vectors.
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn escape_html_cases() {
        assert_eq!(escape_html("plain"), "plain");
        assert_eq!(escape_html("<a & b>"), "&lt;a &amp; b&gt;");
        assert_eq!(escape_html("\"x\" 'y'"), "&quot;x&quot; &#39;y&#39;");
        assert_eq!(escape_html("&lt;"), "&amp;lt;");
    }
}
