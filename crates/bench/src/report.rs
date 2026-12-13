//! Self-contained HTML Convert-Bench report: dark theme, inline CSS,
//! triptych (original / box-blur / nearest) per fixture with pixelated
//! rendering and a checkerboard behind transparent pixels. Images are
//! embedded as base64 PNG data URIs so the report needs no server.

use std::io::Cursor;
use std::path::Path;

use image::ImageEncoder;
use kanso_core::{Grid, Srgb8};

use crate::baselines::sample_nearest;
use crate::fixtures::ManifestEntry;
use crate::metrics::MetricSet;

/// One fixture's inputs and both baseline outputs with their metrics.
pub struct BenchRow {
    pub entry: ManifestEntry,
    pub original: Grid<Srgb8>,
    pub box_blur: Grid<Srgb8>,
    pub nearest: Grid<Srgb8>,
    pub box_metrics: MetricSet,
    pub nearest_metrics: MetricSet,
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
         </style>\n</head>\n<body>\n<h1>Kanso Convert-Bench Report</h1>\n\
         <p class=\"meta\">Milestone 1 baselines: Naive Box-Blur vs Nearest Neighbor. \
         See ARCHITECTURE.md section 4 for metric definitions.</p>\n",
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
            "<table>\n<tr><th>Metric</th><th>Naive Box-Blur</th><th>Nearest Neighbor</th></tr>\n",
        );
        let metric_rows: [(&str, f32, f32); 6] = [
            (
                "Silhouette IoU",
                row.box_metrics.silhouette_iou,
                row.nearest_metrics.silhouette_iou,
            ),
            (
                "Importance-Weighted DeltaE (Oklab)",
                row.box_metrics.weighted_delta_e,
                row.nearest_metrics.weighted_delta_e,
            ),
            (
                "Stray-Pixel Ratio (%)",
                row.box_metrics.stray_pixel_ratio,
                row.nearest_metrics.stray_pixel_ratio,
            ),
            (
                "Jaggy Density (%)",
                row.box_metrics.jaggy_density,
                row.nearest_metrics.jaggy_density,
            ),
            (
                "Anti-Blur Index ABSI (%)",
                row.box_metrics.anti_blur_index,
                row.nearest_metrics.anti_blur_index,
            ),
            (
                "Median Runtime (ms)",
                row.box_metrics.median_runtime_ms,
                row.nearest_metrics.median_runtime_ms,
            ),
        ];
        for (name, bv, nv) in metric_rows {
            html.push_str(&format!(
                "<tr><td>{}</td><td>{}</td><td>{}</td></tr>\n",
                escape_html(name),
                fmt2(bv),
                fmt2(nv)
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
        html.push_str("</div>\n");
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
