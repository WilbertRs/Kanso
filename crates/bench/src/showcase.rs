//! Milestone 6 showcase generator: deterministic comparison strips for
//! the README (`docs/assets/`), built entirely with the bench's own
//! runners so the visuals always match the published numbers.
//!
//! * `hero_comparison.png` — Original | Box Blur | Nearest | Kanso M5 |
//!   Kanso Semantic-Sim (ground-truth maps) on `foliage_landscape`, plus
//!   the same row minus semantic on `gradient_silhouette`.
//! * `debug_layers.png` — Flattened → Edge → Importance → Protection →
//!   Final from the foliage Kanso debug run.
//!
//! Panels are the bench's 64×64 outputs integer-upscaled 4× (256 px)
//! with 28 px label bands (hand-rolled 5×7 bitmap font, scale 2).
//! Total budget: < 400 KB for both files (printed at generation time).

use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::ImageEncoder;
use kanso_core::{Grid, Srgb8};

use crate::baselines::{naive_box_blur, nearest_neighbor, sample_nearest};
use crate::fixtures::load_grid;
use crate::report::{bool_viz, gray_viz};
use crate::semantic::foliage_ground_truth_maps;

const TARGET: u32 = 64;
const PALETTE: u32 = 16;
const PANEL: u32 = 256; // TARGET * 4
const LABEL_H: u32 = 28;
const GAP: u32 = 8;
const BG: Srgb8 = Srgb8 {
    r: 17,
    g: 20,
    b: 24,
    a: 255,
};
const LABEL_FG: Srgb8 = Srgb8 {
    r: 230,
    g: 237,
    b: 243,
    a: 255,
};
const LABEL_SCALE: u32 = 2;
// 5x7 bitmap glyphs, column-major bitmasks (bit 6 = top row — derived
// from explicit 7-row patterns; verified visually in QA). Only the glyphs
// the showcase labels need are included; anything else renders as a space.
const GLYPHS: &[(&str, [u8; 5])] = &[
    ("-", [8, 8, 8, 8, 8]),
    ("0", [62, 73, 81, 97, 62]),
    ("1", [0, 32, 127, 0, 0]),
    ("2", [35, 69, 73, 73, 49]),
    ("5", [114, 81, 81, 81, 78]),
    ("A", [63, 72, 72, 72, 63]),
    ("B", [127, 73, 73, 73, 54]),
    ("C", [62, 65, 65, 65, 65]),
    ("D", [127, 65, 65, 65, 62]),
    ("E", [127, 73, 73, 73, 65]),
    ("F", [127, 72, 72, 72, 64]),
    ("G", [62, 65, 73, 73, 79]),
    ("I", [65, 65, 127, 65, 65]),
    ("K", [127, 8, 20, 34, 65]),
    ("L", [127, 1, 1, 1, 1]),
    ("M", [127, 32, 24, 32, 127]),
    ("N", [127, 32, 16, 8, 127]),
    ("O", [62, 65, 65, 65, 62]),
    ("P", [127, 72, 72, 72, 48]),
    ("R", [127, 72, 76, 74, 49]),
    ("S", [49, 73, 73, 73, 70]),
    ("T", [64, 64, 127, 64, 64]),
    ("U", [126, 1, 1, 1, 126]),
    ("X", [65, 34, 28, 34, 65]),
    ("Y", [96, 16, 15, 16, 96]),
];

fn glyph(ch: char) -> Option<[u8; 5]> {
    GLYPHS
        .iter()
        .find(|(c, _)| c.starts_with(ch))
        .map(|(_, g)| *g)
}

/// Pixel width of `text` at the given scale (5px glyph + 1px tracking).
fn text_width(text: &str, scale: u32) -> u32 {
    if text.is_empty() {
        0
    } else {
        (text.chars().count() as u32 * 6 - 1) * scale
    }
}

/// Draw `text` (uppercase ASCII) into `grid` at (x, y); clipped safely.
fn draw_text(grid: &mut Grid<Srgb8>, x: u32, y: u32, text: &str, scale: u32) {
    let mut cx = x;
    for ch in text.chars() {
        if let Some(cols) = glyph(ch) {
            for (ci, col) in cols.iter().enumerate() {
                for row in 0..7u32 {
                    // Bit 6 = top row (see GLYPHS comment).
                    if col & (1 << (6 - row)) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let px = cx + ci as u32 * scale + dx;
                                let py = y + row * scale + dy;
                                if px < grid.width && py < grid.height {
                                    let i = grid.idx(px, py);
                                    grid.data[i] = LABEL_FG;
                                }
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn blank(w: u32, h: u32) -> Grid<Srgb8> {
    Grid::new(w, h, BG).expect("grid dims validated")
}

/// One labelled panel: image (PANEL×PANEL) below a LABEL_H band.
fn panel(image: &Grid<Srgb8>, label: &str) -> Grid<Srgb8> {
    let mut g = blank(PANEL, PANEL + LABEL_H);
    // Image occupies the lower PANEL rows (sampled/constructed to fit).
    let img = if image.width == PANEL && image.height == PANEL {
        image.clone()
    } else {
        sample_nearest(image, PANEL, PANEL)
    };
    for y in 0..PANEL {
        for x in 0..PANEL {
            let si = img.idx(x, y);
            let di = g.idx(x, y + LABEL_H);
            g.data[di] = img.data[si];
        }
    }
    // Centred label in the band.
    let tw = text_width(label, LABEL_SCALE);
    let tx = (PANEL.saturating_sub(tw)) / 2;
    let ty = (LABEL_H.saturating_sub(7 * LABEL_SCALE)) / 2;
    draw_text(&mut g, tx, ty, label, LABEL_SCALE);
    g
}

fn hstack(panels: &[Grid<Srgb8>]) -> Grid<Srgb8> {
    let n = panels.len() as u32;
    let w = n * PANEL + (n - 1) * GAP;
    let h = PANEL + LABEL_H;
    let mut out = blank(w, h);
    for (i, p) in panels.iter().enumerate() {
        let ox = i as u32 * (PANEL + GAP);
        for y in 0..h.min(p.height) {
            for x in 0..PANEL.min(p.width) {
                let si = p.idx(x, y);
                let di = out.idx(ox + x, y);
                out.data[di] = p.data[si];
            }
        }
    }
    out
}

fn vstack(rows: &[Grid<Srgb8>]) -> Grid<Srgb8> {
    let w = rows.iter().map(|r| r.width).max().unwrap_or(0);
    let h: u32 = rows.iter().map(|r| r.height).sum::<u32>() + GAP * (rows.len() as u32 - 1);
    let mut out = blank(w, h);
    let mut oy = 0u32;
    for r in rows {
        for y in 0..r.height {
            for x in 0..r.width {
                let si = r.idx(x, y);
                let di = out.idx(x, y + oy);
                out.data[di] = r.data[si];
            }
        }
        oy += r.height + GAP;
    }
    out
}

fn up4(g: &Grid<Srgb8>) -> Grid<Srgb8> {
    sample_nearest(g, g.width * 4, g.height * 4)
}

fn kanso_convert(
    src: &Grid<Srgb8>,
    maps: &kanso_core::ExternalMaps,
) -> Result<kanso_core::ConvertResult, String> {
    let mut cfg = kanso_core::PipelineConfig::from_profile(kanso_core::Profile::PhotoAbstract);
    cfg.target_width = Some(TARGET);
    cfg.target_height = Some(TARGET);
    cfg.palette_size = PALETTE;
    cfg.debug = true;
    kanso_core::convert(src, &cfg, maps).map_err(|e| e.to_string())
}

fn write_png(grid: &Grid<Srgb8>, path: &Path) -> Result<usize, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let img = crate::fixtures::grid_to_image(grid);
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut cursor = Cursor::new(&mut buf);
        image::codecs::png::PngEncoder::new_with_quality(
            &mut cursor,
            image::codecs::png::CompressionType::Fast,
            image::codecs::png::FilterType::Adaptive,
        )
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("cannot encode {}: {e}", path.display()))?;
    }
    std::fs::write(path, &buf).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(buf.len())
}

/// Generate both showcase strips into `out_dir`. Returns (path, bytes)
/// per file, in writing order.
pub fn generate(fixtures_dir: &Path, out_dir: &Path) -> Result<Vec<(PathBuf, usize)>, String> {
    let mut written = Vec::new();

    // --- Row builders ------------------------------------------------------
    let foliage = load_grid(&fixtures_dir.join("foliage_landscape.png"))?;
    let gradient = load_grid(&fixtures_dir.join("gradient_silhouette.png"))?;

    // Foliage: pure-math + semantic-sim results (debug run reused below).
    let fol_pure = kanso_convert(&foliage, &kanso_core::ExternalMaps::default())?;
    let fol_sem = kanso_convert(&foliage, &foliage_ground_truth_maps())?;
    let fol_debug = fol_pure.debug.clone().ok_or("debug artifacts missing")?;

    let foliage_row = hstack(&[
        panel(&sample_nearest(&foliage, PANEL, PANEL), "ORIGINAL"),
        panel(
            &up4(&naive_box_blur(&foliage, TARGET, TARGET, PALETTE)),
            "BOX BLUR",
        ),
        panel(
            &up4(&nearest_neighbor(&foliage, TARGET, TARGET, PALETTE)),
            "NEAREST",
        ),
        panel(&up4(&fol_pure.pixels), "KANSO M5"),
        panel(&up4(&fol_sem.pixels), "SEMANTIC-SIM"),
    ]);

    let grad_pure = kanso_convert(&gradient, &kanso_core::ExternalMaps::default())?;
    let gradient_row = hstack(&[
        panel(&sample_nearest(&gradient, PANEL, PANEL), "ORIGINAL"),
        panel(
            &up4(&naive_box_blur(&gradient, TARGET, TARGET, PALETTE)),
            "BOX BLUR",
        ),
        panel(
            &up4(&nearest_neighbor(&gradient, TARGET, TARGET, PALETTE)),
            "NEAREST",
        ),
        panel(&up4(&grad_pure.pixels), "KANSO M5"),
        panel(&blank(PANEL, PANEL), ""),
    ]);

    let hero = vstack(&[foliage_row, gradient_row]);
    let hero_path = out_dir.join("hero_comparison.png");
    let n = write_png(&hero, &hero_path)?;
    written.push((hero_path, n));

    // --- Debug layers strip (foliage, pure-math run) -----------------------
    let layers = hstack(&[
        panel(
            &up4(&sample_nearest(&fol_debug.flattened_rgba, TARGET, TARGET)),
            "FLATTENED",
        ),
        panel(
            &up4(&sample_nearest(
                &gray_viz(&fol_debug.edge_map),
                TARGET,
                TARGET,
            )),
            "EDGE",
        ),
        panel(
            &up4(&sample_nearest(
                &gray_viz(&fol_debug.importance_map),
                TARGET,
                TARGET,
            )),
            "IMPORTANCE",
        ),
        panel(
            &up4(&sample_nearest(
                &bool_viz(&fol_debug.protection_mask),
                TARGET,
                TARGET,
            )),
            "PROTECTION",
        ),
        panel(&up4(&fol_pure.pixels), "FINAL"),
    ]);
    let layers_path = out_dir.join("debug_layers.png");
    let n = write_png(&layers, &layers_path)?;
    written.push((layers_path, n));

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_renders_and_unknown_is_space() {
        let mut g = blank(80, 20);
        draw_text(&mut g, 0, 0, "KANSO", LABEL_SCALE);
        assert!(g.data.contains(&LABEL_FG), "label glyphs must draw pixels");
        assert!(text_width("KANSO", LABEL_SCALE) > 0);
        assert_eq!(text_width("", LABEL_SCALE), 0);
        // Unknown glyph (e.g. lowercase/emoji) consumes tracking width only.
        let mut g2 = blank(40, 20);
        draw_text(&mut g2, 0, 0, "?", LABEL_SCALE);
        assert!(g2.data.iter().all(|p| *p == BG));
    }

    #[test]
    fn panel_and_stack_dims() {
        let p = panel(&blank(PANEL, PANEL), "FINAL");
        assert_eq!((p.width, p.height), (PANEL, PANEL + LABEL_H));
        let row = hstack(&[p.clone(), p.clone()]);
        assert_eq!(row.width, 2 * PANEL + GAP);
        let col = vstack(&[row.clone(), row]);
        assert_eq!(col.height, 2 * (PANEL + LABEL_H) + GAP);
    }
}
