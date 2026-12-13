//! Synthetic Convert-Bench fixtures: deterministic 512x512 torture images
//! plus a JSON manifest. Every generator is a pure function of pixel
//! coordinates (pixel centers at `x + 0.5`), so regeneration is bit-identical
//! on every machine with no RNG at all.

use std::path::Path;

use kanso_core::{Grid, Oklab, Srgb8};
use serde::{Deserialize, Serialize};

/// Edge length of every generated fixture, in pixels. 512 keeps the
/// 1-3px torture features (and 4x4 supersampling in the alpha star) crisp
/// while staying cheap to generate and downsample in tests.
const SIZE: u32 = 512;

/// One row of `fixtures/manifest.json`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ManifestEntry {
    pub id: String,
    pub file: String,
    pub category: String,
    pub width: u32,
    pub height: u32,
    pub target_width: u32,
    pub target_height: u32,
    pub palette_size: u32,
    pub description: String,
}

/// The 4 canonical Milestone-1 fixtures.
pub fn entries() -> Vec<ManifestEntry> {
    vec![
        ManifestEntry {
            id: "diag_lines".to_string(),
            file: "diag_lines.png".to_string(),
            category: "synthetic-torture".to_string(),
            width: SIZE,
            height: SIZE,
            target_width: 64,
            target_height: 64,
            palette_size: 16,
            description:
                "1-3px diagonal polarity lines: dark-on-light and light-on-dark diagonals plus crosshatch in four quadrants"
                    .to_string(),
        },
        ManifestEntry {
            id: "concentric_rings".to_string(),
            file: "concentric_rings.png".to_string(),
            category: "synthetic-torture".to_string(),
            width: SIZE,
            height: SIZE,
            target_width: 64,
            target_height: 64,
            palette_size: 16,
            description:
                "concentric rings with white separators, a red triangle and a teal/violet hexagon badge"
                    .to_string(),
        },
        ManifestEntry {
            id: "gradient_silhouette".to_string(),
            file: "gradient_silhouette.png".to_string(),
            category: "synthetic-torture".to_string(),
            width: SIZE,
            height: SIZE,
            target_width: 64,
            target_height: 64,
            palette_size: 16,
            description:
                "sunset Oklab gradient plus navy silhouette character with 2px eye highlights"
                    .to_string(),
        },
        ManifestEntry {
            id: "alpha_sprite_star".to_string(),
            file: "alpha_sprite_star.png".to_string(),
            category: "synthetic-alpha".to_string(),
            width: SIZE,
            height: SIZE,
            target_width: 64,
            target_height: 64,
            palette_size: 16,
            description:
                "transparent background AA star with supersampled alpha edges and dark outline ring"
                    .to_string(),
        },
    ]
}

/// Load `manifest.json` from `dir`.
pub fn load_manifest(dir: &Path) -> Result<Vec<ManifestEntry>, String> {
    let path = dir.join("manifest.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("cannot parse {}: {e}", path.display()))
}

/// Return manifest entries when a parseable manifest and all of its PNG
/// files already exist; otherwise regenerate everything.
pub fn ensure_fixtures(dir: &Path) -> Result<Vec<ManifestEntry>, String> {
    if let Ok(loaded) = load_manifest(dir) {
        if !loaded.is_empty() && loaded.iter().all(|e| dir.join(&e.file).exists()) {
            return Ok(loaded);
        }
    }
    generate_all(dir)
}

/// (Re)generate every fixture PNG and `manifest.json` into `dir`.
pub fn generate_all(dir: &Path) -> Result<Vec<ManifestEntry>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let all = entries();
    for entry in &all {
        let grid = match entry.id.as_str() {
            "diag_lines" => diag_lines(),
            "concentric_rings" => concentric_rings(),
            "gradient_silhouette" => gradient_silhouette(),
            "alpha_sprite_star" => alpha_sprite_star(),
            other => return Err(format!("unknown fixture id: {other}")),
        };
        let path = dir.join(&entry.file);
        grid_to_image(&grid)
            .save(&path)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    let mut manifest = serde_json::to_string_pretty(&all)
        .map_err(|e| format!("cannot serialize manifest: {e}"))?;
    manifest.push('\n');
    std::fs::write(dir.join("manifest.json"), manifest)
        .map_err(|e| format!("cannot write manifest.json: {e}"))?;
    Ok(all)
}

/// Load a PNG (or any `image`-supported file) as a straight-alpha RGBA grid.
pub fn load_grid(path: &Path) -> Result<Grid<Srgb8>, String> {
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

/// Convert a grid to an `image::RgbaImage` with straight alpha. Built with
/// `put_pixel` so dimensions mismatch their buffer by construction cannot
/// panic; a 0-area grid yields a 0x0 image.
pub fn grid_to_image(grid: &Grid<Srgb8>) -> image::RgbaImage {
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

/// Even-odd point-in-polygon test for a point at pixel-center coordinates.
/// Shared by the ring badges, the silhouette character and the alpha star.
fn point_in_polygon(px: f32, py: f32, verts: &[(f32, f32)]) -> bool {
    let n = verts.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = verts[i];
        let (xj, yj) = verts[j];
        // Only edges straddling the horizontal ray at py can toggle the parity.
        if (yi > py) != (yj > py) {
            let x_cross = xi + (py - yi) * (xj - xi) / (yj - yi);
            if px < x_cross {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Vertices of a regular polygon; `start_deg` is the first vertex angle.
fn regular_polygon(cx: f32, cy: f32, radius: f32, sides: usize, start_deg: f32) -> Vec<(f32, f32)> {
    (0..sides)
        .map(|i| {
            let ang = (start_deg + i as f32 * 360.0 / sides as f32).to_radians();
            (cx + radius * ang.cos(), cy + radius * ang.sin())
        })
        .collect()
}

/// 5-point star vertices alternating outer/inner radius, first point up.
fn star_polygon(cx: f32, cy: f32, outer: f32, inner: f32) -> Vec<(f32, f32)> {
    (0..10)
        .map(|i| {
            let ang = (-90.0 + i as f32 * 36.0).to_radians();
            let r = if i % 2 == 0 { outer } else { inner };
            (cx + r * ang.cos(), cy + r * ang.sin())
        })
        .collect()
}

/// Build a 512x512 grid by evaluating `f` at every pixel center.
fn build_grid<F: FnMut(f32, f32, u32, u32) -> Srgb8>(mut f: F) -> Grid<Srgb8> {
    let mut data = Vec::with_capacity((SIZE * SIZE) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            data.push(f(x as f32 + 0.5, y as f32 + 0.5, x, y));
        }
    }
    Grid::from_vec(SIZE, SIZE, data)
        .unwrap_or_else(|_| Grid::new(SIZE, SIZE, Srgb8::TRANSPARENT).expect("grid dims validated"))
}

/// True when the point lies within `width` of a diagonal stripe of the given
/// `spacing` (both measured in pixels along the diagonal axis). `slope > 0`
/// uses `px + py` (down-right stripes), `slope <= 0` uses `px - py`.
/// Widths are half-widths: a nominal 1px line uses 0.75, 2px uses 1.5,
/// 3px uses 2.25, so the rendered line is roughly the nominal thickness.
fn diag(px: f32, py: f32, spacing: f32, width: f32, slope: i32) -> bool {
    let axis = if slope > 0 { px + py } else { px - py };
    let v = axis.rem_euclid(spacing);
    v.min(spacing - v) < width
}

/// Four-quadrant diagonal polarity torture test.
pub fn diag_lines() -> Grid<Srgb8> {
    let dark = Srgb8::rgb(26, 26, 34);
    let light = Srgb8::rgb(237, 230, 214);
    build_grid(|px, py, x, y| {
        if x < 256 && y < 256 {
            // Top-left: 1px dark diagonals on light, spacing 16.
            if diag(px, py, 16.0, 0.75, 1) {
                dark
            } else {
                light
            }
        } else if x >= 256 && y < 256 {
            // Top-right: 2px light diagonals on dark, slope -1, spacing 24.
            if diag(px, py, 24.0, 1.5, -1) {
                light
            } else {
                dark
            }
        } else if x < 256 {
            // Bottom-left: both-slope 1px dark crosshatch on light, spacing 20.
            if diag(px, py, 20.0, 0.75, 1) || diag(px, py, 20.0, 0.75, -1) {
                dark
            } else {
                light
            }
        } else {
            // Bottom-right: 3px light diagonals on dark, spacing 36.
            if diag(px, py, 36.0, 2.25, 1) {
                light
            } else {
                dark
            }
        }
    })
}

/// Concentric navy/amber rings with white separators plus polygon badges.
pub fn concentric_rings() -> Grid<Srgb8> {
    let navy = Srgb8::rgb(20, 33, 61);
    let amber = Srgb8::rgb(252, 163, 17);
    let separator = Srgb8::rgb(245, 240, 225);
    let red = Srgb8::rgb(214, 40, 57);
    let teal = Srgb8::rgb(0, 150, 136);
    let violet = Srgb8::rgb(83, 53, 130);
    // Ring period: 42px alternates two saturated hues with a 2px separator
    // so the downsampled 64x64 target still shows distinct bands.
    let period = 42.0f32;
    let triangle: [(f32, f32); 3] = [(36.0, 476.0), (150.0, 476.0), (93.0, 380.0)];
    let hex_outer = regular_polygon(420.0, 428.0, 56.0, 6, 0.0);
    let hex_inner = regular_polygon(420.0, 428.0, 44.0, 6, 0.0);
    build_grid(|px, py, _, _| {
        let dx = px - 256.0;
        let dy = py - 256.0;
        let r = (dx * dx + dy * dy).sqrt();
        let band = (r / period).floor() as i32;
        let mut c = if band.rem_euclid(2) == 0 { amber } else { navy };
        if r.rem_euclid(period) < 2.0 {
            c = separator;
        }
        // Polygon badges are drawn last so they occlude the rings.
        if point_in_polygon(px, py, &triangle) {
            c = red;
        } else if point_in_polygon(px, py, &hex_outer) {
            c = if point_in_polygon(px, py, &hex_inner) {
                violet
            } else {
                teal
            };
        }
        c
    })
}

/// Sunset Oklab gradient, ground shadow and a navy character whose 2x2 eye
/// highlights must survive cleanup (protection-mask torture case).
pub fn gradient_silhouette() -> Grid<Srgb8> {
    let stops_rgb: [(f32, Srgb8); 5] = [
        (0.0, Srgb8::rgb(27, 42, 107)),
        (0.45, Srgb8::rgb(123, 45, 139)),
        (0.72, Srgb8::rgb(242, 140, 40)),
        (0.80, Srgb8::rgb(252, 183, 90)),
        (1.0, Srgb8::rgb(36, 24, 50)),
    ];
    let stops: Vec<(f32, Oklab)> = stops_rgb
        .iter()
        .map(|(t, c)| (*t, Oklab::from_srgb8(c)))
        .collect();
    let navy = Srgb8::rgb(24, 28, 54);
    let crimson = Srgb8::rgb(190, 30, 50);
    let red = Srgb8::rgb(214, 40, 57);
    let teal = Srgb8::rgb(0, 180, 160);
    let eye = Srgb8::rgb(255, 246, 229);
    let body: [(f32, f32); 4] = [
        (186.0, 252.0),
        (326.0, 252.0),
        (346.0, 420.0),
        (166.0, 420.0),
    ];
    let hat: [(f32, f32); 3] = [(206.0, 158.0), (306.0, 158.0), (256.0, 78.0)];
    let scarf: [(f32, f32); 4] = [
        (200.0, 246.0),
        (312.0, 246.0),
        (312.0, 272.0),
        (200.0, 272.0),
    ];
    build_grid(move |px, py, x, y| {
        let frac = (py / SIZE as f32).clamp(0.0, 1.0);
        // Interpolate in Oklab (never sRGB) so the sunset ramp stays
        // perceptually even with no muddy hue swings through the stops.
        let mut lab = stops
            .last()
            .map(|s| s.1)
            .unwrap_or(Oklab::from_srgb8(&Srgb8::BLACK));
        for w in stops.windows(2) {
            let (t0, c0) = w[0];
            let (t1, c1) = w[1];
            if frac <= t1 {
                let t = if t1 > t0 {
                    ((frac - t0) / (t1 - t0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                lab = c0.lerp(&c1, t);
                break;
            }
        }
        let mut c = lab.to_srgb8(255);
        // Ground shadow: darken the gradient by 0.4x inside a flat ellipse.
        let ex = (px - 256.0) / 110.0;
        let ey = (py - 432.0) / 16.0;
        if ex * ex + ey * ey < 1.0 {
            let scale = |v: u8| ((v as f32 * 0.4).round() as u8).min(v);
            c = Srgb8::rgb(scale(c.r), scale(c.g), scale(c.b));
        }
        let in_circle = |cx: f32, cy: f32, r: f32| {
            let dx = px - cx;
            let dy = py - cy;
            dx * dx + dy * dy < r * r
        };
        if in_circle(256.0, 196.0, 62.0) {
            c = navy;
        }
        if point_in_polygon(px, py, &body) {
            c = navy;
        }
        if point_in_polygon(px, py, &hat) {
            c = crimson;
        }
        if point_in_polygon(px, py, &scarf) {
            c = red;
        }
        if in_circle(256.0, 320.0, 20.0) {
            c = teal;
        }
        // 2x2 eye highlights drawn last: exactly the pixels a stray-pixel
        // cleanup would delete without a protection mask.
        let in_eye =
            ((232..234).contains(&x) || (278..280).contains(&x)) && (188..190).contains(&y);
        if in_eye {
            c = eye;
        }
        c
    })
}

/// Transparent 5-point star with 4x4-supersampled alpha edges. The PNG
/// stores straight alpha: edge pixels keep the unblended class RGB with
/// partial alpha, which is halo-free because the star never blends toward
/// black (the classic premultiplication mistake) at its border.
pub fn alpha_sprite_star() -> Grid<Srgb8> {
    let gold = Srgb8::rgb(242, 160, 7);
    let teal = Srgb8::rgb(0, 150, 136);
    let outline = Srgb8::rgb(90, 45, 5);
    let cx = 256.0f32;
    let cy = 256.0f32;
    let main = star_polygon(cx, cy, 190.0, 76.0);
    let inner = star_polygon(cx, cy, 190.0 * 0.45, 76.0 * 0.45);
    let enlarged = star_polygon(cx, cy, 190.0 * 1.06, 76.0 * 1.06);
    build_grid(move |px, py, _, _| {
        // 4x4 subpixel grid: offsets (i + 0.5) / 4 within each pixel.
        let mut n_inner = 0u32;
        let mut n_main = 0u32;
        let mut n_outline = 0u32;
        for sy in 0..4 {
            for sx in 0..4 {
                let qx = px - 0.5 + (sx as f32 + 0.5) / 4.0;
                let qy = py - 0.5 + (sy as f32 + 0.5) / 4.0;
                if point_in_polygon(qx, qy, &inner) {
                    n_inner += 1;
                } else if point_in_polygon(qx, qy, &main) {
                    n_main += 1;
                } else if point_in_polygon(qx, qy, &enlarged) {
                    n_outline += 1;
                }
            }
        }
        let covered = n_inner + n_main + n_outline;
        if covered == 0 {
            return Srgb8::TRANSPARENT;
        }
        let class = if n_inner > 0 {
            teal
        } else if n_main > 0 {
            gold
        } else {
            outline
        };
        // Coverage alpha: covered/16 of the pixel area is inside the star.
        let alpha = ((covered as f32 * 255.0 / 16.0).round() as u32).min(255) as u8;
        if alpha == 0 {
            Srgb8::TRANSPARENT
        } else {
            Srgb8::new(class.r, class.g, class.b, alpha)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(grid: &Grid<Srgb8>, x: u32, y: u32) -> Srgb8 {
        grid.get(x, y).copied().expect("test coordinates in bounds")
    }

    #[test]
    fn generators_are_512x512() {
        for g in [
            diag_lines(),
            concentric_rings(),
            gradient_silhouette(),
            alpha_sprite_star(),
        ] {
            assert_eq!((g.width, g.height), (512, 512));
            assert_eq!(g.data.len(), 262_144);
        }
    }

    #[test]
    fn diag_lines_contains_dark_and_light() {
        let g = diag_lines();
        let dark = Srgb8::rgb(26, 26, 34);
        let light = Srgb8::rgb(237, 230, 214);
        assert!(g.data.contains(&dark));
        assert!(g.data.contains(&light));
    }

    #[test]
    fn star_corners_center_and_aa_edge() {
        let g = alpha_sprite_star();
        assert_eq!(px(&g, 0, 0), Srgb8::TRANSPARENT);
        assert_eq!(px(&g, 256, 256).a, 255);
        assert!(g.data.iter().any(|p| p.a > 0 && p.a < 255));
    }

    #[test]
    fn silhouette_eye_highlight_and_sky() {
        let g = gradient_silhouette();
        assert!(px(&g, 233, 189).r > 240, "eye highlight must be near-white");
        let sky = px(&g, 8, 8);
        assert!(sky.b > sky.r, "top sky stop is blue-dominant");
    }

    #[test]
    fn generate_all_is_deterministic() {
        let base = std::env::temp_dir();
        let a = base.join("kanso_fixtures_test_a");
        let b = base.join("kanso_fixtures_test_b");
        for d in [&a, &b] {
            let _ = std::fs::remove_dir_all(d);
        }
        generate_all(&a).expect("generate fixtures a");
        generate_all(&b).expect("generate fixtures b");
        for entry in entries() {
            let ba = std::fs::read(a.join(&entry.file)).expect("read png a");
            let bb = std::fs::read(b.join(&entry.file)).expect("read png b");
            assert_eq!(ba, bb, "PNG bytes differ for {}", entry.id);
        }
        let ma = std::fs::read(a.join("manifest.json")).expect("read manifest a");
        let mb = std::fs::read(b.join("manifest.json")).expect("read manifest b");
        assert_eq!(ma, mb);
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }
}
