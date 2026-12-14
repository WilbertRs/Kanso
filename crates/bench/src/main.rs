//! `kanso-bench` — Convert-Bench harness (Milestones 1–2).
//!
//! Runs the deterministic synthetic fixtures through the two naive
//! baselines (box-blur and nearest-neighbor) and the Milestone 2 Kanso
//! pipeline (Stages 0–4), computes the objective metrics from
//! ARCHITECTURE.md against the *calibrated* references (source-res
//! max-pooled silhouette edges; Linear-RGB alpha-weighted area-average
//! ΔE reference), prints markdown scorecards (aggregate + per-fixture),
//! and writes a self-contained HTML side-by-side report with a debug
//! layer row.

mod baselines;
mod fixtures;
mod metrics;
mod report;
mod semantic;
mod showcase;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "kanso-bench",
    version,
    about = "Kanso Convert-Bench: baseline metrics and HTML report"
)]
struct Args {
    /// Benchmark suite to run. Only "smoke" is available in Milestone 1.
    #[arg(long, default_value = "smoke")]
    suite: String,
    /// Output directory for the HTML report.
    #[arg(long, default_value = "target/bench-report")]
    out: PathBuf,
    /// (Re)generate the synthetic fixtures and exit.
    #[arg(long)]
    generate_fixtures: bool,
    /// Directory holding the fixture PNGs and manifest.json.
    #[arg(long, default_value = "fixtures")]
    fixtures_dir: PathBuf,
    /// Optional directory of extra images (png/jpg/jpeg/webp) to benchmark
    /// alongside the synthetic fixtures — e.g. your own landscape photos.
    /// Extras always run the PhotoAbstract profile at a 64px long-edge
    /// target with a 32-colour budget (sorted by filename for determinism).
    #[arg(long)]
    extra_dir: Option<PathBuf>,
    /// Generate README showcase strips (docs/assets) from the fixtures and
    /// exit. Deterministic; see `showcase.rs`.
    #[arg(long)]
    showcase: bool,
    /// Output directory for `--showcase` PNGs.
    #[arg(long, default_value = "docs/assets")]
    showcase_dir: PathBuf,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kanso-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse();

    if args.generate_fixtures {
        let made = fixtures::generate_all(&args.fixtures_dir)?;
        println!(
            "generated {} fixtures in {}",
            made.len(),
            args.fixtures_dir.display()
        );
        return Ok(());
    }

    if args.showcase {
        let written = showcase::generate(&args.fixtures_dir, &args.showcase_dir)?;
        for (path, bytes) in &written {
            println!("wrote {} ({} bytes)", path.display(), bytes);
        }
        return Ok(());
    }

    if args.suite != "smoke" {
        return Err(format!(
            "unknown suite \"{}\"; only \"smoke\" is available",
            args.suite
        ));
    }

    let fixture_entries = fixtures::ensure_fixtures(&args.fixtures_dir)?;
    // Unified work list: (entry, base_dir). Manifest entries pair with the
    // fixtures dir; --extra-dir images pair with their own directory so no
    // new field is needed on the serde-persisted ManifestEntry.
    let mut work: Vec<(fixtures::ManifestEntry, PathBuf)> = fixture_entries
        .into_iter()
        .map(|e| (e, args.fixtures_dir.clone()))
        .collect();
    if let Some(extra) = &args.extra_dir {
        let mut paths: Vec<PathBuf> = Vec::new();
        let rd = std::fs::read_dir(extra)
            .map_err(|e| format!("cannot read --extra-dir {}: {e}", extra.display()))?;
        for item in rd {
            let p = item
                .map_err(|e| format!("cannot read dir entry in {}: {e}", extra.display()))?
                .path();
            let is_image = p
                .extension()
                .and_then(|x| x.to_str())
                .map(|x| {
                    matches!(
                        x.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "webp"
                    )
                })
                .unwrap_or(false);
            if is_image {
                paths.push(p);
            }
        }
        paths.sort();
        for p in paths {
            let grid = fixtures::load_grid(&p)?;
            let (w, h) = (grid.width, grid.height);
            let long = w.max(h).max(1);
            // 64px long-edge target, aspect preserved.
            let (tw, th) = ((64u32 * w / long).max(1), (64u32 * h / long).max(1));
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("extra")
                .to_string();
            work.push((
                fixtures::ManifestEntry {
                    id: stem,
                    file: p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default()
                        .to_string(),
                    category: "extra-photo".to_string(),
                    width: w,
                    height: h,
                    target_width: tw,
                    target_height: th,
                    palette_size: 32,
                    description: format!("extra image {}", p.display()),
                },
                extra.clone(),
            ));
        }
    }
    let mut rows: Vec<report::BenchRow> = Vec::new();

    for (entry, base_dir) in &work {
        let src = fixtures::load_grid(&base_dir.join(&entry.file))?;
        let (tw, th, pal) = (entry.target_width, entry.target_height, entry.palette_size);
        // Calibrated references (Milestone 2): ΔE vs Linear-RGB
        // alpha-weighted area average; IoU vs source-res edges max-pooled
        // to the target grid. Both shared identically by all runners.
        let reference = metrics::area_average_reference(&src, tw, th);
        let importance = metrics::importance_from_reference(&reference);

        let box_out = baselines::naive_box_blur(&src, tw, th, pal);
        let near_out = baselines::nearest_neighbor(&src, tw, th, pal);

        // Kanso runners: SpriteSheet profile for alpha fixtures,
        // PhotoAbstract otherwise; manifest palette size so all runners
        // compete at equal colour budget; debug on for the report row.
        // `kanso_pre_cleanup` (runner 2) is the Stage-4 output
        // (debug.pre_refine_rgba) from this same run — Stages 1–4 only;
        // `kanso_m5` (runner 3) is the full Stage 0–6 result. Runner 4
        // (`kanso_semantic_sim`, Milestone 6) re-runs the same config with
        // ground-truth semantic maps on foliage_landscape only.
        let profile = if entry.category == "synthetic-alpha" {
            kanso_core::Profile::SpriteSheet
        } else {
            kanso_core::Profile::PhotoAbstract
        };
        let mut kanso_cfg = kanso_core::PipelineConfig::from_profile(profile);
        kanso_cfg.target_width = Some(tw);
        kanso_cfg.target_height = Some(th);
        kanso_cfg.palette_size = pal;
        kanso_cfg.debug = true;
        let kanso_result =
            kanso_core::convert(&src, &kanso_cfg, &kanso_core::ExternalMaps::default())
                .map_err(|e| format!("kanso_m5 failed on {}: {e}", entry.id))?;
        let kanso_out = kanso_result.pixels.clone();
        let kanso_debug = kanso_result.debug.clone();
        let pre_cleanup_out = kanso_debug
            .as_ref()
            .map(|d| d.pre_refine_rgba.clone())
            .unwrap_or_else(|| kanso_out.clone());

        let box_runtime = metrics::median_runtime_ms(|| {
            std::hint::black_box(baselines::naive_box_blur(&src, tw, th, pal));
        });
        let near_runtime = metrics::median_runtime_ms(|| {
            std::hint::black_box(baselines::nearest_neighbor(&src, tw, th, pal));
        });
        // Runtime measures the production path (debug off); the reported
        // output above comes from the debug=true run.
        let mut timed_cfg = kanso_cfg.clone();
        timed_cfg.debug = false;
        let kanso_runtime = metrics::median_runtime_ms(|| {
            std::hint::black_box(
                kanso_core::convert(&src, &timed_cfg, &kanso_core::ExternalMaps::default())
                    .expect("kanso_m5 timed run"),
            );
        });

        // Runner 4 (Milestone 6): ground-truth semantic simulation, only
        // where an oracle map builder exists (foliage_landscape at 512²).
        // Production timing uses the debug=false clone, like runner 3.
        let semantic_maps =
            if entry.id == "foliage_landscape" && src.width == 512 && src.height == 512 {
                Some(semantic::foliage_ground_truth_maps())
            } else {
                None
            };
        let (semantic_out, semantic_metrics) = match &semantic_maps {
            Some(maps) => {
                let sem_result = kanso_core::convert(&src, &kanso_cfg, maps)
                    .map_err(|e| format!("kanso_semantic_sim failed on {}: {e}", entry.id))?;
                let sem_out = sem_result.pixels.clone();
                let sem_protection = sem_result.debug.as_ref().map(|d| d.protection_mask.clone());
                let sem_runtime = metrics::median_runtime_ms(|| {
                    std::hint::black_box(
                        kanso_core::convert(&src, &timed_cfg, maps)
                            .expect("kanso_semantic_sim timed run"),
                    );
                });
                let m = metric_set(
                    &src,
                    tw,
                    th,
                    pal,
                    &reference,
                    &importance,
                    &sem_out,
                    sem_runtime,
                    sem_protection.as_ref(),
                );
                (Some(sem_out), Some(m))
            }
            None => (None, None),
        };

        let kanso_protection = kanso_debug.as_ref().map(|d| &d.protection_mask);
        rows.push(report::BenchRow {
            box_metrics: metric_set(
                &src,
                tw,
                th,
                pal,
                &reference,
                &importance,
                &box_out,
                box_runtime,
                None,
            ),
            nearest_metrics: metric_set(
                &src,
                tw,
                th,
                pal,
                &reference,
                &importance,
                &near_out,
                near_runtime,
                None,
            ),
            kanso_metrics: metric_set(
                &src,
                tw,
                th,
                pal,
                &reference,
                &importance,
                &kanso_out,
                kanso_runtime,
                kanso_protection,
            ),
            pre_cleanup_metrics: metric_set(
                &src,
                tw,
                th,
                pal,
                &reference,
                &importance,
                &pre_cleanup_out,
                0.0, // not timed separately (same convert run)
                None,
            ),
            semantic: semantic_out,
            semantic_metrics,
            entry: entry.clone(),
            original: src,
            box_blur: box_out,
            nearest: near_out,
            kanso: kanso_out,
            pre_cleanup: pre_cleanup_out,
            kanso_palette: kanso_result.palette,
            kanso_debug,
        });
    }

    print_summary(&rows);
    print_1024_runtime_check(&args.fixtures_dir)?;
    report::write_report(&args.out, &rows)?;
    println!(
        "Report written to {}",
        args.out.join("index.html").display()
    );
    Ok(())
}

/// Build one runner's `MetricSet` against the shared calibrated
/// references. `protection` is passed only for full-pipeline Kanso runs
/// (stray-pixel exclusion); baselines/pre-cleanup pass `None`.
#[allow(clippy::too_many_arguments)]
fn metric_set(
    src: &kanso_core::Grid<kanso_core::Srgb8>,
    tw: u32,
    th: u32,
    pal: u32,
    reference: &kanso_core::Grid<kanso_core::Srgb8>,
    importance: &kanso_core::Grid<f32>,
    out: &kanso_core::Grid<kanso_core::Srgb8>,
    runtime_ms: f32,
    protection: Option<&kanso_core::Grid<bool>>,
) -> metrics::MetricSet {
    metrics::MetricSet {
        silhouette_iou: metrics::silhouette_iou_calibrated(src, tw, th, out),
        weighted_delta_e: metrics::importance_weighted_delta_e(reference, out, importance),
        stray_pixel_ratio: metrics::stray_pixel_ratio(out, protection),
        jaggy_density: metrics::jaggy_density(out),
        anti_blur_index: metrics::anti_blur_sharpness_index(out),
        median_runtime_ms: runtime_ms,
        palette_utilization: metrics::palette_utilization(out, pal),
    }
}

/// Which runner's metrics to read:
/// 0 = box-blur, 1 = nearest, 2 = kanso_pre_cleanup, 3 = kanso_m5.
/// Runner 4 (kanso_semantic_sim) is `Option`al — use `semantic_metrics_of`.
fn metrics_of(row: &report::BenchRow, runner: usize) -> &metrics::MetricSet {
    match runner {
        0 => &row.box_metrics,
        1 => &row.nearest_metrics,
        2 => &row.pre_cleanup_metrics,
        3 => &row.kanso_metrics,
        _ => unreachable!("runner 4 is optional; use semantic_metrics_of"),
    }
}

/// Semantic-simulation metrics when the runner exists for this fixture.
fn semantic_metrics_of(row: &report::BenchRow) -> Option<&metrics::MetricSet> {
    row.semantic_metrics.as_ref()
}

/// Mean of `pick` over rows where the semantic runner exists (0.0 if none).
/// The semantic aggregate therefore describes foliage_landscape alone —
/// footnoted in every table that shows it; never averaged with phantoms.
fn mean_of_present(rows: &[report::BenchRow], pick: impl Fn(&metrics::MetricSet) -> f32) -> f32 {
    let mut sum = 0f32;
    let mut n = 0usize;
    for r in rows {
        if let Some(m) = semantic_metrics_of(r) {
            sum += pick(m);
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f32
    }
}

/// Median runtime over rows where the semantic runner exists.
fn median_runtime_present(rows: &[report::BenchRow]) -> f32 {
    let mut vals: Vec<f32> = rows
        .iter()
        .filter_map(|r| semantic_metrics_of(r))
        .map(|m| m.median_runtime_ms)
        .collect();
    metrics::median(&mut vals)
}

/// Mean of `pick` over all rows for one runner (0.0 when there are no rows).
fn mean_of(
    rows: &[report::BenchRow],
    pick: impl Fn(&metrics::MetricSet) -> f32,
    runner: usize,
) -> f32 {
    if rows.is_empty() {
        return 0.0;
    }
    let sum: f32 = rows.iter().map(|r| pick(metrics_of(r, runner))).sum();
    sum / rows.len() as f32
}

/// Median of per-fixture median runtimes (the aggregate runtime column).
fn median_runtime(rows: &[report::BenchRow], runner: usize) -> f32 {
    let mut vals: Vec<f32> = rows
        .iter()
        .map(|r| metrics_of(r, runner).median_runtime_ms)
        .collect();
    metrics::median(&mut vals)
}

fn print_summary(rows: &[report::BenchRow]) {
    // Targets are ARCHITECTURE.md section 4 goals; the first six metrics
    // are means across fixtures, runtime is the median of per-fixture medians.
    // Runner 2 (kanso_pre_cleanup) shares runner 3's convert run, so its
    // runtime cell shows the kanso_m5 value (marked via footnote text).
    // Runner 4 (kanso_semantic_sim) exists only on foliage_landscape:
    // its aggregate column averages that single fixture (oracle maps).
    let b = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 0);
    let n = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 1);
    let p = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 2);
    let k = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 3);
    let s = |f: fn(&metrics::MetricSet) -> f32| mean_of_present(rows, f);
    // (name, better, target, box, nearest, pre_cleanup, kanso_m5, semantic)
    type SummaryRow = (
        &'static str,
        &'static str,
        &'static str,
        f32,
        f32,
        f32,
        f32,
        f32,
    );
    let table: [SummaryRow; 7] = [
        (
            "Silhouette IoU",
            "higher",
            ">= 0.72",
            b(|m| m.silhouette_iou),
            n(|m| m.silhouette_iou),
            p(|m| m.silhouette_iou),
            k(|m| m.silhouette_iou),
            s(|m| m.silhouette_iou),
        ),
        (
            "Importance-Weighted DeltaE (Oklab)",
            "lower",
            "< 0.085",
            b(|m| m.weighted_delta_e),
            n(|m| m.weighted_delta_e),
            p(|m| m.weighted_delta_e),
            k(|m| m.weighted_delta_e),
            s(|m| m.weighted_delta_e),
        ),
        (
            "Stray-Pixel Ratio (%)",
            "lower",
            "< 1.5%",
            b(|m| m.stray_pixel_ratio),
            n(|m| m.stray_pixel_ratio),
            p(|m| m.stray_pixel_ratio),
            k(|m| m.stray_pixel_ratio),
            s(|m| m.stray_pixel_ratio),
        ),
        (
            "Jaggy Density (%)",
            "lower",
            "< 4%",
            b(|m| m.jaggy_density),
            n(|m| m.jaggy_density),
            p(|m| m.jaggy_density),
            k(|m| m.jaggy_density),
            s(|m| m.jaggy_density),
        ),
        (
            "Anti-Blur Index ABSI (%)",
            "lower (approx 0)",
            "< 2%",
            b(|m| m.anti_blur_index),
            n(|m| m.anti_blur_index),
            p(|m| m.anti_blur_index),
            k(|m| m.anti_blur_index),
            s(|m| m.anti_blur_index),
        ),
        (
            "Palette Utilization (%)",
            "higher",
            "info",
            b(|m| m.palette_utilization),
            n(|m| m.palette_utilization),
            p(|m| m.palette_utilization),
            k(|m| m.palette_utilization),
            s(|m| m.palette_utilization),
        ),
        (
            "Median Runtime (ms)",
            "lower",
            "< 120 ms",
            median_runtime(rows, 0),
            median_runtime(rows, 1),
            median_runtime(rows, 2),
            median_runtime(rows, 3),
            median_runtime_present(rows),
        ),
    ];

    println!(
        "| Metric | Better | Target | naive_box_blur | nearest_neighbor | kanso_pre_cleanup | kanso_m5 | kanso_semantic_sim |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (name, better, target, bv, nv, pv, kv, sv) in table {
        println!(
            "| {name} | {better} | {target} | {bv:.3} | {nv:.3} | {pv:.3} | {kv:.3} | {sv:.3} |"
        );
    }
    println!("(kanso_pre_cleanup runtime shows 0: it shares the kanso_m5 convert run.)");
    println!("(kanso_semantic_sim: ground-truth oracle maps on foliage_landscape only — its aggregate column is that single fixture, not a 5-fixture mean. Do not compare directly.)");

    // Per-fixture breakdown so regressions can be localized per image.
    println!();
    println!("Per-fixture breakdown (kanso runners vs baselines):");
    println!("| Fixture | Runner | IoU | DeltaE | Stray% | Jaggy% | ABSI% | Util% | ms |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for row in rows {
        for (label, runner) in [
            ("naive_box_blur", 0usize),
            ("nearest_neighbor", 1),
            ("kanso_pre_cleanup", 2),
            ("kanso_m5", 3),
        ] {
            let m = metrics_of(row, runner);
            println!(
                "| {} | {} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2} | {:.1} | {:.2} |",
                row.entry.id,
                label,
                m.silhouette_iou,
                m.weighted_delta_e,
                m.stray_pixel_ratio,
                m.jaggy_density,
                m.anti_blur_index,
                m.palette_utilization,
                m.median_runtime_ms,
            );
        }
        if let Some(m) = semantic_metrics_of(row) {
            let label = "kanso_semantic_sim";
            println!(
                "| {} | {} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2} | {:.1} | {:.2} |",
                row.entry.id,
                label,
                m.silhouette_iou,
                m.weighted_delta_e,
                m.stray_pixel_ratio,
                m.jaggy_density,
                m.anti_blur_index,
                m.palette_utilization,
                m.median_runtime_ms,
            );
        }
    }
}

/// 1024×1024 runtime check (ARCHITECTURE.md metric 6: 1024px input →
/// 64×64 and 128×128, single-threaded, target < 120 ms). Uses the first
/// fixture upscaled 2× in memory (deterministic; no new fixture files)
/// and the full M3 pipeline with debug off.
fn print_1024_runtime_check(fixtures_dir: &std::path::Path) -> Result<(), String> {
    let entries = fixtures::ensure_fixtures(fixtures_dir)?;
    let Some(first) = entries.first() else {
        println!("1024 runtime check skipped (no fixtures)");
        return Ok(());
    };
    let src = fixtures::load_grid(&fixtures_dir.join(&first.file))?;
    let big = baselines::sample_nearest(&src, 1024, 1024);
    println!();
    println!(
        "1024x1024 runtime check ({} upscaled, PhotoAbstract, debug off):",
        first.id
    );
    println!("| Target | Median Runtime (ms) | Target |");
    println!("|---|---|---|");
    for target in [64u32, 128] {
        let mut cfg = kanso_core::PipelineConfig::from_profile(kanso_core::Profile::PhotoAbstract);
        cfg.target_width = Some(target);
        cfg.target_height = Some(target);
        cfg.palette_size = 32;
        let maps = kanso_core::ExternalMaps::default();
        let ms = metrics::median_runtime_ms(|| {
            std::hint::black_box(kanso_core::convert(&big, &cfg, &maps).expect("1024 convert"));
        });
        println!("| {target}x{target} | {ms:.1} | < 120 ms |");
    }
    Ok(())
}
