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

    if args.suite != "smoke" {
        return Err(format!(
            "unknown suite \"{}\"; only \"smoke\" is available",
            args.suite
        ));
    }

    let entries = fixtures::ensure_fixtures(&args.fixtures_dir)?;
    let mut rows: Vec<report::BenchRow> = Vec::new();

    for entry in &entries {
        let src = fixtures::load_grid(&args.fixtures_dir.join(&entry.file))?;
        let (tw, th, pal) = (entry.target_width, entry.target_height, entry.palette_size);
        // Calibrated references (Milestone 2): ΔE vs Linear-RGB
        // alpha-weighted area average; IoU vs source-res edges max-pooled
        // to the target grid. Both shared identically by all runners.
        let reference = metrics::area_average_reference(&src, tw, th);
        let importance = metrics::importance_from_reference(&reference);

        let box_out = baselines::naive_box_blur(&src, tw, th, pal);
        let near_out = baselines::nearest_neighbor(&src, tw, th, pal);

        // Kanso M2 runner: SpriteSheet profile for alpha fixtures,
        // PhotoAbstract otherwise; manifest palette size so all runners
        // compete at equal colour budget; debug on for the report row.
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
                .map_err(|e| format!("kanso_m2 failed on {}: {e}", entry.id))?;
        let kanso_out = kanso_result.pixels.clone();
        let kanso_debug = kanso_result.debug.clone();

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
                    .expect("kanso_m2 timed run"),
            );
        });

        let kanso_protection = kanso_debug.as_ref().map(|d| &d.protection_mask);
        rows.push(report::BenchRow {
            box_metrics: metrics::MetricSet {
                silhouette_iou: metrics::silhouette_iou_calibrated(&src, tw, th, &box_out),
                weighted_delta_e: metrics::importance_weighted_delta_e(
                    &reference,
                    &box_out,
                    &importance,
                ),
                stray_pixel_ratio: metrics::stray_pixel_ratio(&box_out, None),
                jaggy_density: metrics::jaggy_density(&box_out),
                anti_blur_index: metrics::anti_blur_sharpness_index(&box_out),
                median_runtime_ms: box_runtime,
                palette_utilization: metrics::palette_utilization(&box_out, pal),
            },
            nearest_metrics: metrics::MetricSet {
                silhouette_iou: metrics::silhouette_iou_calibrated(&src, tw, th, &near_out),
                weighted_delta_e: metrics::importance_weighted_delta_e(
                    &reference,
                    &near_out,
                    &importance,
                ),
                stray_pixel_ratio: metrics::stray_pixel_ratio(&near_out, None),
                jaggy_density: metrics::jaggy_density(&near_out),
                anti_blur_index: metrics::anti_blur_sharpness_index(&near_out),
                median_runtime_ms: near_runtime,
                palette_utilization: metrics::palette_utilization(&near_out, pal),
            },
            kanso_metrics: metrics::MetricSet {
                silhouette_iou: metrics::silhouette_iou_calibrated(&src, tw, th, &kanso_out),
                weighted_delta_e: metrics::importance_weighted_delta_e(
                    &reference,
                    &kanso_out,
                    &importance,
                ),
                stray_pixel_ratio: metrics::stray_pixel_ratio(&kanso_out, kanso_protection),
                jaggy_density: metrics::jaggy_density(&kanso_out),
                anti_blur_index: metrics::anti_blur_sharpness_index(&kanso_out),
                median_runtime_ms: kanso_runtime,
                palette_utilization: metrics::palette_utilization(&kanso_out, pal),
            },
            entry: entry.clone(),
            original: src,
            box_blur: box_out,
            nearest: near_out,
            kanso: kanso_out,
            kanso_palette: kanso_result.palette,
            kanso_debug,
        });
    }

    print_summary(&rows);
    report::write_report(&args.out, &rows)?;
    println!(
        "Report written to {}",
        args.out.join("index.html").display()
    );
    Ok(())
}

/// Which runner's metrics to read: 0 = box-blur, 1 = nearest, 2 = kanso_m2.
fn metrics_of(row: &report::BenchRow, runner: usize) -> &metrics::MetricSet {
    match runner {
        0 => &row.box_metrics,
        1 => &row.nearest_metrics,
        _ => &row.kanso_metrics,
    }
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
    let b = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 0);
    let n = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 1);
    let k = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, f, 2);
    let table: [(&str, &str, &str, f32, f32, f32); 7] = [
        (
            "Silhouette IoU",
            "higher",
            ">= 0.72",
            b(|m| m.silhouette_iou),
            n(|m| m.silhouette_iou),
            k(|m| m.silhouette_iou),
        ),
        (
            "Importance-Weighted DeltaE (Oklab)",
            "lower",
            "< 0.085",
            b(|m| m.weighted_delta_e),
            n(|m| m.weighted_delta_e),
            k(|m| m.weighted_delta_e),
        ),
        (
            "Stray-Pixel Ratio (%)",
            "lower",
            "< 1.5%",
            b(|m| m.stray_pixel_ratio),
            n(|m| m.stray_pixel_ratio),
            k(|m| m.stray_pixel_ratio),
        ),
        (
            "Jaggy Density (%)",
            "lower",
            "< 4%",
            b(|m| m.jaggy_density),
            n(|m| m.jaggy_density),
            k(|m| m.jaggy_density),
        ),
        (
            "Anti-Blur Index ABSI (%)",
            "lower (approx 0)",
            "< 2%",
            b(|m| m.anti_blur_index),
            n(|m| m.anti_blur_index),
            k(|m| m.anti_blur_index),
        ),
        (
            "Palette Utilization (%)",
            "higher",
            "info",
            b(|m| m.palette_utilization),
            n(|m| m.palette_utilization),
            k(|m| m.palette_utilization),
        ),
        (
            "Median Runtime (ms)",
            "lower",
            "< 120 ms",
            median_runtime(rows, 0),
            median_runtime(rows, 1),
            median_runtime(rows, 2),
        ),
    ];

    println!("| Metric | Better | Target | naive_box_blur | nearest_neighbor | kanso_m2 |");
    println!("|---|---|---|---|---|---|");
    for (name, better, target, bv, nv, kv) in table {
        println!("| {name} | {better} | {target} | {bv:.3} | {nv:.3} | {kv:.3} |");
    }

    // Per-fixture breakdown so regressions can be localized per image.
    println!();
    println!("Per-fixture breakdown (kanso_m2 vs baselines):");
    println!("| Fixture | Runner | IoU | DeltaE | Stray% | Jaggy% | ABSI% | Util% | ms |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for row in rows {
        for (label, runner) in [
            ("naive_box_blur", 0usize),
            ("nearest_neighbor", 1),
            ("kanso_m2", 2),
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
    }
}
