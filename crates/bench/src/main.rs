//! `kanso-bench` — Convert-Bench harness (Milestone 1).
//!
//! Runs the deterministic synthetic fixtures through the two naive
//! baselines (box-blur and nearest-neighbor), computes the six objective
//! metrics from ARCHITECTURE.md, prints a markdown summary table, and
//! writes a self-contained HTML side-by-side report.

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
            "unknown suite \"{}\"; only \"smoke\" is available in Milestone 1",
            args.suite
        ));
    }

    let entries = fixtures::ensure_fixtures(&args.fixtures_dir)?;
    let mut rows: Vec<report::BenchRow> = Vec::new();

    for entry in &entries {
        let src = fixtures::load_grid(&args.fixtures_dir.join(&entry.file))?;
        let (tw, th, pal) = (entry.target_width, entry.target_height, entry.palette_size);
        let reference = baselines::sample_nearest(&src, tw, th);
        let importance = metrics::importance_from_reference(&reference);

        let box_out = baselines::naive_box_blur(&src, tw, th, pal);
        let near_out = baselines::nearest_neighbor(&src, tw, th, pal);

        let box_runtime = metrics::median_runtime_ms(|| {
            std::hint::black_box(baselines::naive_box_blur(&src, tw, th, pal));
        });
        let near_runtime = metrics::median_runtime_ms(|| {
            std::hint::black_box(baselines::nearest_neighbor(&src, tw, th, pal));
        });

        rows.push(report::BenchRow {
            box_metrics: metrics::MetricSet {
                silhouette_iou: metrics::silhouette_iou(&reference, &box_out),
                weighted_delta_e: metrics::importance_weighted_delta_e(
                    &reference,
                    &box_out,
                    &importance,
                ),
                stray_pixel_ratio: metrics::stray_pixel_ratio(&box_out, None),
                jaggy_density: metrics::jaggy_density(&box_out),
                anti_blur_index: metrics::anti_blur_sharpness_index(&box_out),
                median_runtime_ms: box_runtime,
            },
            nearest_metrics: metrics::MetricSet {
                silhouette_iou: metrics::silhouette_iou(&reference, &near_out),
                weighted_delta_e: metrics::importance_weighted_delta_e(
                    &reference,
                    &near_out,
                    &importance,
                ),
                stray_pixel_ratio: metrics::stray_pixel_ratio(&near_out, None),
                jaggy_density: metrics::jaggy_density(&near_out),
                anti_blur_index: metrics::anti_blur_sharpness_index(&near_out),
                median_runtime_ms: near_runtime,
            },
            entry: entry.clone(),
            original: src,
            box_blur: box_out,
            nearest: near_out,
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

/// Mean of `pick` over all rows (0.0 when there are no rows).
fn mean_of(
    rows: &[report::BenchRow],
    pick: impl Fn(&report::BenchRow, &metrics::MetricSet) -> f32,
    nearest: bool,
) -> f32 {
    if rows.is_empty() {
        return 0.0;
    }
    let sum: f32 = rows
        .iter()
        .map(|r| {
            pick(
                r,
                if nearest {
                    &r.nearest_metrics
                } else {
                    &r.box_metrics
                },
            )
        })
        .sum();
    sum / rows.len() as f32
}

/// Median of per-fixture median runtimes (the aggregate runtime column).
fn median_runtime(rows: &[report::BenchRow], nearest: bool) -> f32 {
    let mut vals: Vec<f32> = rows
        .iter()
        .map(|r| {
            if nearest {
                r.nearest_metrics.median_runtime_ms
            } else {
                r.box_metrics.median_runtime_ms
            }
        })
        .collect();
    metrics::median(&mut vals)
}

fn print_summary(rows: &[report::BenchRow]) {
    // Targets are ARCHITECTURE.md section 4 goals; the first five metrics
    // are means across fixtures, runtime is the median of per-fixture medians.
    let b = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, |_, m| f(m), false);
    let n = |f: fn(&metrics::MetricSet) -> f32| mean_of(rows, |_, m| f(m), true);
    let table: [(&str, &str, &str, f32, f32); 6] = [
        (
            "Silhouette IoU",
            "higher",
            ">= 0.72",
            b(|m| m.silhouette_iou),
            n(|m| m.silhouette_iou),
        ),
        (
            "Importance-Weighted DeltaE (Oklab)",
            "lower",
            "< 0.085",
            b(|m| m.weighted_delta_e),
            n(|m| m.weighted_delta_e),
        ),
        (
            "Stray-Pixel Ratio (%)",
            "lower",
            "< 1.5%",
            b(|m| m.stray_pixel_ratio),
            n(|m| m.stray_pixel_ratio),
        ),
        (
            "Jaggy Density (%)",
            "lower",
            "< 4%",
            b(|m| m.jaggy_density),
            n(|m| m.jaggy_density),
        ),
        (
            "Anti-Blur Index ABSI (%)",
            "lower (approx 0)",
            "< 2%",
            b(|m| m.anti_blur_index),
            n(|m| m.anti_blur_index),
        ),
        (
            "Median Runtime (ms)",
            "lower",
            "< 120 ms",
            median_runtime(rows, false),
            median_runtime(rows, true),
        ),
    ];

    println!("| Metric | Better | Target | naive_box_blur | nearest_neighbor |");
    println!("|---|---|---|---|---|");
    for (name, better, target, bv, nv) in table {
        println!("| {name} | {better} | {target} | {bv:.3} | {nv:.3} |");
    }
}
