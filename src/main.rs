use anyhow::Result;
use clap::{Parser, Subcommand};
use pigmark::catalog::Suite;
use pigmark::coords::MontageKind;
use pigmark::dsp::{NativeView, PrepareConfig};
use pigmark::{dispatch, dsp, fetch, gpangolin, leaderboard, plan, probe, runner};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// List benchmarks in a PigMark suite with field, access, montage, and metric metadata.
    List {
        #[arg(long, value_enum, default_value_t = Suite::Full)]
        suite: Suite,
        #[arg(long)]
        json: bool,
    },
    /// Fetch open benchmarks (resumable + SHA-256 verified) and validate local DUA directories.
    Fetch {
        #[arg(long, value_enum, default_value_t = Suite::Open)]
        suite: Suite,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        benchmark: Option<String>,
        #[arg(long)]
        dua_dir: Option<PathBuf>,
        #[arg(long)]
        verify_only: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        strict: bool,
    },
    /// Pure-Rust EEG DSP pipeline: EDF/BDF/NPY/MAT -> filtered, resampled, coordinate-pinned bundle.
    Prepare {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 200)]
        sfreq: u32,
        #[arg(long, default_value_t = 4.0)]
        window_sec: f64,
        #[arg(long)]
        stride_sec: Option<f64>,
        #[arg(long, default_value_t = 0.3)]
        low_hz: f64,
        #[arg(long, default_value_t = 75.0)]
        high_hz: f64,
        #[arg(long)]
        notch_hz: Option<f64>,
        #[arg(long, value_enum, default_value_t = NativeView::AmplitudeUv100)]
        view: NativeView,
        #[arg(long)]
        also_reve_view: bool,
        #[arg(long, value_enum, default_value_t = MontageKind::Auto)]
        montage: MontageKind,
    },
    /// Pure-Rust g.Pangolin 256-ch uHD EEG pipeline: S1..S5 .zip/.mat -> multi-view PigMark bundle + splits.
    PrepareGpangolin {
        /// Directory containing S1.zip..S5.zip or extracted S1/..S5/ subject folders.
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Optional comma-separated subject subset (e.g. S1,S2). Defaults to all found S1..S5.
        #[arg(long)]
        subjects: Option<String>,
        #[arg(long, default_value_t = 200)]
        sfreq: u32,
        #[arg(long, default_value_t = 0.0)]
        pre_cue_sec: f64,
        #[arg(long, default_value_t = 5.0)]
        post_cue_sec: f64,
        #[arg(long, default_value_t = 0.3)]
        low_hz: f64,
        #[arg(long, default_value_t = 75.0)]
        high_hz: f64,
        #[arg(long, default_value_t = 60.0)]
        notch_hz: f64,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        also_reve_view: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        also_ubm_view: bool,
        #[arg(long)]
        also_uv_view: bool,
    },
    /// Freeze an experiment matrix and record checkpoint hashes.
    Plan {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Run all trials serially or run a single zero-based trial index.
    Run {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        index: Option<usize>,
        #[arg(long, value_enum, default_value_t = runner::Device::Cuda)]
        device: runner::Device,
    },
    /// Pure-Rust atomic `mkdir` multi-GPU / multi-node work-stealer over a frozen plan.
    Dispatch {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        claims: PathBuf,
        #[arg(long, value_enum, default_value_t = runner::Device::Auto)]
        device: runner::Device,
        #[arg(long)]
        max_trials: Option<usize>,
        #[arg(long)]
        worker_id: Option<String>,
    },
    /// Pure-Rust Track 1 (`frozen_linear` L-BFGS) and Track 4 (`causal_ea_adabn` / `recording_ea` / k-shot) probe.
    Probe {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        embeddings: Option<PathBuf>,
        #[arg(long)]
        partition: Option<PathBuf>,
        #[arg(long, default_value = "frozen_linear")]
        mode: String,
        #[arg(long, default_value_t = 15.0)]
        n0: f64,
        #[arg(long)]
        balanced: bool,
        #[arg(long, default_value_t = 0)]
        k_shot: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Print a Slurm array script for a frozen plan.
    SlurmScript {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long, default_value_t = 17)]
        concurrency: u32,
        #[arg(long, default_value_t = 8)]
        cpus: u32,
        #[arg(long, default_value_t = 32)]
        memory_gib: u32,
        #[arg(long, default_value = "04:00:00")]
        time: String,
    },
    /// Print validated trial scores and coverage as CSV.
    Report {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        strict: bool,
    },
    /// Aggregate completed plans into overlap-controlled Markdown, LaTeX, and JSON leaderboards.
    Leaderboard {
        #[arg(long, num_args = 1.., required = true)]
        runs: Vec<PathBuf>,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::List { suite, json } => {
            fetch::list_suite(suite, json)?;
        }
        Action::Fetch {
            suite,
            out,
            benchmark,
            dua_dir,
            verify_only,
            dry_run,
            strict,
        } => {
            fetch::fetch_suite(
                suite,
                &out,
                benchmark.as_deref(),
                dua_dir.as_deref(),
                verify_only,
                dry_run,
                strict,
            )?;
        }
        Action::Prepare {
            manifest,
            out,
            sfreq,
            window_sec,
            stride_sec,
            low_hz,
            high_hz,
            notch_hz,
            view,
            also_reve_view,
            montage,
        } => {
            let n = dsp::prepare_bundle(&PrepareConfig {
                manifest,
                output: out.clone(),
                sfreq,
                window_sec,
                stride_sec,
                low_hz,
                high_hz,
                notch_hz,
                view,
                also_reve_view,
                montage,
            })?;
            println!("Prepared {n} epochs in {}", out.display());
        }
        Action::PrepareGpangolin {
            input,
            out,
            subjects,
            sfreq,
            pre_cue_sec,
            post_cue_sec,
            low_hz,
            high_hz,
            notch_hz,
            also_reve_view,
            also_ubm_view,
            also_uv_view,
        } => {
            let subj_vec = subjects.map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_owned())
                    .filter(|x| !x.is_empty())
                    .collect()
            });
            let n = gpangolin::prepare_gpangolin(&gpangolin::GpangolinPrepareConfig {
                input,
                output: out.clone(),
                subjects: subj_vec,
                sfreq,
                pre_cue_sec,
                post_cue_sec,
                low_hz,
                high_hz,
                notch_hz: if notch_hz > 0.0 { Some(notch_hz) } else { None },
                also_reve_view,
                also_ubm_view,
                also_uv_view,
            })?;
            println!("Prepared {n} g.Pangolin epochs in {}", out.display());
        }
        Action::Plan { config, output } => {
            let trials = plan::create(&config, &output)?;
            println!("Planned {trials} trials in {}", output.display());
        }
        Action::Run {
            plan: path,
            index,
            device,
        } => {
            let path = path.canonicalize()?;
            runner::run(&path, &plan::load(&path)?, index, device)?;
        }
        Action::Dispatch {
            plan: path,
            claims,
            device,
            max_trials,
            worker_id,
        } => {
            let path = path.canonicalize()?;
            dispatch::dispatch(
                &path,
                &plan::load(&path)?,
                &claims,
                device,
                max_trials,
                worker_id,
            )?;
        }
        Action::Probe {
            bundle,
            embeddings,
            partition,
            mode,
            n0,
            balanced,
            k_shot,
            out,
        } => {
            let res = probe::run_probe_cli(
                &bundle,
                embeddings.as_deref(),
                partition.as_deref(),
                &mode,
                n0,
                balanced,
                k_shot,
                out.as_deref(),
            )?;
            println!(
                "Probe ({}) C={:.4} train_oof={:.4} test_bacc={:.4} f1={:.4} auroc={:?}",
                res.mode,
                res.best_c,
                res.train_oof_score,
                res.scores.balanced_accuracy,
                res.scores.f1_macro,
                res.scores.auroc
            );
        }
        Action::SlurmScript {
            plan: path,
            concurrency,
            cpus,
            memory_gib,
            time,
        } => {
            let path = path.canonicalize()?;
            runner::slurm_script(
                &path,
                &plan::load(&path)?,
                concurrency,
                cpus,
                memory_gib,
                &time,
            )?;
        }
        Action::Report { plan: path, strict } => {
            let path = path.canonicalize()?;
            runner::report(&path, &plan::load(&path)?, strict)?;
        }
        Action::Leaderboard { runs, strict, out } => {
            let summary = leaderboard::generate(&runs, strict, &out)?;
            println!(
                "Wrote leaderboard ({} models/tracks, {} trials) to {}",
                summary.rows.len(),
                summary.trials_loaded,
                out.display()
            );
        }
    }
    Ok(())
}
