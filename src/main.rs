mod plan;
mod runner;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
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
}

fn main() -> Result<()> {
    match Cli::parse().command {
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
    }
    Ok(())
}
