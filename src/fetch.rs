//! Declarative benchmark listing, resumable fetcher, SHA-256 verification, and DUA validator.
//!
//! Uses system `curl` (`-fL --retry 3 -C -`) for resumable HTTP/HTTPS transfers so the
//! static Rust binary avoids native TLS/OpenSSL build issues across HPC clusters.

use crate::catalog::{Access, BenchmarkSpec, Suite, suite_benchmarks};
use crate::plan::{self, file_sha256};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchRecord {
    pub id: String,
    pub access: Access,
    pub license: String,
    pub status: String,
    pub target_dir: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub files_found: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchReport {
    pub suite: Suite,
    pub total: usize,
    pub ready: usize,
    pub dua_missing: usize,
    pub failed: usize,
    pub records: Vec<FetchRecord>,
}

/// Print the declarative benchmark manifest table or JSON for a suite.
pub fn list_suite(suite: Suite, json_output: bool) -> Result<()> {
    let items = suite_benchmarks(suite);
    if json_output {
        let mut stdout = io::stdout().lock();
        plan::write_json(&mut stdout, &items)?;
        return Ok(());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{:<16} {:<22} {:<13} {:>4} {:<16} {:>7} {:<18}",
        "ID", "FIELD", "ACCESS", "CH", "MONTAGE", "WIN(s)", "PRIMARY METRIC"
    )?;
    writeln!(out, "{}", "-".repeat(102))?;
    for b in &items {
        writeln!(
            out,
            "{:<16} {:<22} {:<13} {:>4} {:<16} {:>7.1} {:<18}",
            b.id,
            b.field.display_name(),
            b.access.label(),
            b.channels,
            b.montage_label,
            b.window_sec,
            b.primary_metric
        )?;
    }
    writeln!(
        out,
        "\nSuite `{}`: {} benchmarks ({} open, {} DUA/terms-gated).",
        suite.as_str(),
        items.len(),
        items.iter().filter(|b| b.access == Access::Open).count(),
        items.iter().filter(|b| b.access != Access::Open).count(),
    )?;
    out.flush()?;
    Ok(())
}

fn count_eeg_files(dir: &Path) -> usize {
    if !dir.is_dir() {
        return 0;
    }
    let mut stack = vec![dir.to_path_buf()];
    let mut count = 0usize;
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let ext = ext.to_ascii_lowercase();
                if matches!(
                    ext.as_str(),
                    "edf" | "bdf" | "gdf" | "mat" | "set" | "vhdr" | "fif" | "npy" | "npz" | "parquet"
                ) {
                    count += 1;
                }
            }
        }
    }
    count
}

fn validate_dua_dir(spec: &BenchmarkSpec, dir: &Path) -> FetchRecord {
    let files = count_eeg_files(dir);
    if files > 0 {
        FetchRecord {
            id: spec.id.clone(),
            access: spec.access,
            license: spec.license.clone(),
            status: "verified_local_dua".into(),
            target_dir: dir.to_path_buf(),
            artifact: None,
            sha256: None,
            files_found: files,
            message: Some(format!("Found {files} local EEG/data file(s) in DUA directory")),
        }
    } else {
        FetchRecord {
            id: spec.id.clone(),
            access: spec.access,
            license: spec.license.clone(),
            status: "dua_required".into(),
            target_dir: dir.to_path_buf(),
            artifact: None,
            sha256: None,
            files_found: 0,
            message: spec.dua_instructions.clone(),
        }
    }
}

/// Resumably download a URL to `dest` using `curl -fL --retry 3 -C -`, then verify SHA-256 if given.
pub fn resumable_download(
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
) -> Result<String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    if dest.is_file()
        && let Some(expected) = expected_sha256
    {
        let existing = file_sha256(dest)?;
        if existing.eq_ignore_ascii_case(expected) {
            return Ok(existing);
        }
    }
    let status = Command::new("curl")
        .args(["-fLsS", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o"])
        .arg(dest)
        .arg(url)
        .status()
        .context("invoking curl for resumable download")?;
    ensure!(status.success(), "curl failed with {status} for {url}");
    let actual = file_sha256(dest)?;
    if let Some(expected) = expected_sha256 {
        ensure!(
            actual.eq_ignore_ascii_case(expected),
            "SHA-256 mismatch for {}: expected {expected}, got {actual}",
            dest.display()
        );
    }
    Ok(actual)
}

/// Fetch or validate all benchmarks in a suite (or a single benchmark ID).
pub fn fetch_suite(
    suite: Suite,
    out_dir: &Path,
    only_benchmark: Option<&str>,
    dua_dir: Option<&Path>,
    verify_only: bool,
    dry_run: bool,
    strict: bool,
) -> Result<FetchReport> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating fetch directory {}", out_dir.display()))?;

    let mut benchmarks = suite_benchmarks(suite);
    if let Some(id) = only_benchmark {
        benchmarks.retain(|b| b.id == id);
        if benchmarks.is_empty() {
            bail!("benchmark {id:?} not found in suite {:?}", suite);
        }
    }

    let mut records = Vec::with_capacity(benchmarks.len());
    let mut ready = 0usize;
    let mut dua_missing = 0usize;
    let mut failed = 0usize;

    for spec in &benchmarks {
        let bench_dir = out_dir.join(&spec.id);
        fs::create_dir_all(&bench_dir)?;

        if spec.access != Access::Open {
            let candidate = dua_dir
                .map(|root| root.join(&spec.id))
                .filter(|p| p.exists())
                .unwrap_or_else(|| bench_dir.clone());
            let rec = validate_dua_dir(spec, &candidate);
            if rec.status == "verified_local_dua" {
                ready += 1;
            } else {
                dua_missing += 1;
            }
            plan::write_json(File::create(bench_dir.join("fetch_manifest.json"))?, &rec)?;
            records.push(rec);
            continue;
        }

        let filename = spec
            .download_url
            .rsplit('/')
            .find(|seg| !seg.is_empty())
            .unwrap_or("source_manifest.txt");
        let artifact_path = bench_dir.join(filename);
        let local_files = count_eeg_files(&bench_dir);

        if dry_run {
            let rec = FetchRecord {
                id: spec.id.clone(),
                access: spec.access,
                license: spec.license.clone(),
                status: "dry_run".into(),
                target_dir: bench_dir.clone(),
                artifact: Some(artifact_path),
                sha256: spec.expected_sha256.clone(),
                files_found: local_files,
                message: Some(format!("Would fetch {}", spec.download_url)),
            };
            ready += 1;
            records.push(rec);
            continue;
        }

        if verify_only {
            let (status, hash, msg) = if artifact_path.is_file() {
                let actual = file_sha256(&artifact_path)?;
                if let Some(expected) = &spec.expected_sha256 {
                    if actual.eq_ignore_ascii_case(expected) {
                        ready += 1;
                        ("verified_sha256", Some(actual), None)
                    } else {
                        failed += 1;
                        (
                            "sha256_mismatch",
                            Some(actual),
                            Some(format!("expected {expected}")),
                        )
                    }
                } else {
                    ready += 1;
                    ("verified_present", Some(actual), None)
                }
            } else if local_files > 0 {
                ready += 1;
                (
                    "verified_local",
                    None,
                    Some(format!("Found {local_files} local EEG file(s)")),
                )
            } else {
                failed += 1;
                (
                    "missing",
                    None,
                    Some(format!("Not downloaded yet: {}", spec.download_url)),
                )
            };
            let rec = FetchRecord {
                id: spec.id.clone(),
                access: spec.access,
                license: spec.license.clone(),
                status: status.into(),
                target_dir: bench_dir.clone(),
                artifact: Some(artifact_path),
                sha256: hash,
                files_found: local_files,
                message: msg,
            };
            plan::write_json(File::create(bench_dir.join("fetch_manifest.json"))?, &rec)?;
            records.push(rec);
            continue;
        }

        match resumable_download(
            &spec.download_url,
            &artifact_path,
            spec.expected_sha256.as_deref(),
        ) {
            Ok(hash) => {
                ready += 1;
                let rec = FetchRecord {
                    id: spec.id.clone(),
                    access: spec.access,
                    license: spec.license.clone(),
                    status: "downloaded".into(),
                    target_dir: bench_dir.clone(),
                    artifact: Some(artifact_path),
                    sha256: Some(hash),
                    files_found: count_eeg_files(&bench_dir),
                    message: Some(format!("Fetched from {}", spec.download_url)),
                };
                plan::write_json(File::create(bench_dir.join("fetch_manifest.json"))?, &rec)?;
                records.push(rec);
            }
            Err(err) => {
                failed += 1;
                let rec = FetchRecord {
                    id: spec.id.clone(),
                    access: spec.access,
                    license: spec.license.clone(),
                    status: "download_failed".into(),
                    target_dir: bench_dir.clone(),
                    artifact: Some(artifact_path),
                    sha256: None,
                    files_found: local_files,
                    message: Some(format!("{err:#}")),
                };
                plan::write_json(File::create(bench_dir.join("fetch_manifest.json"))?, &rec)?;
                records.push(rec);
            }
        }
    }

    let report = FetchReport {
        suite,
        total: benchmarks.len(),
        ready,
        dua_missing,
        failed,
        records,
    };
    plan::write_json(File::create(out_dir.join("suite_fetch_report.json"))?, &report)?;
    eprintln!(
        "Fetch suite `{}`: {} ready, {} DUA action required, {} failed (out of {})",
        suite.as_str(),
        report.ready,
        report.dua_missing,
        report.failed,
        report.total
    );
    if strict {
        ensure!(
            report.failed == 0 && report.dua_missing == 0,
            "strict fetch check failed: {} failed, {} missing DUA",
            report.failed,
            report.dua_missing
        );
    }
    Ok(report)
}
