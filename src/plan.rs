use anyhow::{Context, Result, ensure};
use ring::digest::{Context as DigestContext, SHA256, digest};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA: u32 = 1;
const WORKER: &str = include_str!("../workers/train.py");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    schema: u32,
    python: Option<String>,
    models: Vec<Model>,
    benchmarks: Vec<Benchmark>,
    folds: Vec<u32>,
    n_folds: u32,
    #[serde(default)]
    split_seed: u32,
    seeds: Vec<u32>,
    adaptations: Vec<Adaptation>,
    training: Training,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    id: String,
    backend: Backend,
    checkpoint: Option<PathBuf>,
    #[serde(default)]
    overlap: BTreeMap<String, Overlap>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Backend {
    Braindecode {
        architecture: Architecture,
    },
    Command {
        argv: Vec<String>,
        revision: String,
    },
    Adapter {
        script: PathBuf,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        runner: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        native_view: Option<String>,
    },
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Architecture {
    ReveBase,
    Cbramod,
    Csbrain,
    Peeg,
    Labram,
    Eegpt,
    UniversalBrain,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Benchmark {
    id: String,
    bundle: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Adaptation {
    FullFinetune,
    FrozenBackbone,
    FrozenLinear,
    FrozenRich,
    DeployStream,
    CausalOnlineEa,
    RecordingEa,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Overlap {
    #[default]
    Unknown,
    NoneKnown,
    Known,
    PartialTueg,
}

impl Overlap {
    pub fn is_clean(self) -> bool {
        matches!(self, Self::NoneKnown)
    }

    pub fn is_contaminated(self) -> bool {
        matches!(self, Self::Known | Self::PartialTueg)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    #[default]
    Fp32,
    Bf16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassWeighting {
    #[default]
    None,
    Balanced,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Training {
    pub epochs: u32,
    pub batch_size: usize,
    pub loader_workers: u32,
    pub learning_rate: f64,
    pub weight_decay: f64,
    #[serde(default)]
    pub patience: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<Precision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_weighting: Option<ClassWeighting>,
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Checkpoint {
    pub path: PathBuf,
    pub sha256: String,
}

#[derive(Deserialize)]
pub struct Dataset {
    pub schema: u32,
    pub dataset: String,
    pub task: String,
    pub version: String,
    pub sfreq: u32,
    pub channels: Vec<String>,
    pub n_times: usize,
    pub classes: Vec<String>,
    pub samples: Vec<Sample>,
    #[serde(default)]
    pub channel_positions_xyz: Option<Vec<[f32; 3]>>,
    #[serde(default)]
    pub task_type: Option<String>,
}

#[derive(Deserialize)]
pub struct Sample {
    pub id: String,
    pub subject: String,
    pub session: String,
    pub run: String,
    pub label: usize,
    #[serde(default)]
    pub soft_label: Option<Vec<f64>>,
    #[serde(default)]
    pub target: Option<f64>,
    #[serde(default)]
    pub recording_id: Option<String>,
    #[serde(default)]
    pub start_sec: Option<f64>,
    #[serde(default)]
    pub duration_sec: Option<f64>,
}

#[derive(Deserialize, Serialize)]
pub struct DataRef {
    pub bundle: PathBuf,
    pub manifest_sha256: String,
    pub signals_sha256: String,
    signals_bytes: u64,
    signals_mtime_ns: u128,
    pub dataset: String,
    pub task: String,
    pub version: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Partition {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    pub test: Vec<usize>,
}

#[derive(Clone, Deserialize, Serialize)]
pub struct TrialSpec {
    pub model: String,
    pub benchmark: String,
    pub data_sha256: String,
    pub partition_sha256: String,
    pub fold: u32,
    pub seed: u32,
    pub adaptation: Adaptation,
    pub training: Training,
    pub pretraining_overlap: Overlap,
    pub checkpoint: Option<Checkpoint>,
    pub backend: Backend,
}

#[derive(Deserialize, Serialize)]
pub struct Trial {
    pub id: String,
    pub spec: TrialSpec,
}

#[derive(Deserialize, Serialize)]
pub struct Plan {
    pub schema: u32,
    pub n_folds: u32,
    pub split_seed: u32,
    pub python: String,
    pub worker_sha256: String,
    pub datasets: BTreeMap<String, DataRef>,
    pub trials: Vec<Trial>,
}

pub fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    serde_json::from_reader(io::BufReader::new(file))
        .with_context(|| format!("reading {}", path.display()))
}

pub fn write_json(writer: impl Write, value: &impl Serialize) -> Result<()> {
    let mut writer = io::BufWriter::new(writer);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(output, "{byte:02x}").expect("formatting to String");
    }
    output
}

pub fn sha256(bytes: &[u8]) -> String {
    hex(digest(&SHA256, bytes).as_ref())
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    ensure!(
        file.metadata()?.is_file(),
        "{} must be a file",
        path.display()
    );
    let mut hasher = DigestContext::new(&SHA256);
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let len = file.read(&mut buffer)?;
        if len == 0 {
            break;
        }
        hasher.update(&buffer[..len]);
    }
    Ok(hex(hasher.finish().as_ref()))
}

fn trial_id(spec: &TrialSpec, worker_hash: &str) -> Result<String> {
    let identity = sha256(&serde_json::to_vec(&(SCHEMA, spec, worker_hash))?);
    Ok(format!(
        "{}-{}-{}",
        spec.model,
        spec.benchmark,
        &identity[..20]
    ))
}

fn name_ok(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 56
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        && value.as_bytes()[0].is_ascii_alphanumeric()
}

fn nonempty_unique<T: Ord>(items: &[T], name: &str) -> Result<()> {
    ensure!(
        !items.is_empty() && items.iter().collect::<BTreeSet<_>>().len() == items.len(),
        "{name} must be nonempty and unique"
    );
    Ok(())
}

fn validate(config: &Config) -> Result<()> {
    ensure!(
        config.schema == SCHEMA,
        "unsupported config schema {}",
        config.schema
    );
    ensure!(
        !config.models.is_empty() && !config.benchmarks.is_empty(),
        "models and benchmarks must be nonempty"
    );
    nonempty_unique(&config.folds, "folds")?;
    nonempty_unique(&config.seeds, "seeds")?;
    nonempty_unique(&config.adaptations, "adaptations")?;
    ensure!(
        config.n_folds >= 3
            && config
                .folds
                .iter()
                .all(|fold| (1..=config.n_folds).contains(fold)),
        "use at least three subject folds and select folds in 1..=n_folds"
    );
    let training = &config.training;
    ensure!(
        training.epochs > 0
            && training.batch_size > 0
            && training.learning_rate.is_finite()
            && training.learning_rate > 0.0
            && training.weight_decay.is_finite()
            && training.weight_decay >= 0.0,
        "invalid training settings"
    );
    let mut ids = BTreeSet::new();
    for model in &config.models {
        ensure!(
            name_ok(&model.id) && ids.insert(&model.id),
            "invalid or duplicate model id {:?}",
            model.id
        );
        match &model.backend {
            Backend::Braindecode { .. } => ensure!(
                model.checkpoint.is_some(),
                "checkpoint required for {}",
                model.id
            ),
            Backend::Command { argv, revision } => ensure!(
                argv.first().is_some_and(|value| !value.trim().is_empty())
                    && !revision.trim().is_empty(),
                "command and revision required for {}",
                model.id
            ),
            Backend::Adapter { script, .. } => ensure!(
                !script.as_os_str().is_empty(),
                "adapter script required for {}",
                model.id
            ),
        }
    }
    ids.clear();
    for bench in &config.benchmarks {
        ensure!(
            name_ok(&bench.id) && ids.insert(&bench.id),
            "invalid or duplicate benchmark id {:?}",
            bench.id
        );
    }
    for model in &config.models {
        for id in model.overlap.keys() {
            ensure!(
                ids.contains(id),
                "unknown benchmark {id} in overlap for {}",
                model.id
            );
        }
    }
    Ok(())
}

fn data_mtime(time: SystemTime) -> Result<u128> {
    Ok(time.duration_since(UNIX_EPOCH)?.as_nanos())
}

fn dataset_metadata(bundle: &Path) -> Result<Dataset> {
    let dataset: Dataset = read_json(&bundle.join("dataset.json"))?;
    ensure!(
        dataset.schema == SCHEMA
            && !dataset.dataset.trim().is_empty()
            && !dataset.task.trim().is_empty()
            && !dataset.version.trim().is_empty()
            && dataset.sfreq > 0
            && dataset.n_times > 0
            && dataset.classes.len() >= 2
            && !dataset.samples.is_empty(),
        "invalid dataset header in {}",
        bundle.display()
    );
    nonempty_unique(&dataset.classes, "class names")?;
    nonempty_unique(&dataset.channels, "channel names")?;
    ensure!(
        dataset
            .classes
            .iter()
            .chain(&dataset.channels)
            .all(|value| !value.trim().is_empty()),
        "class and channel names must be nonempty"
    );
    let mut ids = BTreeSet::new();
    for sample in &dataset.samples {
        ensure!(
            !sample.id.is_empty()
                && ids.insert(&sample.id)
                && !sample.subject.is_empty()
                && !sample.session.is_empty()
                && !sample.run.is_empty()
                && sample.label < dataset.classes.len(),
            "invalid or duplicate sample {:?}",
            sample.id
        );
    }
    Ok(dataset)
}

fn capture_data(bundle: PathBuf, dataset: &Dataset) -> Result<DataRef> {
    let signals = bundle.join("signals.npy");
    let before = signals
        .metadata()
        .with_context(|| format!("opening {}", signals.display()))?;
    let signals_sha256 = file_sha256(&signals)?;
    let after = signals.metadata()?;
    ensure!(
        before.len() == after.len() && before.modified()? == after.modified()?,
        "signals changed during planning"
    );
    let raw_bytes = dataset
        .samples
        .len()
        .checked_mul(dataset.n_times)
        .and_then(|size| size.checked_mul(dataset.channels.len()))
        .and_then(|size| size.checked_mul(4))
        .context("dataset dimensions overflow")?;
    ensure!(
        after.len() > raw_bytes as u64,
        "signals.npy is too short for the declared float32 array"
    );
    Ok(DataRef {
        manifest_sha256: file_sha256(&bundle.join("dataset.json"))?,
        signals_sha256,
        signals_bytes: after.len(),
        signals_mtime_ns: data_mtime(after.modified()?)?,
        bundle,
        dataset: dataset.dataset.clone(),
        task: dataset.task.clone(),
        version: dataset.version.clone(),
    })
}

pub fn verify_data(data: &DataRef) -> Result<Dataset> {
    let signals_path = data.bundle.join("signals.npy");
    let signals = signals_path
        .metadata()
        .with_context(|| format!("opening {}", signals_path.display()))?;
    ensure!(
        signals.len() == data.signals_bytes
            && data_mtime(signals.modified()?)? == data.signals_mtime_ns,
        "signals changed since planning in {}",
        data.bundle.display()
    );
    ensure!(
        file_sha256(&data.bundle.join("dataset.json"))? == data.manifest_sha256,
        "dataset metadata changed since planning in {}",
        data.bundle.display()
    );
    dataset_metadata(&data.bundle)
}

/// Stratified deterministic subject fold assignment.
///
/// Groups subjects by their class-presence profile (so imbalanced clinical cohorts like Siena,
/// CHB-MIT, ADFTD, and TUAB distribute minority-class patients evenly across folds) and sorts
/// deterministically within each stratum by SHA-256(`"{seed}:{subject}"`).
fn assign_folds(dataset: &Dataset, count: u32, seed: u32) -> Result<BTreeMap<&str, u32>> {
    let mut subj_classes: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
    for sample in &dataset.samples {
        subj_classes
            .entry(sample.subject.as_str())
            .or_default()
            .insert(sample.label);
    }
    ensure!(
        subj_classes.len() >= count as usize,
        "{} has {} subjects for {count} folds",
        dataset.dataset,
        subj_classes.len()
    );
    let mut subjects: Vec<(&str, Vec<usize>)> = subj_classes
        .into_iter()
        .map(|(s, set)| (s, set.into_iter().collect()))
        .collect();
    subjects.sort_by_cached_key(|(subject, profile)| {
        (
            profile.clone(),
            sha256(format!("{seed}:{subject}").as_bytes()),
            *subject,
        )
    });
    Ok(subjects
        .into_iter()
        .enumerate()
        .map(|(i, (subject, _))| (subject, (i % count as usize) as u32 + 1))
        .collect())
}

fn partition(
    dataset: &Dataset,
    assignments: &BTreeMap<&str, u32>,
    count: u32,
    fold: u32,
) -> Result<Partition> {
    let val = fold % count + 1;
    let mut partition = Partition {
        train: Vec::new(),
        validation: Vec::new(),
        test: Vec::new(),
    };
    for (index, sample) in dataset.samples.iter().enumerate() {
        let group = assignments[sample.subject.as_str()];
        if group == fold {
            partition.test.push(index);
        } else if group == val {
            partition.validation.push(index);
        } else {
            partition.train.push(index);
        }
    }
    for (split, indices) in [
        ("train", &partition.train),
        ("validation", &partition.validation),
        ("test", &partition.test),
    ] {
        let labels = indices
            .iter()
            .map(|&index| dataset.samples[index].label)
            .collect::<BTreeSet<_>>();
        ensure!(
            labels.len() == dataset.classes.len(),
            "{} fold {fold} {split} lacks some classes; choose a different split design or dataset",
            dataset.dataset
        );
    }
    Ok(partition)
}

fn configured_program(base: &Path, program: &str) -> Result<String> {
    ensure!(!program.trim().is_empty(), "executable is empty");
    if program.contains('/') {
        return Ok(base
            .join(program)
            .to_str()
            .context("executable path must be UTF-8")?
            .to_owned());
    }
    Ok(program.to_owned())
}

pub fn create(config_path: &Path, output: &Path) -> Result<usize> {
    let config_path = config_path
        .canonicalize()
        .context("resolving config path")?;
    let config: Config = read_json(&config_path)?;
    validate(&config)?;
    let base = config_path
        .parent()
        .context("config has no parent directory")?;
    let python = configured_program(base, config.python.as_deref().unwrap_or("python3"))?;
    let worker_sha256 = sha256(WORKER.as_bytes());
    let mut datasets = BTreeMap::new();
    let mut partition_files = BTreeMap::new();
    let mut partition_keys = BTreeMap::new();
    for benchmark in &config.benchmarks {
        let bundle = base
            .join(&benchmark.bundle)
            .canonicalize()
            .with_context(|| format!("resolving bundle {}", benchmark.bundle.display()))?;
        let dataset = dataset_metadata(&bundle)?;
        let assignments = assign_folds(&dataset, config.n_folds, config.split_seed)?;
        for &fold in &config.folds {
            let split = partition(&dataset, &assignments, config.n_folds, fold)?;
            let raw = serde_json::to_vec(&split)?;
            let hash = sha256(&raw);
            partition_files.insert(hash.clone(), raw);
            partition_keys.insert((benchmark.id.as_str(), fold), hash);
        }
        datasets.insert(benchmark.id.clone(), capture_data(bundle, &dataset)?);
    }
    let mut trials = Vec::new();
    for model in config.models {
        let checkpoint = model
            .checkpoint
            .as_deref()
            .map(|path| -> Result<_> {
                let path = base
                    .join(path)
                    .canonicalize()
                    .with_context(|| format!("resolving checkpoint {}", path.display()))?;
                let sha256 = file_sha256(&path)?;
                ensure!(
                    path.metadata()?.len() > 0,
                    "checkpoint is empty: {}",
                    path.display()
                );
                Ok(Checkpoint { path, sha256 })
            })
            .transpose()?;
        let mut backend = model.backend;
        match &mut backend {
            Backend::Command { argv, .. } => {
                argv[0] = configured_program(base, &argv[0])?;
            }
            Backend::Adapter { script, runner, .. } => {
                *script = base
                    .join(&script)
                    .canonicalize()
                    .with_context(|| format!("resolving adapter {}", script.display()))?;
                if let Some(r) = runner {
                    *r = base
                        .join(&r)
                        .canonicalize()
                        .with_context(|| format!("resolving runner {}", r.display()))?;
                }
            }
            Backend::Braindecode { .. } => {}
        }
        for benchmark in &config.benchmarks {
            let data = &datasets[&benchmark.id];
            let data_sha256 = sha256(&serde_json::to_vec(&(
                &data.manifest_sha256,
                &data.signals_sha256,
            ))?);
            for &fold in &config.folds {
                for &seed in &config.seeds {
                    for &adaptation in &config.adaptations {
                        let spec = TrialSpec {
                            model: model.id.clone(),
                            benchmark: benchmark.id.clone(),
                            data_sha256: data_sha256.clone(),
                            partition_sha256: partition_keys[&(benchmark.id.as_str(), fold)]
                                .clone(),
                            fold,
                            seed,
                            adaptation,
                            training: config.training.clone(),
                            pretraining_overlap: model
                                .overlap
                                .get(&benchmark.id)
                                .copied()
                                .unwrap_or_default(),
                            checkpoint: checkpoint.clone(),
                            backend: backend.clone(),
                        };
                        let id = trial_id(&spec, &worker_sha256)?;
                        trials.push(Trial { id, spec });
                    }
                }
            }
        }
    }
    let plan = Plan {
        schema: SCHEMA,
        n_folds: config.n_folds,
        split_seed: config.split_seed,
        python,
        worker_sha256,
        datasets,
        trials,
    };
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(output)
        .with_context(|| format!("creating new plan directory {}", output.display()))?;
    let partitions = output.join("partitions");
    fs::create_dir(&partitions)?;
    for (hash, bytes) in partition_files {
        fs::write(partitions.join(format!("{hash}.json")), bytes)?;
    }
    fs::write(output.join("train.py"), WORKER)?;
    let manifest = tempfile::NamedTempFile::new_in(output)?;
    write_json(manifest.as_file(), &plan)?;
    manifest.persist_noclobber(output.join("plan.json"))?;
    Ok(plan.trials.len())
}

pub fn load(output: &Path) -> Result<Plan> {
    let plan: Plan = read_json(&output.join("plan.json"))?;
    ensure!(
        plan.schema == SCHEMA && !plan.trials.is_empty(),
        "invalid plan"
    );
    let mut ids = BTreeSet::new();
    for trial in &plan.trials {
        let data = plan
            .datasets
            .get(&trial.spec.benchmark)
            .context("missing dataset in plan")?;
        let identity = sha256(&serde_json::to_vec(&(
            &data.manifest_sha256,
            &data.signals_sha256,
        ))?);
        ensure!(
            identity == trial.spec.data_sha256
                && name_ok(&trial.spec.model)
                && name_ok(&trial.spec.benchmark)
                && trial.id == trial_id(&trial.spec, &plan.worker_sha256)?
                && ids.insert(&trial.id),
            "invalid or duplicate trial id {}",
            trial.id
        );
    }
    Ok(plan)
}

pub fn load_partition(output: &Path, hash: &str) -> Result<Partition> {
    ensure!(
        hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "invalid partition checksum"
    );
    let raw = fs::read(output.join("partitions").join(format!("{hash}.json")))
        .context("reading planned partition")?;
    ensure!(sha256(&raw) == hash, "partition changed since planning");
    Ok(serde_json::from_slice(&raw)?)
}

pub fn worker_path(output: &Path, plan: &Plan) -> Result<PathBuf> {
    let path = output.join("train.py");
    ensure!(
        file_sha256(&path)? == plan.worker_sha256,
        "worker changed since planning"
    );
    Ok(path)
}
