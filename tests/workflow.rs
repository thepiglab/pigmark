use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn command(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pigmark"))
        .args(args)
        .output()
        .unwrap()
}

fn success(args: &[&str]) -> Output {
    let output = command(args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn plan_retry_and_score_an_independent_worker() {
    let temp = tempfile::tempdir().unwrap();
    let bundle = temp.path().join("bundle");
    fs::create_dir(&bundle).unwrap();
    let samples = (0..6)
        .map(|i| {
            json!({
                "id": format!("epoch-{i}"), "subject": format!("person-{}", i / 2),
                "session": "session-0", "run": "run-0", "label": i % 2
            })
        })
        .collect::<Vec<_>>();
    fs::write(
        bundle.join("dataset.json"),
        serde_json::to_vec(&json!({
            "schema": 1, "dataset": "fixture", "task": "binary", "version": "v1", "sfreq": 200,
            "channels": ["C3"], "n_times": 1, "classes": ["a", "b"], "samples": samples
        }))
        .unwrap(),
    )
    .unwrap();
    let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (6, 1, 1), }";
    let mut array = b"\x93NUMPY\x01\x00".to_vec();
    let header_size = (header.len() + 11).div_ceil(64) * 64 - 10;
    array.extend_from_slice(&(header_size as u16).to_le_bytes());
    array.extend_from_slice(header.as_bytes());
    array.resize(10 + header_size - 1, b' ');
    array.push(b'\n');
    array.extend([0; 24]);
    fs::write(bundle.join("signals.npy"), array).unwrap();

    let worker = temp.path().join("worker.py");
    let program = r#"
import json
from pathlib import Path
import sys
request = json.loads(Path(sys.argv[1]).read_text())
test = request['partition']['test']
data = json.loads((Path(request['dataset']['bundle']) / 'dataset.json').read_text())
rows = [{'index': i, 'class': data['samples'][i]['label']} for i in test]
Path(sys.argv[2]).write_text(json.dumps({
    'schema': 1, 'trial_id': request['trial']['id'], 'predictions': rows
}))
"#;
    fs::write(
        &worker,
        program.replace("for i in test", "for i in [test[0]] * len(test)"),
    )
    .unwrap();
    let config = temp.path().join("config.json");
    fs::write(&config, serde_json::to_vec(&json!({
        "schema": 1, "n_folds": 3, "folds": [1], "seeds": [0],
        "adaptations": ["frozen_backbone", "full_finetune"],
        "models": [{
            "id": "fixture", "backend": {"kind": "command", "argv": ["python3", worker], "revision": "test"}
        }],
        "benchmarks": [{"id": "fixture", "bundle": bundle}],
        "training": {"epochs": 1, "batch_size": 2, "loader_workers": 0, "learning_rate": 0.001, "weight_decay": 0.0}
    })).unwrap()).unwrap();
    let plan_path = temp.path().join("plan space");
    let plan = plan_path.to_str().unwrap();
    success(&[
        "plan",
        "--config",
        config.to_str().unwrap(),
        "--output",
        plan,
    ]);
    let manifest: Value =
        serde_json::from_slice(&fs::read(plan_path.join("plan.json")).unwrap()).unwrap();
    let trials = manifest["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    let first = &trials[0];
    let hash = first["spec"]["partition_sha256"].as_str().unwrap();
    assert_eq!(trials[1]["spec"]["partition_sha256"], hash);
    let partition: Value = serde_json::from_slice(
        &fs::read(plan_path.join("partitions").join(format!("{hash}.json"))).unwrap(),
    )
    .unwrap();
    let groups = ["train", "validation", "test"].map(|split| {
        partition[split]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| {
                samples[i.as_u64().unwrap() as usize]["subject"]
                    .as_str()
                    .unwrap()
            })
            .collect::<BTreeSet<_>>()
    });
    assert!(groups[0].is_disjoint(&groups[1]));
    assert!(groups[0].is_disjoint(&groups[2]));
    assert!(groups[1].is_disjoint(&groups[2]));

    let run_args = ["run", "--plan", plan, "--device", "cpu", "--index", "0"];
    let failed = command(&run_args);
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("duplicate or out-of-split"));
    assert!(
        !command(&["report", "--plan", plan, "--strict"])
            .status
            .success()
    );

    fs::write(&worker, program).unwrap();
    success(&run_args);
    assert!(String::from_utf8_lossy(&success(&run_args).stderr).contains("Skip completed"));
    success(&["run", "--plan", plan, "--device", "cpu", "--index", "1"]);
    let report = success(&["report", "--plan", plan, "--strict"]);
    assert_eq!(
        String::from_utf8_lossy(&report.stdout)
            .matches("\"completed\"")
            .count(),
        2
    );
    let result: Value = serde_json::from_slice(
        &fs::read(
            plan_path
                .join("runs")
                .join(first["id"].as_str().unwrap())
                .join("result.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(result["scores"]["balanced_accuracy"], 1.0);
    assert_eq!(result["scores"]["f1_macro"], 1.0);
    assert_eq!(result["scores"]["kappa"], 1.0);

    let array = success(&["slurm-script", "--plan", plan]).stdout;
    assert!(String::from_utf8_lossy(&array).contains("#SBATCH --array=0-1%17"));
    let mut bash = Command::new("bash")
        .arg("-n")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    bash.stdin.take().unwrap().write_all(&array).unwrap();
    assert!(bash.wait().unwrap().success());
}
