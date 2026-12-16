//! Native 3D unit-sphere EEG electrode coordinate lookup and montage resolution.
//!
//! Supports Standard 10-05 (343 channels), BioSemi ABC-128 (A1..D32),
//! EGI HydroCel-128 (E1..E128/E129), EGI HydroCel-256 (E1..E256/E257),
//! Double-Banana & arbitrary bipolar midpoints (`FP1-F7`, `FPZ-CZ`, `PZ-OZ`, ...),
//! and Behind-the-Ear wearables (`BTE_L`, `BTE_R`).

use crate::coords_tables::{BIOSEMI_128, EGI_HYDROCEL_128, EGI_HYDROCEL_256, STANDARD_1005};
use anyhow::{Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MontageKind {
    #[default]
    Auto,
    Standard1005,
    Biosemi128,
    Egi128,
    Egi256,
    Bipolar,
    WearableBte,
    CustomMni,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelCoord {
    /// Unit-sphere 3D position in RAS head coordinates (+X right, +Y anterior, +Z superior).
    pub xyz: [f32; 3],
    /// Unit orientation vector from cathode to anode for bipolar derivations, or `[0, 0, 0]` for monopolar.
    pub bipolar_dir: [f32; 3],
    /// True if resolved as a bipolar channel pair (`A-B`).
    pub is_bipolar: bool,
}

impl ChannelCoord {
    pub fn monopolar(xyz: [f32; 3]) -> Self {
        Self {
            xyz: normalize3(xyz),
            bipolar_dir: [0.0, 0.0, 0.0],
            is_bipolar: false,
        }
    }

    pub fn bipolar(anode: [f32; 3], cathode: [f32; 3]) -> Self {
        let sum = [
            anode[0] + cathode[0],
            anode[1] + cathode[1],
            anode[2] + cathode[2],
        ];
        let diff = [
            anode[0] - cathode[0],
            anode[1] - cathode[1],
            anode[2] - cathode[2],
        ];
        let mid = if norm3(sum) > 1e-6 {
            normalize3(sum)
        } else {
            normalize3(anode)
        };
        let dir = if norm3(diff) > 1e-6 {
            normalize3(diff)
        } else {
            [0.0, 0.0, 0.0]
        };
        Self {
            xyz: mid,
            bipolar_dir: dir,
            is_bipolar: true,
        }
    }
}

fn norm3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

pub fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let n = norm3(v);
    if n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn lookup_sorted(table: &[(&str, [f32; 3])], key: &str) -> Option<[f32; 3]> {
    table
        .binary_search_by_key(&key, |&(name, _)| name)
        .ok()
        .map(|idx| table[idx].1)
}

/// Strip common EEG acquisition prefixes/suffixes without destroying bipolar hyphens.
pub fn clean_label(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_uppercase();
    for prefix in ["EEG ", "EEG-", "EEG_", "POL ", "POL-"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim().to_owned();
            break;
        }
    }
    s = s.replace('.', "");
    for suffix in ["-REF", "_REF", "-LE", "-AVG", "-AR", "-CAR", "-COMMON", "-G2"] {
        if let Some(rest) = s.strip_suffix(suffix) {
            s = rest.trim().to_owned();
            break;
        }
    }
    s
}

/// Map classical 10-20 legacy aliases and behind-the-ear shorthand to canonical keys.
fn alias_monopolar(clean: &str) -> &str {
    match clean {
        "T3" => "T7",
        "T4" => "T8",
        "T5" => "P7",
        "T6" => "P8",
        "M1" => "TP9",
        "M2" => "TP10",
        "REF" | "VREF" => "CZ",
        "CB1" => "PO9",
        "CB2" => "PO10",
        _ => clean,
    }
}

/// Behind-the-ear wearable coordinates (left/right post-auricular mastoid region).
fn lookup_bte(clean: &str) -> Option<[f32; 3]> {
    match clean {
        "BTE_L" | "BTE-L" | "BTEL" | "BTE_LEFT" | "BTE1" | "EAR_L" | "CEEG_L" => {
            Some(normalize3([-0.7955, -0.4322, -0.4247]))
        }
        "BTE_R" | "BTE-R" | "BTER" | "BTE_RIGHT" | "BTE2" | "EAR_R" | "CEEG_R" => {
            Some(normalize3([0.7952, -0.4341, -0.4233]))
        }
        "BTE_L_TOP" | "BTE_LT" | "BTE3" => Some(normalize3([-0.8200, -0.3900, -0.3100])),
        "BTE_L_BOT" | "BTE_LB" | "BTE4" => Some(normalize3([-0.7700, -0.4600, -0.4900])),
        "BTE_R_TOP" | "BTE_RT" | "BTE5" => Some(normalize3([0.8200, -0.3900, -0.3100])),
        "BTE_R_BOT" | "BTE_RB" | "BTE6" => Some(normalize3([0.7700, -0.4600, -0.4900])),
        _ => None,
    }
}

fn is_biosemi_label(clean: &str) -> bool {
    let bytes = clean.as_bytes();
    if bytes.len() < 2 || bytes.len() > 3 {
        return false;
    }
    if !matches!(bytes[0], b'A' | b'B' | b'C' | b'D') {
        return false;
    }
    clean[1..]
        .parse::<u16>()
        .is_ok_and(|num| (1..=32).contains(&num))
}

fn parse_egi_number(clean: &str) -> Option<u16> {
    let rest = clean
        .strip_prefix('E')
        .or_else(|| clean.strip_prefix("CH"))?;
    rest.parse::<u16>().ok()
}

/// Automatically infer the most appropriate montage table from a full channel list.
pub fn detect_montage(labels: &[String]) -> MontageKind {
    if labels.is_empty() {
        return MontageKind::Standard1005;
    }
    let cleaned: Vec<String> = labels.iter().map(|s| clean_label(s)).collect();
    let n = cleaned.len();

    let bte_hits = cleaned.iter().filter(|s| lookup_bte(s).is_some()).count();
    if bte_hits > 0 && bte_hits * 2 >= n {
        return MontageKind::WearableBte;
    }

    let bipolar_hits = cleaned
        .iter()
        .filter(|s| lookup_bte(s).is_none() && s.contains('-'))
        .count();
    if bipolar_hits > 0 && bipolar_hits * 2 >= n {
        return MontageKind::Bipolar;
    }

    // BioSemi ABC-128: avoid false match on 10-20 A1/A2 earlobes by requiring non-earlobe BioSemi labels.
    let biosemi_hits = cleaned.iter().filter(|s| is_biosemi_label(s)).count();
    let has_non_earlobe_biosemi = cleaned
        .iter()
        .any(|s| is_biosemi_label(s) && s != "A1" && s != "A2");
    if has_non_earlobe_biosemi && biosemi_hits * 2 >= n {
        return MontageKind::Biosemi128;
    }

    // EGI HydroCel-128 / 256.
    let mut egi_hits = 0usize;
    let mut max_egi = 0u16;
    for s in &cleaned {
        if let Some(num) = parse_egi_number(s)
            && (1..=257).contains(&num)
        {
            egi_hits += 1;
            max_egi = max_egi.max(num);
        }
    }
    if egi_hits > 0 && egi_hits * 2 >= n {
        return if max_egi > 129 || n > 140 {
            MontageKind::Egi256
        } else {
            MontageKind::Egi128
        };
    }

    MontageKind::Standard1005
}

fn lookup_monopolar_xyz(clean: &str, montage: MontageKind) -> Option<[f32; 3]> {
    if let Some(pos) = lookup_bte(clean) {
        return Some(pos);
    }
    let key = alias_monopolar(clean);
    match montage {
        MontageKind::Biosemi128 => {
            lookup_sorted(BIOSEMI_128, key).or_else(|| lookup_sorted(STANDARD_1005, key))
        }
        MontageKind::Egi128 => {
            if key == "E129" || key == "CZ" {
                return lookup_sorted(STANDARD_1005, "CZ");
            }
            lookup_sorted(EGI_HYDROCEL_128, key).or_else(|| lookup_sorted(STANDARD_1005, key))
        }
        MontageKind::Egi256 => {
            if key == "E257" || key == "CZ" {
                return lookup_sorted(STANDARD_1005, "CZ");
            }
            lookup_sorted(EGI_HYDROCEL_256, key).or_else(|| lookup_sorted(STANDARD_1005, key))
        }
        MontageKind::WearableBte => {
            lookup_bte(key).or_else(|| lookup_sorted(STANDARD_1005, key))
        }
        MontageKind::Standard1005 | MontageKind::Bipolar | MontageKind::Auto | MontageKind::CustomMni => {
            lookup_sorted(STANDARD_1005, key)
                .or_else(|| {
                    if key != "A1" && key != "A2" {
                        lookup_sorted(BIOSEMI_128, key)
                    } else {
                        None
                    }
                })
                .or_else(|| lookup_sorted(EGI_HYDROCEL_128, key))
                .or_else(|| lookup_sorted(EGI_HYDROCEL_256, key))
        }
    }
}

/// Resolve a single channel label (monopolar, bipolar `A-B`, BioSemi, EGI, or BTE) into 3D unit-sphere coordinates.
pub fn lookup_channel(raw_label: &str, montage: MontageKind) -> Option<ChannelCoord> {
    let clean = clean_label(raw_label);
    if clean.is_empty() {
        return None;
    }
    // Check BTE first so `BTE-L` isn't split at its hyphen.
    if let Some(pos) = lookup_bte(&clean) {
        return Some(ChannelCoord::monopolar(pos));
    }
    // Check bipolar `ANODE-CATHODE` derivations (e.g. `FP1-F7`, `FPZ-CZ`, `PZ-OZ`, `F3-M2`).
    if let Some((anode, cathode)) = clean.split_once('-') {
        let a = lookup_monopolar_xyz(anode.trim(), montage);
        let b = lookup_monopolar_xyz(cathode.trim(), montage);
        if let (Some(va), Some(vb)) = (a, b) {
            return Some(ChannelCoord::bipolar(va, vb));
        }
    }
    lookup_monopolar_xyz(&clean, montage).map(ChannelCoord::monopolar)
}

/// Resolve an ordered list of EEG channel names using explicit or auto-detected montage tables.
pub fn resolve_channels(labels: &[String], hint: MontageKind) -> Result<Vec<ChannelCoord>> {
    let effective = if hint == MontageKind::Auto {
        detect_montage(labels)
    } else {
        hint
    };
    let mut coords = Vec::with_capacity(labels.len());
    let mut missing = Vec::new();
    for label in labels {
        match lookup_channel(label, effective) {
            Some(c) => coords.push(c),
            None => missing.push(label.as_str()),
        }
    }
    if !missing.is_empty() {
        bail!(
            "could not resolve {} channel(s) under {:?}: {}",
            missing.len(),
            effective,
            missing.join(", ")
        );
    }
    Ok(coords)
}

/// Canonical 16-channel clinical Double-Banana longitudinal bipolar montage labels.
pub const DOUBLE_BANANA_16: &[&str] = &[
    "FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP2-F8", "F8-T4", "T4-T6", "T6-O2", "FP1-F3", "F3-C3",
    "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
];

/// Canonical 19-channel clinical 10-20 montage labels.
pub const CLINICAL_10_20_19: &[&str] = &[
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz",
    "P4", "P8", "O1", "O2",
];
