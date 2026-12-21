//! Snapshot regression tests for `find_contours`.
//!
//! For each (fixture, mode, method) combo we compute a FNV-1a 64-bit hash of
//! the canonical JSON output and compare it against the hash recorded in
//! `tests/snapshots/digests.txt`. Any unintentional change to find_contours'
//! output flips a hash and fails the test.
//!
//! The full JSON files themselves live in `tests/snapshots/*.json` (gitignored,
//! ~1.6 MB total). Regenerate with:
//!
//! ```bash
//! bash crates/kornia-imgproc/examples/dump_snapshots.sh
//! ```
//!
//! To intentionally update the recorded hashes after an algorithm change:
//!
//! ```bash
//! UPDATE_DIGESTS=1 cargo test --release -p kornia-imgproc --test contours_snapshots -- --nocapture
//! ```
//!
//! The fixture PNGs in `examples/data` are required in both test and update mode.

use kornia_image::{Image, ImageSize};
use kornia_imgproc::contours::{find_contours, ContourApproximationMode, RetrievalMode};
use std::error::Error;
use std::fmt::Write as _;
use std::path::PathBuf;

// The last field pins the contour count independently of digest regeneration.
// OpenCV 4.13.0: imread, cvtColor(COLOR_BGR2GRAY), threshold(127, 1, THRESH_BINARY),
// then findContours with the listed retrieval and approximation modes.
const COMBOS: &[(&str, RetrievalMode, ContourApproximationMode, usize)] = &[
    (
        "pic1_external_simple",
        RetrievalMode::External,
        ContourApproximationMode::Simple,
        1,
    ),
    (
        "pic1_external_none",
        RetrievalMode::External,
        ContourApproximationMode::None,
        1,
    ),
    (
        "pic1_list_simple",
        RetrievalMode::List,
        ContourApproximationMode::Simple,
        17,
    ),
    (
        "pic1_list_none",
        RetrievalMode::List,
        ContourApproximationMode::None,
        17,
    ),
    (
        "pic2_external_simple",
        RetrievalMode::External,
        ContourApproximationMode::Simple,
        1,
    ),
    (
        "pic2_external_none",
        RetrievalMode::External,
        ContourApproximationMode::None,
        1,
    ),
    (
        "pic3_external_simple",
        RetrievalMode::External,
        ContourApproximationMode::Simple,
        1,
    ),
    (
        "pic3_external_none",
        RetrievalMode::External,
        ContourApproximationMode::None,
        1,
    ),
    (
        "pic3_list_simple",
        RetrievalMode::List,
        ContourApproximationMode::Simple,
        121,
    ),
    (
        "pic3_list_none",
        RetrievalMode::List,
        ContourApproximationMode::None,
        121,
    ),
    (
        "pic4_external_simple",
        RetrievalMode::External,
        ContourApproximationMode::Simple,
        806,
    ),
    (
        "pic4_external_none",
        RetrievalMode::External,
        ContourApproximationMode::None,
        806,
    ),
    (
        "pic4_list_simple",
        RetrievalMode::List,
        ContourApproximationMode::Simple,
        863,
    ),
    (
        "pic4_list_none",
        RetrievalMode::List,
        ContourApproximationMode::None,
        863,
    ),
];

/// FNV-1a 64-bit. Stable across Rust versions, no deps, plenty of bits to detect changes.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Canonical JSON emission — must byte-match `dump_contours.rs` output so the
/// hash computed here matches the hash of the on-disk snapshot file.
fn emit_json(contours: &[Vec<[i32; 2]>]) -> String {
    let mut s = String::with_capacity(contours.len() * 64);
    s.push_str("{\"contours\": [");
    for (i, c) in contours.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('[');
        for (j, p) in c.iter().enumerate() {
            if j > 0 {
                s.push(',');
            }
            // dump_contours uses println! (trailing \n) for the outer wrapper
            // and print! for each [x,y] — match exactly.
            write!(&mut s, "[{},{}]", p[0], p[1]).unwrap();
        }
        s.push(']');
    }
    s.push_str("]}\n");
    s
}

fn load_binary(name: &str) -> Result<Image<u8, 1>, Box<dyn Error>> {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "examples", "data", name]
        .iter()
        .collect();
    let rgb = kornia_io::png::read_image_png_rgb8(&path)?;
    let (w, h) = (rgb.width(), rgb.height());
    let mut gray = Image::<u8, 1>::from_size_val(
        ImageSize {
            width: w,
            height: h,
        },
        0,
    )?;
    kornia_imgproc::color::gray_from_rgb_u8(&rgb, &mut gray)?;
    let mut bw = Image::<u8, 1>::from_size_val(
        ImageSize {
            width: w,
            height: h,
        },
        0,
    )?;
    kornia_imgproc::threshold::threshold_binary(&gray, &mut bw, 127, 1)?;
    Ok(bw)
}

fn fixture_name(combo_name: &str) -> &'static str {
    match &combo_name[..4] {
        "pic1" => "pic1.png",
        "pic2" => "pic2.png",
        "pic3" => "pic3.png",
        "pic4" => "pic4.png",
        _ => unreachable!(),
    }
}

fn read_digests() -> std::collections::HashMap<String, String> {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "tests",
        "snapshots",
        "digests.txt",
    ]
    .iter()
    .collect();
    // In UPDATE mode (or first run after deletion) the file may be absent — that
    // is not a test failure; we'll write it next.
    let Ok(text) = std::fs::read_to_string(&path) else {
        return std::collections::HashMap::new();
    };
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace();
            let hash = it.next().unwrap().to_string();
            let name = it.next().unwrap().to_string();
            (name, hash)
        })
        .collect()
}

#[test]
fn snapshot_digests_match() {
    let expected = read_digests();
    let update = std::env::var("UPDATE_DIGESTS").is_ok();

    let mut new_digests: Vec<(String, String)> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();

    for &(combo, mode, method, expected_count) in COMBOS {
        let fixture = fixture_name(combo);
        let img = load_binary(fixture)
            .unwrap_or_else(|err| panic!("failed to load contour fixture {fixture}: {err}"));
        let r = find_contours(&img, mode, method)
            .unwrap_or_else(|e| panic!("{combo}: find_contours failed: {e:?}"));
        assert_eq!(
            r.contours.len(),
            expected_count,
            "{combo}: contour count differs from OpenCV"
        );
        let json = emit_json(&r.contours);
        let got = format!("{:016x}", fnv1a64(json.as_bytes()));
        let key = format!("kornia_{combo}.json");

        if update {
            new_digests.push((key.clone(), got));
            continue;
        }
        match expected.get(&key) {
            None => mismatches.push(format!("  {key}: missing from digests.txt (got {got})")),
            Some(exp) if exp != &got => {
                mismatches.push(format!("  {key}: expected {exp}, got {got}",))
            }
            Some(_) => {}
        }
    }

    if update {
        let mut out =
            String::from("# FNV-1a64 hashes of canonical JSON output of find_contours.\n");
        out.push_str("# Format: <hex64>  <kornia_<fixture>_<mode>_<method>.json>\n");
        out.push_str("# Regenerate: UPDATE_DIGESTS=1 cargo test ... --test contours_snapshots -- --nocapture\n");
        new_digests.sort();
        for (name, hash) in &new_digests {
            out.push_str(&format!("{hash}  {name}\n"));
        }
        let path: PathBuf = [
            env!("CARGO_MANIFEST_DIR"),
            "tests",
            "snapshots",
            "digests.txt",
        ]
        .iter()
        .collect();
        std::fs::write(&path, out).expect("write digests.txt");
        eprintln!("UPDATED {path:?} with {} entries", new_digests.len());
        return;
    }

    assert!(
        mismatches.is_empty(),
        "snapshot digest mismatches:\n{}\n\nIf the change is intentional, regenerate with:\n  bash crates/kornia-imgproc/examples/dump_snapshots.sh\n  UPDATE_DIGESTS=1 cargo test --release -p kornia-imgproc --test contours_snapshots -- --nocapture",
        mismatches.join("\n"),
    );
}
