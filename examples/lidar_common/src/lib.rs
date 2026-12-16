//! Helpers shared by the LiDAR odometry examples.

use std::path::Path;

/// Runs `f` on a worker of rayon's global pool, so kornia-3d's parallel
/// calls start on a pool thread: with one thread they run inline, and with
/// more the caller takes part instead of sleeping while the pool works (a
/// sleeping caller lets the CPU governor lower the clock).
#[cfg(feature = "rayon")]
pub fn run_on_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    rayon::scope(|_| f())
}

/// Runs `f` (no rayon: on the calling thread).
#[cfg(not(feature = "rayon"))]
pub fn run_on_pool<T>(f: impl FnOnce() -> T) -> T {
    f()
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a symlink at `path` is replaced, never followed.
fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.tmp"));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Writes a viewer dataset (scripts/lidar/viz): `viz.json` and
/// little-endian f32 xyz rows in `poses.f32`, `map.f32` and `scans.f32`
/// (`(frame, points)` per kept scan).
pub fn write_viz(
    dir: &Path,
    dims: u8,
    poses: &[[f64; 3]],
    map: &[[f64; 3]],
    scans: &[(usize, Vec<[f64; 3]>)],
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    // The index goes last: a failed export leaves no index, never a mix.
    match std::fs::remove_file(dir.join("viz.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let f32s = |rows: &mut dyn Iterator<Item = &[f64; 3]>| -> Vec<u8> {
        rows.flat_map(|p| p.map(|v| (v as f32).to_le_bytes()))
            .flatten()
            .collect()
    };
    replace_file(&dir.join("poses.f32"), &f32s(&mut poses.iter()))?;
    replace_file(&dir.join("map.f32"), &f32s(&mut map.iter()))?;
    replace_file(
        &dir.join("scans.f32"),
        &f32s(&mut scans.iter().flat_map(|(_, s)| s)),
    )?;
    let list: Vec<String> = scans
        .iter()
        .map(|(n, s)| format!("[{n},{}]", s.len()))
        .collect();
    let index = format!(
        r#"{{"dims":{dims},"poses":{},"map":{},"scans":[{}]}}"#,
        poses.len(),
        map.len(),
        list.join(",")
    );
    replace_file(&dir.join("viz.json"), index.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::write_viz;

    #[test]
    fn failed_export_leaves_no_index_and_a_retry_recovers() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("lidar_common_viz_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("viz.json"), b"stale")?;
        // A directory at `map.f32` makes its rename fail.
        std::fs::create_dir(dir.join("map.f32"))?;
        let poses = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]];
        let map = [[4.0, 5.0, 6.0]];
        let scans = vec![(1, vec![[7.0, 8.0, 9.0]])];
        assert!(write_viz(&dir, 3, &poses, &map, &scans).is_err());
        assert!(!dir.join("viz.json").exists());

        std::fs::remove_dir(dir.join("map.f32"))?;
        // Retry with other poses: the failed run's `poses.f32` must be replaced.
        let poses = [[-1.5, 0.25, 2.0], [3.0, -4.0, 0.5]];
        write_viz(&dir, 3, &poses, &map, &scans)?;
        assert_eq!(
            std::fs::read_to_string(dir.join("viz.json"))?,
            r#"{"dims":3,"poses":2,"map":1,"scans":[[1,1]]}"#
        );
        let bytes = std::fs::read(dir.join("poses.f32"))?;
        let (rows, rest) = bytes.as_chunks::<4>();
        assert!(rest.is_empty());
        let decoded: Vec<f32> = rows.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(decoded, [-1.5, 0.25, 2.0, 3.0, -4.0, 0.5]);
        assert_eq!(std::fs::metadata(dir.join("map.f32"))?.len(), 12);
        assert_eq!(std::fs::metadata(dir.join("scans.f32"))?.len(), 12);
        std::fs::remove_dir_all(&dir)
    }
}
