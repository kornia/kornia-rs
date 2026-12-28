use std::collections::HashSet;
use std::error::Error;
use std::fs;

use hf_hub::HFClientSync;
use serde_json::json;

use super::utils::hub_load_safetensors;
use super::PaligemmaError;
use crate::hub::{mock_hub, HubClient};

#[test]
fn index_accepts_only_plain_safetensors_names() -> Result<(), Box<dyn Error>> {
    const INDEX: &str = "model.safetensors.index.json";
    let cache = tempfile::tempdir()?;
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let snapshot = cache.path().join("models--owner--name/snapshots").join(sha);
    fs::create_dir_all(&snapshot)?;
    // Nothing listens on this port, so only cached files resolve.
    let inner = hf_hub::HFClient::builder()
        .cache_dir(cache.path())
        .endpoint("http://127.0.0.1:1")
        .retry_max_attempts(0)
        .build()?;
    let client = HubClient::from_raw(HFClientSync::from_inner(inner)?);
    let load = |file: &str| -> Result<_, Box<dyn Error>> {
        let index = json!({"weight_map": {"a": file}});
        fs::write(snapshot.join(INDEX), index.to_string())?;
        Ok(hub_load_safetensors(
            &client,
            "owner/name",
            Some(sha),
            INDEX,
        ))
    };

    let shard = snapshot.join("model.safetensors");
    fs::write(&shard, "")?;
    assert_eq!(load("model.safetensors")??, [shard]);
    for file in [
        "",
        "..",
        "model.bin",
        "sub/model.safetensors",
        "../model.safetensors",
        "/model.safetensors",
        r"sub\model.safetensors",
        "C:outside.safetensors",
        "x\0.safetensors",
    ] {
        let err = load(file)?.unwrap_err().to_string();
        assert!(
            err.contains("invalid safetensors file name"),
            "{file:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn hub_shards_come_from_the_commit_of_the_index() -> Result<(), Box<dyn Error>> {
    const INDEX: &str = "model.safetensors.index.json";
    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let (one, two) = ("one.safetensors", "two.safetensors");
    let hub = tempfile::tempdir()?;
    for commit in [A, B] {
        let dir = hub.path().join(commit);
        fs::create_dir_all(&dir)?;
        let index = json!({"weight_map": {"x": one, "y": two}});
        fs::write(dir.join(INDEX), index.to_string())?;
        fs::write(dir.join(one), commit)?;
        fs::write(dir.join(two), commit)?;
    }

    // `main` moved from A to B after the index and the first shard were cached at A. A Hub that
    // answers a request for A with B must not have its shard accepted either.
    for (commit_of_a, mixed) in [(A, false), (B, true)] {
        let cache = tempfile::tempdir()?;
        let repo = cache.path().join("models--owner--name");
        let snapshot = repo.join("snapshots").join(A);
        fs::create_dir_all(repo.join("refs"))?;
        fs::create_dir_all(&snapshot)?;
        fs::write(repo.join("refs/main"), A)?;
        for file in [INDEX, one] {
            fs::copy(hub.path().join(A).join(file), snapshot.join(file))?;
        }
        let commits = vec![("main", B), (A, commit_of_a)];
        let (endpoint, requests) = mock_hub(hub.path().to_path_buf(), commits)?;
        let inner = hf_hub::HFClient::builder()
            .cache_dir(cache.path())
            .endpoint(endpoint)
            .retry_max_attempts(0)
            .build()?;
        let client = HubClient::from_raw(HFClientSync::from_inner(inner)?);
        let result = hub_load_safetensors(&client, "owner/name", Some("main"), INDEX);

        if mixed {
            assert!(
                matches!(&result, Err(PaligemmaError::SnapshotMismatch(shard, index))
                    if *shard == repo.join("snapshots").join(B).join(two)
                        && *index == snapshot.join(INDEX)),
                "{result:?}"
            );
        } else {
            let paths = result?;
            assert_eq!(
                paths.into_iter().collect::<HashSet<_>>(),
                HashSet::from([snapshot.join(one), snapshot.join(two)])
            );
            assert!(!repo.join("snapshots").join(B).exists());
        }
        // Only the missing shard was requested, and only at the commit of the index.
        let requests = requests.lock().map_err(|e| e.to_string())?;
        assert!(!requests.is_empty());
        assert!(
            requests.iter().all(|r| *r == format!("{A}/{two}")),
            "{requests:?}"
        );
    }

    // When `snapshot_commit` yields `None` (index nested under a subdirectory), shard downloads
    // fall back to `revision` without enforcing snapshot equality.
    let cache = tempfile::tempdir()?;
    let snapshot = cache.path().join("models--owner--name/snapshots").join(A);
    fs::create_dir_all(snapshot.join("sub"))?;
    fs::write(
        snapshot.join("sub").join(INDEX),
        json!({"weight_map": {"x": one}}).to_string(),
    )?;
    fs::write(snapshot.join(one), A)?;
    let inner = hf_hub::HFClient::builder()
        .cache_dir(cache.path())
        .endpoint("http://127.0.0.1:1")
        .retry_max_attempts(0)
        .build()?;
    let client = HubClient::from_raw(HFClientSync::from_inner(inner)?);
    let paths = hub_load_safetensors(&client, "owner/name", Some(A), &format!("sub/{INDEX}"))?;
    assert_eq!(paths, [snapshot.join(one)]);
    Ok(())
}
