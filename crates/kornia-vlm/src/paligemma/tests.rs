use std::error::Error;
use std::fs;

use hf_hub::HFClientSync;
use serde_json::json;

use super::utils::hub_load_safetensors;
use crate::hub::HubClient;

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
