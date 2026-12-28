// Taken from candle-examples
use super::PaligemmaError;
use crate::hub::{is_plain_path, snapshot_commit, HubClient};
use std::{collections::HashSet, fs, path::PathBuf};

/// Loads the safetensors files for a model from the hub based on a json index file.
pub(super) fn hub_load_safetensors(
    client: &HubClient,
    repo_id: &str,
    revision: Option<&str>,
    json_file: &str,
) -> Result<Vec<PathBuf>, PaligemmaError> {
    let index_path = client.download_file(repo_id, json_file, revision)?;
    let index_file = fs::File::open(&index_path)?;
    let json: serde_json::Value =
        serde_json::from_reader(&index_file).map_err(candle_core::Error::wrap)?;
    let weight_map = match json.get("weight_map") {
        None => {
            return Err(candle_core::Error::Msg(format!("no weight map in {index_path:?}")).into())
        }
        Some(serde_json::Value::Object(map)) => map,
        Some(_) => {
            return Err(candle_core::Error::Msg(format!(
                "weight map in {index_path:?} is not a map"
            ))
            .into())
        }
    };

    let mut safetensors_files = HashSet::new();
    for value in weight_map.values() {
        if let Some(file) = value.as_str() {
            // The index file is remote content: only accept plain `.safetensors` file names so a
            // tampered index cannot make us resolve paths outside the repo snapshot.
            let is_plain_name =
                is_plain_path(file) && !file.contains('/') && file.ends_with(".safetensors");
            if !is_plain_name {
                return Err(candle_core::Error::Msg(format!(
                    "invalid safetensors file name in weight map: {file:?}"
                ))
                .into());
            }
            safetensors_files.insert(file.to_string());
        }
    }

    let index_commit = snapshot_commit(&index_path);
    let shard_revision = index_commit.or(revision);
    let safetensors_files = safetensors_files
        .iter()
        .map(|v| {
            let shard = client.download_file(repo_id, v, shard_revision)?;
            if index_commit.is_some() && shard != index_path.with_file_name(v) {
                return Err(PaligemmaError::SnapshotMismatch(shard, index_path.clone()));
            }
            Ok(shard)
        })
        .collect::<Result<Vec<_>, PaligemmaError>>()?;

    Ok(safetensors_files)
}
