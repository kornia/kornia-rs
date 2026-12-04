// Taken from candle-examples
use hf_hub::{HFRepositorySync, RepoTypeModel};
use std::{collections::HashSet, fs, path::PathBuf};

/// Loads the safetensors files for a model from the hub based on a json index file.
pub fn hub_load_safetensors(
    repo: &HFRepositorySync<RepoTypeModel>,
    revision: &str,
    json_file: &str,
) -> candle_core::Result<Vec<PathBuf>> {
    let json_file = repo
        .download_file()
        .filename(json_file)
        .revision(revision)
        .send()
        .map_err(candle_core::Error::wrap)?;
    let json_file = fs::File::open(json_file)?;
    let json: serde_json::Value =
        serde_json::from_reader(&json_file).map_err(candle_core::Error::wrap)?;
    let weight_map = match json.get("weight_map") {
        None => candle_core::bail!("no weight map in {json_file:?}"),
        Some(serde_json::Value::Object(map)) => map,
        Some(_) => candle_core::bail!("weight map in {json_file:?} is not a map"),
    };

    let mut safetensors_files = HashSet::new();
    for value in weight_map.values() {
        if let Some(file) = value.as_str() {
            // The index file is remote content: only accept plain `.safetensors` file names so a
            // tampered index cannot make us resolve paths outside the repo snapshot.
            let is_plain_name = !file.is_empty()
                && !file.contains(['/', '\\'])
                && file != ".."
                && file.ends_with(".safetensors");
            if !is_plain_name {
                candle_core::bail!("invalid safetensors file name in weight map: {file:?}");
            }
            safetensors_files.insert(file.to_string());
        }
    }

    let safetensors_files = safetensors_files
        .iter()
        .map(|v| {
            repo.download_file()
                .filename(v)
                .revision(revision)
                .send()
                .map_err(candle_core::Error::wrap)
        })
        .collect::<candle_core::Result<Vec<_>>>()?;

    Ok(safetensors_files)
}
