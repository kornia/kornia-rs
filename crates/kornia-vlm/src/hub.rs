use std::fmt;
use std::path::PathBuf;

use hf_hub::{split_id, HFClientSync, HFError};

/// Error returned when downloading or resolving model files from the Hugging Face Hub.
///
/// Wraps the underlying hub client error so upstream `hf-hub` types remain an
/// implementation detail of `kornia-vlm`.
#[derive(Debug)]
pub struct HubError(HFError);

impl HubError {
    pub(crate) fn new(err: HFError) -> Self {
        Self(err)
    }
}

impl fmt::Display for HubError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for HubError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

/// Synchronous Hugging Face Hub client wrapper shared across a model load.
pub(crate) struct HubClient(HFClientSync);

impl HubClient {
    /// Creates a new [`HubClient`] configured from the standard Hugging Face environment.
    pub(crate) fn new() -> Result<Self, HubError> {
        HFClientSync::new().map(Self).map_err(HubError::new)
    }

    /// Resolves `filename` from `repo_id` using cache-first semantics.
    ///
    /// Checks the local Hugging Face cache first (`local_files_only(true)`) and falls
    /// back to a network download only when the entry is missing from the cache.
    pub(crate) fn download_file(
        &self,
        repo_id: &str,
        filename: &str,
        revision: Option<&str>,
    ) -> Result<PathBuf, HubError> {
        let (owner, name) = split_id(repo_id);
        let repo = self.0.model(owner, name);

        let cached = repo
            .download_file()
            .filename(filename)
            .maybe_revision(revision)
            .local_files_only(true)
            .send();

        match cached {
            Ok(path) => Ok(path),
            Err(HFError::LocalEntryNotFound { .. } | HFError::EntryNotFound { .. }) => repo
                .download_file()
                .filename(filename)
                .maybe_revision(revision)
                .send()
                .map_err(HubError::new),
            Err(err) => Err(HubError::new(err)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::fs;

    #[test]
    fn test_download_file_uses_cache_without_network() -> Result<(), Box<dyn Error>> {
        let tempdir = tempfile::tempdir()?;
        let repo_dir = tempdir.path().join("models--owner--name");
        let refs_dir = repo_dir.join("refs");
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let snapshot_dir = repo_dir.join("snapshots").join(sha);
        fs::create_dir_all(&refs_dir)?;
        fs::create_dir_all(&snapshot_dir)?;
        fs::write(refs_dir.join("main"), sha)?;

        let cached_file = snapshot_dir.join("config.json");
        fs::write(&cached_file, b"{}")?;

        // Point to an unreachable endpoint so any unexpected network fallback fails fast.
        let inner = hf_hub::HFClient::builder()
            .cache_dir(tempdir.path())
            .endpoint("http://127.0.0.1:1")
            .retry_max_attempts(0)
            .build()?;
        let client = HubClient(HFClientSync::from_inner(inner)?);

        let resolved = client.download_file("owner/name", "config.json", Some("main"))?;
        assert_eq!(resolved, cached_file);

        // Default revision (None -> "main") also resolves from the local cache.
        let resolved_default = client.download_file("owner/name", "config.json", None)?;
        assert_eq!(resolved_default, cached_file);

        Ok(())
    }

    #[test]
    fn test_download_file_cache_miss_returns_hub_error_with_source() -> Result<(), Box<dyn Error>> {
        let tempdir = tempfile::tempdir()?;
        let inner = hf_hub::HFClient::builder()
            .cache_dir(tempdir.path())
            .endpoint("http://127.0.0.1:1")
            .retry_max_attempts(0)
            .build()?;
        let client = HubClient(HFClientSync::from_inner(inner)?);

        let err = client
            .download_file("owner/name", "missing.json", Some("main"))
            .unwrap_err();
        assert!(err
            .source()
            .and_then(|s| s.downcast_ref::<HFError>())
            .is_some_and(|e| !matches!(e, HFError::LocalEntryNotFound { .. })));
        assert!(!err.to_string().is_empty());

        Ok(())
    }
}
