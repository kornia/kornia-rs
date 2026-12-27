use std::fmt;
use std::path::{Path, PathBuf};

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

    /// Wraps a client that a test configured, for example with its own cache and endpoint.
    #[cfg(test)]
    pub(crate) fn from_raw(client: HFClientSync) -> Self {
        Self(client)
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

/// Whether `file`, which remote content names, stays below its base directory on every platform:
/// names joined by `/`, without `.` or `..`, a root, a drive prefix, a backslash or a NUL.
pub(crate) fn is_plain_path(file: &str) -> bool {
    !file.contains(['\\', ':', '\0'])
        && file.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

/// Commit of a cached file at the root of a repository, `snapshots/<commit>/<file>`.
pub(crate) fn snapshot_commit(path: &Path) -> Option<&str> {
    let dir = path.parent()?;
    let is_snapshot = dir.parent()?.ends_with("snapshots");
    dir.file_name()?.to_str().filter(|_| is_snapshot)
}

/// Serves `/owner/name/resolve/<revision>/<file>` from `repo/<commit>/<file>` on a local port,
/// where `commits` maps a revision to its commit. Returns the endpoint and the requested paths.
#[cfg(test)]
pub(crate) fn mock_hub(
    repo: PathBuf,
    commits: Vec<(&'static str, &'static str)>,
) -> std::io::Result<(String, std::sync::Arc<std::sync::Mutex<Vec<String>>>)> {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let endpoint = format!("http://{}", listener.local_addr()?);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let log = requests.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let request = lines.next().unwrap().unwrap();
            while lines.next().is_some_and(|line| !line.unwrap().is_empty()) {}
            let mut parts = request.split(' ');
            let (method, path) = (parts.next().unwrap(), parts.next().unwrap());
            let path = path.trim_start_matches("/owner/name/resolve/");
            log.lock().unwrap().push(path.to_string());
            let (revision, file) = path.split_once('/').unwrap();
            let found = commits.iter().find(|(r, _)| *r == revision);
            let commit = found.map_or("", |(_, commit)| *commit);
            let (status, body) = match std::fs::read(repo.join(commit).join(file)) {
                Ok(body) => ("200 OK", body),
                Err(_) => ("404 Not Found", Vec::new()),
            };
            let head = format!(
                "HTTP/1.1 {status}\r\nX-Repo-Commit: {commit}\r\nETag: \"{commit}-{}\"\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                file.replace('/', "-"),
                body.len()
            );
            stream.write_all(head.as_bytes()).unwrap();
            if method == "GET" {
                stream.write_all(&body).unwrap();
            }
        }
    });
    Ok((endpoint, requests))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::fs;

    #[test]
    fn plain_paths_stay_below_their_base() {
        for path in ["model.safetensors", "sub/model.safetensors", "..a/b..c"] {
            assert!(is_plain_path(path), "{path:?}");
        }
        // Splitting also yields the empty path, from the leading space.
        let unsafe_paths = " . .. / /a a/ a//b ./a a/./b ../a a/../b a/.. a\\b ..\\a C:/a \
                            C:outside.safetensors x\0.safetensors";
        for path in unsafe_paths.split(' ') {
            assert!(!is_plain_path(path), "{path:?}");
        }
    }

    #[test]
    fn snapshot_commit_needs_the_cache_layout() {
        for (path, commit) in [
            ("/cache/snapshots/abc/model.safetensors", Some("abc")),
            ("snapshots/abc/model.safetensors", Some("abc")),
            ("/cache/other/abc/model.safetensors", None),
            ("/cache/snapshots/model.safetensors", None),
            ("/tmp/model.safetensors", None),
            ("model.safetensors", None),
        ] {
            assert_eq!(snapshot_commit(Path::new(path)), commit, "{path}");
        }
    }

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
