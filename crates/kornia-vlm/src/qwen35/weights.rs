use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hf_hub::HFError;
use safetensors::{tensor::Metadata, Dtype, SafeTensorError};
use serde::Deserialize;

use crate::hub::{is_plain_path, snapshot_commit, HubClient, HubError};

const INDEX_FILE: &str = "model.safetensors.index.json";
const SINGLE_FILE: &str = "model.safetensors";
/// Size of the little-endian header length that starts a shard, in bytes.
const PREFIX_LEN: u64 = 8;
/// Largest accepted header, in bytes: a corrupt length must not cause a huge allocation.
const MAX_HEADER_LEN: u64 = 100_000_000;
/// Stack buffer for dtype conversion, in bytes.
const CHUNK_LEN: usize = 16 * 1024;

/// Error returned when indexing or reading checkpoint weights.
#[derive(Debug, thiserror::Error)]
pub(crate) enum WeightsError {
    #[error("failed to load weights from Hugging Face Hub")]
    Hub(#[from] HubError),
    #[error("cannot read {}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("invalid shard index")]
    Json(#[from] serde_json::Error),
    /// A malformed header, or a file size that does not match it.
    #[error("invalid safetensors file {}", path.display())]
    SafeTensors {
        path: PathBuf,
        source: SafeTensorError,
    },
    #[error("`{0}` lists no tensors")]
    EmptyCheckpoint(&'static str),
    #[error("shard path `{0}` is not a plain relative path")]
    InvalidShardPath(String),
    #[error("shard {} is not from the same commit as {}", .0.display(), .1.display())]
    SnapshotMismatch(PathBuf, PathBuf),
    /// An unknown name, or a tensor that the index lists but its shard lacks.
    #[error("missing tensor `{0}`")]
    MissingTensor(String),
    /// Lengths are in the unit of the destination, bytes or elements.
    #[error("tensor `{name}` has length {expected}, destination has {got}")]
    ShapeMismatch {
        name: String,
        expected: usize,
        got: usize,
    },
    /// The stored shape differs from the one the model needs.
    #[error("tensor `{name}` has shape {got:?}, expected {expected:?}")]
    UnexpectedShape {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    #[error("cannot read tensor `{name}` of dtype {dtype} as {target}")]
    InvalidDType {
        name: String,
        dtype: Dtype,
        target: &'static str,
    },
}

/// Converts the bits of a bf16, which are the upper half of an `f32`.
pub(super) fn f32_from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Attaches `path` to an I/O error.
fn io_error(path: &Path) -> impl Fn(io::Error) -> WeightsError + '_ {
    move |source| WeightsError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Shape and storage of one tensor.
#[derive(Debug)]
pub(crate) struct TensorInfo {
    /// Stored element type.
    pub(crate) dtype: Dtype,
    /// Dimensions, outermost first.
    pub(crate) shape: Vec<usize>,
    /// Stored size in bytes.
    pub(crate) num_bytes: usize,
    shard: Arc<Path>,
    /// Position of the data from the start of the shard, in bytes.
    offset: u64,
}

/// Maps every tensor of the checkpoint to its shard file.
#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, String>,
}

/// Index of the tensors in a checkpoint; tensor data stays on disk until it is read.
///
/// Reads open the shard anew, so one value can serve several threads.
#[derive(Debug)]
pub(crate) struct Qwen35Weights {
    tensors: BTreeMap<String, TensorInfo>,
}

impl Qwen35Weights {
    /// Indexes the checkpoint in `dir`: the shards of `model.safetensors.index.json`, or
    /// `model.safetensors` when there is no index.
    ///
    /// # Errors
    ///
    /// Returns [`WeightsError::Io`] or [`WeightsError::Json`] for an unreadable file or index,
    /// [`WeightsError::InvalidShardPath`] for a shard outside `dir`, [`WeightsError::SafeTensors`]
    /// for a corrupt or truncated shard, [`WeightsError::MissingTensor`] if a shard lacks a
    /// tensor that the index lists, and [`WeightsError::EmptyCheckpoint`] without any tensor.
    pub(crate) fn from_dir(dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let dir = dir.as_ref();
        let index = dir.join(INDEX_FILE);
        let has_index = index.try_exists().map_err(io_error(&index))?;
        Self::open(has_index.then_some(&index), |file| Ok(dir.join(file)))
    }

    /// Indexes the checkpoint of a Hub repository, downloading files missing from the cache.
    ///
    /// `revision` is a branch, tag or commit; `None` is the default branch. If
    /// `model.safetensors.index.json` cannot be downloaded for any reason, `model.safetensors` is
    /// tried instead.
    ///
    /// # Errors
    ///
    /// Returns [`WeightsError::Hub`] if a file cannot be resolved,
    /// [`WeightsError::SnapshotMismatch`] if the Hub serves a shard from another commit than the
    /// index, or an error of [`from_dir`](Self::from_dir).
    pub(crate) fn from_hub(
        client: &HubClient,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Result<Self, WeightsError> {
        Self::from_downloads(|file, commit| {
            client.download_file(repo_id, file, commit.or(revision))
        })
    }

    /// Indexes a checkpoint whose files `download` resolves to local paths, given the file and
    /// the commit to pin it to. Shards are pinned to the commit of the index, because a branch
    /// can move while only some of them are cached.
    pub(crate) fn from_downloads(
        download: impl Fn(&str, Option<&str>) -> Result<PathBuf, HubError>,
    ) -> Result<Self, WeightsError> {
        match download(INDEX_FILE, None) {
            Ok(index) => Self::open(Some(&index), |file| {
                let shard = download(file, snapshot_commit(&index))?;
                if shard != index.with_file_name(file) {
                    return Err(WeightsError::SnapshotMismatch(shard, index.clone()));
                }
                Ok(shard)
            }),
            Err(err) => {
                let source = err.source().and_then(|e| e.downcast_ref());
                let absent = matches!(source, Some(HFError::EntryNotFound { .. }));
                // Offline, the cache cannot tell that a repository has no index, but a cached
                // single file can still load. Otherwise the first error is the real cause.
                let path = download(SINGLE_FILE, None).map_err(|e| if absent { e } else { err })?;
                Self::open(None, |_| Ok(path.clone()))
            }
        }
    }

    /// Reads the headers of the shards in `index`, or of the single file without one.
    fn open(
        index: Option<&Path>,
        resolve: impl Fn(&str) -> Result<PathBuf, WeightsError>,
    ) -> Result<Self, WeightsError> {
        let source = index.map_or(SINGLE_FILE, |_| INDEX_FILE);
        let index = index.map(|path| -> Result<_, WeightsError> {
            let json = std::fs::read(path).map_err(io_error(path))?;
            Ok(serde_json::from_slice::<ShardIndex>(&json)?.weight_map)
        });
        let index = index.transpose()?;
        let files: BTreeSet<&str> = match &index {
            Some(map) => map.values().map(String::as_str).collect(),
            None => BTreeSet::from([SINGLE_FILE]),
        };
        if let Some(file) = files.iter().find(|file| !is_plain_path(file)) {
            return Err(WeightsError::InvalidShardPath(file.to_string()));
        }
        let mut tensors = BTreeMap::new();
        for file in files {
            let shard: Arc<Path> = resolve(file)?.into();
            let (data_start, metadata) = read_header(&shard)?;
            for (name, info) in metadata.tensors() {
                // The index decides which shard a tensor comes from.
                if let Some(map) = &index
                    && map.get(&name).is_none_or(|f| f != file)
                {
                    continue;
                }
                let (start, end) = info.data_offsets;
                let info = TensorInfo {
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    num_bytes: end - start,
                    shard: shard.clone(),
                    // At most the file length, which `read_header` checked.
                    offset: data_start + start as u64,
                };
                tensors.insert(name, info);
            }
        }
        let mut listed = index.iter().flat_map(BTreeMap::keys);
        match listed.find(|name| !tensors.contains_key(*name)) {
            Some(name) => Err(WeightsError::MissingTensor(name.clone())),
            None if tensors.is_empty() => Err(WeightsError::EmptyCheckpoint(source)),
            None => Ok(Self { tensors }),
        }
    }

    /// Number of tensors.
    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Tensor names in lexicographic order.
    pub(crate) fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Shape and storage of a tensor, or `None` if the checkpoint does not have it.
    pub(crate) fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Whether the checkpoint has the optional multi-token prediction head (`mtp.*`).
    pub(crate) fn has_mtp(&self) -> bool {
        self.tensor_names().any(|name| name.starts_with("mtp."))
    }

    /// Reads the stored little-endian bytes of a tensor into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`WeightsError::MissingTensor`] for an unknown name and
    /// [`WeightsError::ShapeMismatch`] unless `dst` has [`TensorInfo::num_bytes`] bytes, both
    /// before writing. After [`WeightsError::Io`] the contents of `dst` are unspecified.
    pub(crate) fn read_bytes_into(&self, name: &str, dst: &mut [u8]) -> Result<(), WeightsError> {
        let info = self.require(name)?;
        let mut file = info.open(name, 1, dst.len())?;
        file.read_exact(dst).map_err(io_error(&info.shard))
    }

    /// Reads a `BF16` or `F32` tensor into `dst`; both convert to `f32` exactly.
    ///
    /// # Errors
    ///
    /// Returns [`WeightsError::InvalidDType`] for another dtype and otherwise the errors of
    /// [`read_bytes_into`](Self::read_bytes_into), with lengths in elements.
    pub(crate) fn read_f32_into(&self, name: &str, dst: &mut [f32]) -> Result<(), WeightsError> {
        let info = self.require(name)?;
        let size = match info.dtype {
            Dtype::BF16 => 2,
            Dtype::F32 => 4,
            dtype => {
                let name = name.to_string();
                return Err(WeightsError::InvalidDType {
                    name,
                    dtype,
                    target: "f32",
                });
            }
        };
        let mut file = info.open(name, size, dst.len())?;
        let mut chunk = [0; CHUNK_LEN];
        for values in dst.chunks_mut(CHUNK_LEN / size) {
            let bytes = &mut chunk[..values.len() * size];
            file.read_exact(bytes).map_err(io_error(&info.shard))?;
            if info.dtype == Dtype::F32 {
                for (value, b) in values.iter_mut().zip(bytes.as_chunks().0) {
                    *value = f32::from_le_bytes(*b);
                }
            } else {
                for (value, b) in values.iter_mut().zip(bytes.as_chunks().0) {
                    *value = f32_from_bf16(u16::from_le_bytes(*b));
                }
            }
        }
        Ok(())
    }

    /// Reads a `BF16` tensor into `dst` as raw bits.
    ///
    /// # Errors
    ///
    /// Returns [`WeightsError::InvalidDType`] for another dtype and otherwise the errors of
    /// [`read_bytes_into`](Self::read_bytes_into), with lengths in elements.
    pub(crate) fn read_bf16_into(&self, name: &str, dst: &mut [u16]) -> Result<(), WeightsError> {
        let info = self.require(name)?;
        if info.dtype != Dtype::BF16 {
            return Err(WeightsError::InvalidDType {
                name: name.to_string(),
                dtype: info.dtype,
                target: "bf16",
            });
        }
        let mut file = info.open(name, size_of::<u16>(), dst.len())?;
        let mut chunk = [0; CHUNK_LEN];
        for values in dst.chunks_mut(CHUNK_LEN / size_of::<u16>()) {
            let bytes = &mut chunk[..size_of_val(values)];
            file.read_exact(bytes).map_err(io_error(&info.shard))?;
            for (value, b) in values.iter_mut().zip(bytes.as_chunks().0) {
                *value = u16::from_le_bytes(*b);
            }
        }
        Ok(())
    }

    /// Checks that a tensor exists and has exactly the `expected` shape.
    ///
    /// # Errors
    ///
    /// Returns [`WeightsError::MissingTensor`] or [`WeightsError::UnexpectedShape`].
    pub(crate) fn require_shape(&self, name: &str, expected: &[usize]) -> Result<(), WeightsError> {
        let info = self.require(name)?;
        if info.shape != expected {
            return Err(WeightsError::UnexpectedShape {
                name: name.to_string(),
                expected: expected.to_vec(),
                got: info.shape.clone(),
            });
        }
        Ok(())
    }

    fn require(&self, name: &str) -> Result<&TensorInfo, WeightsError> {
        self.tensor_info(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))
    }
}

impl TensorInfo {
    /// Opens the shard at the tensor data if the tensor has `got` items of `size` bytes.
    fn open(&self, name: &str, size: usize, got: usize) -> Result<File, WeightsError> {
        let expected = self.num_bytes / size;
        if got != expected {
            return Err(WeightsError::ShapeMismatch {
                name: name.to_string(),
                expected,
                got,
            });
        }
        let mut file = File::open(&self.shard).map_err(io_error(&self.shard))?;
        file.seek(SeekFrom::Start(self.offset))
            .map_err(io_error(&self.shard))?;
        Ok(file)
    }
}

/// Reads the header of a shard and returns it with the position of the tensor data.
fn read_header(path: &Path) -> Result<(u64, Metadata), WeightsError> {
    let invalid = |source: SafeTensorError| WeightsError::SafeTensors {
        path: path.to_path_buf(),
        source,
    };
    let mut file = File::open(path).map_err(io_error(path))?;
    let file_len = file.metadata().map_err(io_error(path))?.len();
    if file_len < PREFIX_LEN {
        return Err(invalid(SafeTensorError::HeaderTooSmall));
    }
    let mut len = [0; PREFIX_LEN as usize];
    file.read_exact(&mut len).map_err(io_error(path))?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER_LEN {
        return Err(invalid(SafeTensorError::HeaderTooLarge));
    }
    let data_start = PREFIX_LEN + len;
    if data_start > file_len {
        return Err(invalid(SafeTensorError::InvalidHeaderLength));
    }
    let mut header = vec![0; len as usize];
    file.read_exact(&mut header).map_err(io_error(path))?;
    // Deserializing checks that the tensors are contiguous and that shape, dtype and byte
    // range of each agree, with overflow checks.
    let metadata: Metadata = serde_json::from_slice(&header)
        .map_err(|e| invalid(SafeTensorError::InvalidHeaderDeserialization(e)))?;
    if data_start.checked_add(metadata.data_len() as u64) != Some(file_len) {
        return Err(invalid(SafeTensorError::MetadataIncompleteBuffer));
    }
    Ok((data_start, metadata))
}
