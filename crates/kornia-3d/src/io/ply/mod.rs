mod parser;
mod properties;
mod writer;

pub use parser::*;
pub use properties::*;
pub use writer::*;

/// Error types for the PLY module.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlyError {
    /// Failed to read or write a PLY file
    #[error("PLY I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Failed to deserialize PLY file
    #[error("Failed to deserialize PLY file")]
    Deserialize(#[from] bincode::error::DecodeError),

    /// Unsupported PLY property
    #[error("Unsupported PLY property")]
    UnsupportedProperty,

    /// The PLY header is incomplete or malformed; the string names the fault.
    #[error("Malformed PLY header: {0}")]
    MalformedHeader(&'static str),

    /// The vertex element is preceded by an element that has records.
    #[error("the PLY vertex element must not be preceded by an element with records")]
    VertexNotFirst,

    /// The PLY header declares an encoding this reader does not support.
    #[error("unsupported PLY format: {0}")]
    UnsupportedFormat(String),

    /// A PLY property uses a type this reader does not support.
    #[error("unsupported PLY property type: {0}")]
    UnsupportedType(String),

    /// The PLY header does not declare a required coordinate property.
    #[error("PLY header is missing the `{0}` property")]
    MissingProperty(&'static str),

    /// A vertex record is truncated, has the wrong number of values, or
    /// contains a value that cannot be parsed as its declared type.
    #[error("malformed PLY vertex {index}")]
    MalformedVertex {
        /// Zero-based index of the offending vertex.
        index: usize,
    },

    /// The cloud's colors or normals do not have one entry per point.
    #[error("{attribute} has {len} entries for {expected} points")]
    AttributeLengthMismatch {
        /// `"colors"` or `"normals"`.
        attribute: &'static str,
        /// Number of entries in the attribute.
        len: usize,
        /// Number of points in the cloud.
        expected: usize,
    },

    /// A coordinate or normal is not finite as `f32`.
    #[error("{attribute} {index} is not finite as f32")]
    NonFiniteValue {
        /// `"point"` or `"normal"`.
        attribute: &'static str,
        /// Index of the offending point or normal.
        index: usize,
    },
}
