use std::collections::HashSet;
use std::io::{BufRead, ErrorKind, Read, Seek};
use std::path::Path;

use super::{properties::PlyType, PlyError, PlyPropertyTrait};
use crate::pointcloud::PointCloud;

/// Initial per-attribute capacity, capped so a header cannot request gigabytes
/// before any data is read. The vectors grow as records arrive.
const INITIAL_CAPACITY: usize = 1 << 20;

/// Largest binary vertex record, to bound the per-vertex buffer.
const MAX_VERTEX_BYTES: usize = 4096;

/// Largest header line, to bound the text buffer.
const MAX_HEADER_LINE: usize = 4096;

/// Largest ASCII vertex row. Wider than the binary record cap so a row with
/// many `double` properties still fits.
const MAX_ASCII_ROW: usize = 64 * 1024;

/// Largest number of vertex properties. A one-byte property plus a separator
/// cannot put more than this many tokens in one ASCII row; binary records are
/// bounded more tightly by [`MAX_VERTEX_BYTES`].
const MAX_VERTEX_PROPERTIES: usize = MAX_ASCII_ROW / 2;

/// PLY scalar types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarType {
    /// `char` / `int8`.
    I8,
    /// `uchar` / `uint8`.
    U8,
    /// `short` / `int16`.
    I16,
    /// `ushort` / `uint16`.
    U16,
    /// `int` / `int32`.
    I32,
    /// `uint` / `uint32`.
    U32,
    /// `float` / `float32`.
    F32,
    /// `double` / `float64`.
    F64,
}

impl ScalarType {
    /// Map a PLY type name (including the aliases) to its scalar type.
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    /// Size of one value in bytes.
    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// Decode one little-endian value.
    fn read_le(self, bytes: &[u8]) -> f64 {
        // `bytes` always has `size()` elements: it is a slice of a record
        // whose length is the sum of the property sizes.
        match self {
            Self::I8 => bytes[0] as i8 as f64,
            Self::U8 => bytes[0] as f64,
            Self::I16 => i16::from_le_bytes([bytes[0], bytes[1]]) as f64,
            Self::U16 => u16::from_le_bytes([bytes[0], bytes[1]]) as f64,
            Self::I32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
            Self::U32 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
            Self::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
            Self::F64 => f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
        }
    }

    /// Parse one ASCII value at its declared width, then widen to `f64`.
    ///
    /// Parsing at the declared width rejects out-of-range integers (e.g. `256`
    /// for `uchar`) and rounds `float` values exactly as the binary decoder
    /// does.
    fn parse_ascii(self, token: &str) -> Option<f64> {
        match self {
            Self::I8 => token.parse::<i8>().ok().map(f64::from),
            Self::U8 => token.parse::<u8>().ok().map(f64::from),
            Self::I16 => token.parse::<i16>().ok().map(f64::from),
            Self::U16 => token.parse::<u16>().ok().map(f64::from),
            Self::I32 => token.parse::<i32>().ok().map(f64::from),
            Self::U32 => token.parse::<u32>().ok().map(f64::from),
            Self::F32 => token.parse::<f32>().ok().map(f64::from),
            Self::F64 => token.parse::<f64>().ok(),
        }
    }
}

/// One vertex property from the header.
#[derive(Debug, Clone)]
struct Property {
    /// Property name, e.g. `x` or `red`.
    name: String,
    /// Scalar type.
    ty: ScalarType,
    /// Byte offset in a binary vertex record.
    offset: usize,
}

impl Property {
    /// Decode this property from a binary vertex record.
    fn read(&self, record: &[u8]) -> f64 {
        self.ty
            .read_le(&record[self.offset..self.offset + self.ty.size()])
    }
}

/// File encoding declared by the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    /// Space-separated text.
    Ascii,
    /// Fixed-width little-endian records.
    BinaryLittleEndian,
}

/// Parsed PLY header for the vertex element.
#[derive(Debug)]
struct Header {
    /// File encoding.
    format: Format,
    /// Declared vertex count.
    vertex_count: usize,
    /// Vertex properties in file order.
    properties: Vec<Property>,
    /// Bytes per binary vertex record.
    vertex_bytes: usize,
    /// Property indices of `x`, `y`, `z`.
    coordinates: [usize; 3],
    /// Property indices of `red`, `green`, `blue`, when all three exist.
    colors: Option<[usize; 3]>,
    /// Property indices of `nx`, `ny`, `nz`, when all three exist.
    normals: Option<[usize; 3]>,
}

/// Find the first property whose name is one of `names`.
fn property_index(properties: &[Property], names: &[&str]) -> Option<usize> {
    properties
        .iter()
        .position(|property| names.contains(&property.name.as_str()))
}

/// Find `preferred`, falling back to `alias`.
fn property_triple(
    properties: &[Property],
    canonical: [&str; 3],
    aliases: [&str; 3],
) -> Option<[usize; 3]> {
    let canonical_indices = canonical.map(|name| property_index(properties, &[name]));
    if let [Some(first), Some(second), Some(third)] = canonical_indices {
        return Some([first, second, third]);
    }
    let alias_indices = aliases.map(|name| property_index(properties, &[name]));
    if let [Some(first), Some(second), Some(third)] = alias_indices {
        return Some([first, second, third]);
    }
    None
}

/// Read one line into `bytes`, up to `max` bytes including the newline.
///
/// Returns `Ok(false)` at EOF with no bytes read. A longer line returns
/// [`ErrorKind::InvalidData`], so an unterminated line cannot grow the buffer
/// without bound. The bytes are not validated here, so a multibyte character
/// may span several `fill_buf` chunks; callers validate the assembled line.
fn read_line_bounded(
    reader: &mut impl BufRead,
    bytes: &mut Vec<u8>,
    max: usize,
) -> std::io::Result<bool> {
    bytes.clear();
    let mut read = 0usize;
    loop {
        let available = loop {
            match reader.fill_buf() {
                Ok(buffer) => break buffer,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        };
        if available.is_empty() {
            return Ok(read > 0);
        }
        let (chunk, done) = match available.iter().position(|&byte| byte == b'\n') {
            Some(index) => (&available[..=index], true),
            None => (available, false),
        };
        if read + chunk.len() > max {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "PLY line exceeds the size limit",
            ));
        }
        bytes.extend_from_slice(chunk);
        let consumed = chunk.len();
        reader.consume(consumed);
        read += consumed;
        if done {
            return Ok(true);
        }
    }
}

/// Map an over-long header line to [`PlyError::MalformedHeader`].
fn header_line_error(error: std::io::Error) -> PlyError {
    if error.kind() == ErrorKind::InvalidData {
        PlyError::MalformedHeader("header line exceeds 4096 bytes")
    } else {
        PlyError::Io(error)
    }
}

/// Read and validate the header, up to `end_header`.
fn read_header(reader: &mut impl BufRead) -> Result<Header, PlyError> {
    let mut line_bytes = Vec::new();
    if !read_line_bounded(reader, &mut line_bytes, MAX_HEADER_LINE).map_err(header_line_error)? {
        return Err(PlyError::MalformedHeader("missing 'ply' magic"));
    }
    if std::str::from_utf8(&line_bytes)
        .map_err(|_| PlyError::MalformedHeader("invalid UTF-8 in header"))?
        .trim()
        != "ply"
    {
        return Err(PlyError::MalformedHeader("expected 'ply' magic"));
    }

    let mut format = None;
    let mut vertex_count = None;
    let mut properties: Vec<Property> = Vec::new();
    let mut property_names: HashSet<String> = HashSet::new();
    let mut vertex_bytes = 0usize;
    let mut current_element: Option<String> = None;
    let mut elements_seen = 0usize;
    let mut populated_element_before_vertex = false;

    loop {
        if !read_line_bounded(reader, &mut line_bytes, MAX_HEADER_LINE)
            .map_err(header_line_error)?
        {
            return Err(PlyError::MalformedHeader("missing end_header"));
        }
        let line = std::str::from_utf8(&line_bytes)
            .map_err(|_| PlyError::MalformedHeader("invalid UTF-8 in header"))?
            .trim();
        if line.is_empty() {
            continue;
        }
        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("end_header") => {
                if tokens.next().is_some() {
                    return Err(PlyError::MalformedHeader(
                        "trailing tokens after end_header",
                    ));
                }
                break;
            }
            Some("comment" | "obj_info") => {}
            Some("format") => {
                if format.is_some() || elements_seen != 0 {
                    return Err(PlyError::MalformedHeader(
                        "duplicate or misplaced format line",
                    ));
                }
                let name = tokens
                    .next()
                    .ok_or(PlyError::MalformedHeader("malformed format line"))?;
                let version = tokens
                    .next()
                    .ok_or(PlyError::MalformedHeader("malformed format line"))?;
                if version != "1.0" {
                    return Err(PlyError::MalformedHeader("unsupported format version"));
                }
                if tokens.next().is_some() {
                    return Err(PlyError::MalformedHeader("trailing tokens on format line"));
                }
                format = Some(match name {
                    "ascii" => Format::Ascii,
                    "binary_little_endian" => Format::BinaryLittleEndian,
                    other => return Err(PlyError::UnsupportedFormat(other.to_owned())),
                });
            }
            Some("element") => {
                if format.is_none() {
                    return Err(PlyError::MalformedHeader("element before format line"));
                }
                let name = tokens
                    .next()
                    .ok_or(PlyError::MalformedHeader("malformed element line"))?;
                let count: usize = tokens
                    .next()
                    .ok_or(PlyError::MalformedHeader("missing element count"))?
                    .parse()
                    .map_err(|_| PlyError::MalformedHeader("invalid element count"))?;
                if tokens.next().is_some() {
                    return Err(PlyError::MalformedHeader("trailing tokens on element line"));
                }
                if name == "vertex" {
                    if vertex_count.is_some() {
                        return Err(PlyError::MalformedHeader("duplicate vertex element"));
                    }
                    if populated_element_before_vertex {
                        return Err(PlyError::VertexNotFirst);
                    }
                    vertex_count = Some(count);
                } else if vertex_count.is_none() && count > 0 {
                    // A zero-count element has no records to skip, so it may
                    // precede the vertex element; a populated one may not.
                    populated_element_before_vertex = true;
                }
                current_element = Some(name.to_owned());
                elements_seen += 1;
            }
            Some("property") => {
                let element = current_element
                    .as_deref()
                    .ok_or(PlyError::MalformedHeader("property before element"))?;
                let type_or_list = tokens
                    .next()
                    .ok_or(PlyError::MalformedHeader("malformed property line"))?;
                if type_or_list == "list" {
                    // A list property cannot be decoded from a fixed record;
                    // point-cloud vertices do not use them.
                    if element == "vertex" {
                        return Err(PlyError::UnsupportedProperty);
                    }
                    // Consume `<count-type> <item-type> <name>` for elements
                    // that are not decoded, without validating their types.
                    for _ in 0..3 {
                        tokens
                            .next()
                            .ok_or(PlyError::MalformedHeader("malformed list property"))?;
                    }
                    if tokens.next().is_some() {
                        return Err(PlyError::MalformedHeader(
                            "trailing tokens on property line",
                        ));
                    }
                    continue;
                }
                if element != "vertex" {
                    // Elements after the vertex data are not decoded, so their
                    // property types do not need to be understood.
                    tokens
                        .next()
                        .ok_or(PlyError::MalformedHeader("malformed property line"))?;
                    if tokens.next().is_some() {
                        return Err(PlyError::MalformedHeader(
                            "trailing tokens on property line",
                        ));
                    }
                    continue;
                }
                if properties.len() >= MAX_VERTEX_PROPERTIES {
                    return Err(PlyError::MalformedHeader("too many vertex properties"));
                }
                let ty = ScalarType::from_name(type_or_list)
                    .ok_or_else(|| PlyError::UnsupportedType(type_or_list.to_owned()))?;
                let name = tokens
                    .next()
                    .ok_or(PlyError::MalformedHeader("malformed property line"))?;
                if tokens.next().is_some() {
                    return Err(PlyError::MalformedHeader(
                        "duplicate or trailing vertex property",
                    ));
                }
                let name = name.to_owned();
                if !property_names.insert(name.clone()) {
                    return Err(PlyError::MalformedHeader(
                        "duplicate or trailing vertex property",
                    ));
                }
                vertex_bytes = vertex_bytes
                    .checked_add(ty.size())
                    .ok_or(PlyError::MalformedHeader("vertex record is too large"))?;
                if matches!(format, Some(Format::BinaryLittleEndian))
                    && vertex_bytes > MAX_VERTEX_BYTES
                {
                    return Err(PlyError::MalformedHeader(
                        "vertex record exceeds 4096 bytes",
                    ));
                }
                properties.push(Property {
                    name,
                    ty,
                    offset: vertex_bytes - ty.size(),
                });
            }
            _ => return Err(PlyError::MalformedHeader("unknown header keyword")),
        }
    }

    let format = format.ok_or(PlyError::MalformedHeader("missing format line"))?;
    let vertex_count = vertex_count.ok_or(PlyError::MalformedHeader("missing vertex element"))?;
    let coordinate_names: [&[&str]; 3] = [&["x"], &["y"], &["z"]];
    let mut coordinates = [0usize; 3];
    for (slot, names) in coordinates.iter_mut().zip(coordinate_names) {
        *slot = property_index(&properties, names).ok_or(PlyError::MissingProperty(names[0]))?;
    }
    let colors = property_triple(&properties, ["red", "green", "blue"], ["r", "g", "b"]);
    let normals = property_triple(
        &properties,
        ["nx", "ny", "nz"],
        ["normal_x", "normal_y", "normal_z"],
    );

    Ok(Header {
        format,
        vertex_count,
        properties,
        vertex_bytes,
        coordinates,
        colors,
        normals,
    })
}

/// Clamp a numeric color component to the `u8` range.
fn color_component(value: f64) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

/// Initial capacity for a decoded attribute, bounded so a header cannot
/// request gigabytes before any record is read.
fn initial_capacity(vertex_count: usize) -> usize {
    vertex_count.min(INITIAL_CAPACITY)
}

/// Initial capacity for a binary attribute, bounded by the records that fit.
fn binary_capacity(vertex_count: usize, vertex_bytes: usize, remaining: usize) -> usize {
    let records_available = remaining / vertex_bytes.max(1);
    initial_capacity(vertex_count.min(records_available))
}

/// Read exactly `header.vertex_count` binary records.
fn read_binary_vertices(
    reader: &mut impl Read,
    header: &Header,
    remaining: usize,
) -> Result<PointCloud, PlyError> {
    let capacity = binary_capacity(header.vertex_count, header.vertex_bytes, remaining);
    let mut record = vec![0u8; header.vertex_bytes];
    let mut points = Vec::with_capacity(capacity);
    let mut colors = header.colors.map(|_| Vec::with_capacity(capacity));
    let mut normals = header.normals.map(|_| Vec::with_capacity(capacity));

    for index in 0..header.vertex_count {
        reader.read_exact(&mut record).map_err(|error| {
            if error.kind() == ErrorKind::UnexpectedEof {
                PlyError::MalformedVertex { index }
            } else {
                PlyError::Io(error)
            }
        })?;

        let value = |property: usize| header.properties[property].read(&record);
        points.push([
            value(header.coordinates[0]),
            value(header.coordinates[1]),
            value(header.coordinates[2]),
        ]);
        if let (Some(colors), Some(indices)) = (colors.as_mut(), header.colors) {
            colors.push([
                color_component(value(indices[0])),
                color_component(value(indices[1])),
                color_component(value(indices[2])),
            ]);
        }
        if let (Some(normals), Some(indices)) = (normals.as_mut(), header.normals) {
            normals.push([value(indices[0]), value(indices[1]), value(indices[2])]);
        }
    }

    Ok(PointCloud::new(points, colors, normals))
}

/// Read exactly `header.vertex_count` ASCII rows.
fn read_ascii_vertices(
    reader: &mut impl BufRead,
    header: &Header,
    remaining: usize,
) -> Result<PointCloud, PlyError> {
    let capacity = initial_capacity(header.vertex_count.min(remaining));
    let mut points = Vec::with_capacity(capacity);
    let mut colors = header.colors.map(|_| Vec::with_capacity(capacity));
    let mut normals = header.normals.map(|_| Vec::with_capacity(capacity));
    let mut values = Vec::with_capacity(header.properties.len());
    let mut line_bytes = Vec::new();

    for index in 0..header.vertex_count {
        match read_line_bounded(reader, &mut line_bytes, MAX_ASCII_ROW) {
            Ok(true) => {}
            Ok(false) => return Err(PlyError::MalformedVertex { index }),
            Err(error) if error.kind() == ErrorKind::InvalidData => {
                return Err(PlyError::MalformedVertex { index });
            }
            Err(error) => return Err(PlyError::Io(error)),
        }
        values.clear();
        let line =
            std::str::from_utf8(&line_bytes).map_err(|_| PlyError::MalformedVertex { index })?;
        let mut tokens = line.split_whitespace();
        for property in &header.properties {
            let token = tokens.next().ok_or(PlyError::MalformedVertex { index })?;
            let value = property
                .ty
                .parse_ascii(token)
                .ok_or(PlyError::MalformedVertex { index })?;
            values.push(value);
        }
        if tokens.next().is_some() {
            return Err(PlyError::MalformedVertex { index });
        }

        points.push([
            values[header.coordinates[0]],
            values[header.coordinates[1]],
            values[header.coordinates[2]],
        ]);
        if let (Some(colors), Some(indices)) = (colors.as_mut(), header.colors) {
            colors.push([
                color_component(values[indices[0]]),
                color_component(values[indices[1]]),
                color_component(values[indices[2]]),
            ]);
        }
        if let (Some(normals), Some(indices)) = (normals.as_mut(), header.normals) {
            normals.push([values[indices[0]], values[indices[1]], values[indices[2]]]);
        }
    }

    Ok(PointCloud::new(points, colors, normals))
}

/// Read a PLY point cloud, decoding the vertex layout from the header.
///
/// Supports ASCII and binary little-endian files following the PLY format
/// (<https://paulbourke.net/dataformats/ply/>). The `x`, `y` and `z`
/// properties are required, in any order; colors are read when `red`, `green`
/// and `blue` (or `r`, `g`, `b`) are all present, and normals when `nx`, `ny`
/// and `nz` (or `normal_x`, `normal_y`, `normal_z`) are all present. Other
/// scalar vertex properties are parsed but not returned; a list property in the
/// vertex element is rejected. Exactly the declared number of vertices is read; any trailing
/// elements (such as faces) are ignored.
///
/// Colors are returned as `u8`: numeric values are rounded and clamped to
/// `0..=255`, so float color properties are expected in that range. This
/// function does not decode OpenSplat's `f_dc_*` color coefficients; for a
/// binary OpenSplat file, use [`read_ply_binary`] with [`PlyType::OpenSplat`].
/// `read_ply_binary` supports only the fixed OpenSplat and XYZRgbNormals
/// layouts; convert other layouts with this function first. It reads fixed
/// records until EOF, so it expects a body with no elements after `vertex`.
///
/// Coordinates and normals are returned in the file's own coordinate
/// convention and units; no axis, handedness or scale conversion is applied.
///
/// ASCII vertex records are read one per line; a blank or short line is
/// rejected as [`PlyError::MalformedVertex`]. Non-finite ASCII values (for
/// example `nan`, `inf` and `-inf`) are passed through as `f64`.
///
/// # Arguments
///
/// * `path` - Path to the PLY file.
///
/// # Returns
///
/// A [`PointCloud`] with the decoded points and, when present, colors and
/// normals.
///
/// # Errors
///
/// * [`PlyError::MalformedHeader`] if the magic, `format`, `element` or
///   `property` lines are missing or malformed; if a vertex property is
///   repeated; if a header line exceeds 4096 bytes; if `end_header` is
///   missing; if the format version is not 1.0; if the vertex element is
///   missing; or if a binary vertex record would exceed 4096 bytes. The error
///   string names the fault. Duplicate properties on trailing elements are
///   ignored with those elements.
/// * [`PlyError::VertexNotFirst`] if an element with records precedes
///   `vertex`.
/// * [`PlyError::UnsupportedFormat`] if the file is not ASCII or binary
///   little-endian.
/// * [`PlyError::UnsupportedType`] if a vertex property has an unknown type.
/// * [`PlyError::UnsupportedProperty`] if the vertex element uses a list
///   property.
/// * [`PlyError::MissingProperty`] if `x`, `y` or `z` is not declared.
/// * [`PlyError::MalformedVertex`] if a vertex record is truncated, a blank
///   or short ASCII line is found, the row has the wrong number of values,
///   exceeds the 64 KiB ASCII row limit, or contains a value that cannot be
///   parsed as its declared type (including an out-of-range integer).
/// * [`PlyError::Io`] if the file cannot be read.
///
/// # Example
///
/// ```
/// use kornia_3d::io::ply::read_ply;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("cloud.ply");
/// std::fs::write(
///     &path,
///     "ply\nformat ascii 1.0\nelement vertex 1\n\
///      property float x\nproperty float y\nproperty float z\n\
///      property uchar red\nproperty uchar green\nproperty uchar blue\n\
///      end_header\n1 2 3 255 0 0\n",
/// )?;
///
/// let cloud = read_ply(&path)?;
/// assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
/// assert_eq!(cloud.colors(), Some(&vec![[255, 0, 0]]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_ply(path: impl AsRef<Path>) -> Result<PointCloud, PlyError> {
    let file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = std::io::BufReader::new(file);
    let header = read_header(&mut reader)?;
    let position = reader.stream_position()?;
    let remaining = usize::try_from(file_len.saturating_sub(position)).unwrap_or(usize::MAX);
    match header.format {
        Format::Ascii => read_ascii_vertices(&mut reader, &header, remaining),
        Format::BinaryLittleEndian => read_binary_vertices(&mut reader, &header, remaining),
    }
}

/// Read a PLY file in binary format.
///
/// NOTE: This function only supports the OpenSplat and XYZRgbNormals PLY file format for now.
/// REF: <https://github.com/pierotofy/OpenSplat>
///
/// OpenSplat colors are the constant spherical-harmonics term `0.5 + C0 * f_dc`,
/// with `C0 = 1 / (2 * sqrt(pi))`, scaled to `u8`, rounded and saturated.
///
/// For files with other property sets or ASCII encoding, use [`read_ply`].
///
/// Args:
///     path: The path to the PLY file.
///
/// Returns:
///     A `PointCloud` struct containing the points, colors, and normals.
///
/// Errors:
///     `PlyError::MalformedHeader` if the file ends before the `end_header` line.
pub fn read_ply_binary(path: impl AsRef<Path>, property: PlyType) -> Result<PointCloud, PlyError> {
    // open the file
    let file = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::new(file);

    // read the header
    // TODO: parse automatically the header
    let mut header = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            // EOF before `end_header`: previously this looped forever.
            return Err(PlyError::MalformedHeader("missing end_header"));
        }
        if line.starts_with("end_header") {
            header.push_str(&line);
            break;
        }
        header.push_str(&line);
    }

    // create a buffer for the points
    let mut buffer = vec![0u8; property.size_of()];

    // read the points and store them in a vector
    let mut points = Vec::new();
    let mut colors = Vec::new();
    let mut normals = Vec::new();

    while reader.read_exact(&mut buffer).is_ok() {
        let property_entry = property.deserialize(&buffer)?;
        points.push(property_entry.to_point());
        colors.push(property_entry.to_color());
        normals.push(property_entry.to_normal());
    }

    Ok(PointCloud::new(points, Some(colors), Some(normals)))
}

#[cfg(test)]
mod tests {
    use super::super::properties::SH_C0;
    use super::*;

    #[test]
    fn test_read_ply_missing_end_header() -> Result<(), Box<dyn std::error::Error>> {
        // Regression: a header without `end_header` used to loop forever at EOF.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("no_end_header.ply");
        std::fs::write(&path, b"ply\nformat binary_little_endian 1.0\n")?;
        let result = read_ply_binary(&path, PlyType::XYZRgbNormals);
        assert!(matches!(
            result,
            Err(PlyError::MalformedHeader("missing end_header"))
        ));
        Ok(())
    }

    #[test]
    fn read_ply_rejects_an_empty_file() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("empty.ply");
        std::fs::write(&path, b"")?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader("missing 'ply' magic"))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_invalid_utf8_in_the_header() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("invalid_utf8.ply");
        let mut bytes = b"ply\nformat ascii 1.0\ncomment ".to_vec();
        bytes.push(0xff);
        bytes.extend_from_slice(
            b"\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        );
        std::fs::write(&path, bytes)?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader("invalid UTF-8 in header"))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_invalid_utf8_in_the_magic() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("invalid_magic.ply");
        std::fs::write(&path, [0xff, b'\n'])?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader("invalid UTF-8 in header"))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    /// Build a one-vertex binary PLY from `(type, name)` properties and raw
    /// little-endian values, in declaration order.
    fn binary_ply(vertex_count: usize, properties: &[(&str, &str)], values: &[u8]) -> Vec<u8> {
        let mut header =
            format!("ply\nformat binary_little_endian 1.0\nelement vertex {vertex_count}\n");
        for (ty, name) in properties {
            header.push_str(&format!("property {ty} {name}\n"));
        }
        header.push_str("end_header\n");
        let mut bytes = header.into_bytes();
        bytes.extend_from_slice(values);
        bytes
    }

    /// Binary vertex bytes for one of the four point-cloud layouts.
    fn layout_values(with_colors: bool, with_normals: bool) -> Vec<u8> {
        let mut values = Vec::new();
        for value in [1.0f32, 2.0, 3.0] {
            values.extend_from_slice(&value.to_le_bytes());
        }
        if with_colors {
            values.extend_from_slice(&[10, 20, 30]);
        }
        if with_normals {
            for value in [0.0f32, 0.0, 1.0] {
                values.extend_from_slice(&value.to_le_bytes());
            }
        }
        values
    }

    /// Header properties for one of the four point-cloud layouts.
    fn layout_properties(
        with_colors: bool,
        with_normals: bool,
    ) -> Vec<(&'static str, &'static str)> {
        let mut properties = vec![("float", "x"), ("float", "y"), ("float", "z")];
        if with_colors {
            properties.extend([("uchar", "red"), ("uchar", "green"), ("uchar", "blue")]);
        }
        if with_normals {
            properties.extend([("float", "nx"), ("float", "ny"), ("float", "nz")]);
        }
        properties
    }

    #[test]
    fn read_ply_reads_every_layout() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        for with_colors in [false, true] {
            for with_normals in [false, true] {
                let name = format!("layout_{with_colors}_{with_normals}.ply");
                let path = dir.path().join(name);
                let bytes = binary_ply(
                    1,
                    &layout_properties(with_colors, with_normals),
                    &layout_values(with_colors, with_normals),
                );
                std::fs::write(&path, bytes)?;

                let cloud = read_ply(&path)?;
                assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
                assert_eq!(cloud.colors().is_some(), with_colors);
                assert_eq!(cloud.normals().is_some(), with_normals);
                if with_colors {
                    assert_eq!(cloud.colors().unwrap(), &vec![[10, 20, 30]]);
                }
                if with_normals {
                    assert_eq!(cloud.normals().unwrap(), &vec![[0.0, 0.0, 1.0]]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn read_ply_reads_ascii_colors_and_normals() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ascii_full.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\n\
             property float nx\nproperty float ny\nproperty float nz\n\
             end_header\n1 2 3 10 20 30 0 0 1\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        assert_eq!(cloud.colors().unwrap(), &vec![[10, 20, 30]]);
        assert_eq!(cloud.normals().unwrap(), &vec![[0.0, 0.0, 1.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_reads_color_and_normal_aliases() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("aliases.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar r\nproperty uchar g\nproperty uchar b\n\
             property float normal_x\nproperty float normal_y\nproperty float normal_z\n\
             end_header\n1 2 3 4 5 6 7 8 9\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        assert_eq!(cloud.colors().unwrap(), &vec![[4, 5, 6]]);
        assert_eq!(cloud.normals().unwrap(), &vec![[7.0, 8.0, 9.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_prefers_canonical_color_names() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("canonical_colors.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar r\nproperty uchar red\n\
             property uchar g\nproperty uchar green\n\
             property uchar b\nproperty uchar blue\n\
             end_header\n1 2 3 7 10 8 20 9 30\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.colors().unwrap(), &vec![[10, 20, 30]]);
        Ok(())
    }

    #[test]
    fn read_ply_prefers_canonical_normal_names() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("canonical_normals.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property float normal_x\nproperty float nx\n\
             property float normal_y\nproperty float ny\n\
             property float normal_z\nproperty float nz\n\
             end_header\n1 2 3 7 10 8 20 9 30\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.normals().unwrap(), &vec![[10.0, 20.0, 30.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_rejects_mixed_color_and_normal_triples() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mixed_triples.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar r\nproperty uchar green\nproperty uchar blue\n\
             property float normal_x\nproperty float ny\nproperty float nz\n\
             end_header\n1 2 3 7 20 30 7 8 9\n",
        )?;

        let cloud = read_ply(&path)?;
        assert!(cloud.colors().is_none());
        assert!(cloud.normals().is_none());
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_reads_every_binary_scalar_type() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scalars.ply");
        let properties = [
            ("double", "x"),
            ("short", "y"),
            ("uint", "z"),
            ("char", "a"),
            ("uchar", "b"),
            ("ushort", "c"),
            ("int", "d"),
            ("float", "e"),
        ];
        let mut values = Vec::new();
        values.extend_from_slice(&1.5f64.to_le_bytes());
        values.extend_from_slice(&(-2i16).to_le_bytes());
        values.extend_from_slice(&3u32.to_le_bytes());
        values.push((-4i8) as u8);
        values.push(5u8);
        values.extend_from_slice(&6u16.to_le_bytes());
        values.extend_from_slice(&(-7i32).to_le_bytes());
        values.extend_from_slice(&8.5f32.to_le_bytes());
        std::fs::write(&path, binary_ply(1, &properties, &values))?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.5, -2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_reads_reordered_and_unknown_ascii_properties(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("reordered.ply");
        std::fs::write(
            &path,
            "ply\n\
             format ascii 1.0\n\
             comment reordered\n\
             element vertex 2\n\
             property double z\n\
             property float y\n\
             property float x\n\
             property uchar alpha\n\
             property uchar blue\n\
             property uchar green\n\
             property uchar red\n\
             end_header\n\
             3 2 1 7 30 20 10\n\
             6 5 4 8 60 50 40\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(
            cloud.colors().expect("colors present"),
            &vec![[10, 20, 30], [40, 50, 60]]
        );
        assert!(cloud.normals().is_none());
        Ok(())
    }

    #[test]
    fn read_ply_skips_unknown_binary_properties() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("unknown.ply");
        // The unknown property sits between x and y, so a wrong offset for it
        // would shift the decoded coordinates.
        let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty uchar alpha\nproperty float y\nproperty float z\nend_header\n".to_vec();
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        bytes.push(42);
        for value in [2.0f32, 3.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&path, &bytes)?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        assert!(cloud.colors().is_none());
        assert!(cloud.normals().is_none());
        Ok(())
    }

    #[test]
    fn read_ply_reads_exactly_the_declared_vertex_count() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trailing.ply");
        let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_vec();
        for value in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&path, &bytes)?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_ignores_a_face_element_after_the_vertices() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("faces.ply");
        let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        for value in [1.0f32, 2.0, 3.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.push(3); // one triangle: count + three i32 indices
        for index in 0..3i32 {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        std::fs::write(&path, &bytes)?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_ignores_a_truncated_trailing_element() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("truncated_face.ply");
        let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        for value in [1.0f32, 2.0, 3.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&[3, 0, 0]); // truncated face record
        std::fs::write(&path, &bytes)?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_empty_cloud() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("empty.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 0\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\n\
             property float nx\nproperty float ny\nproperty float nz\n\
             end_header\n",
        )?;

        let cloud = read_ply(&path)?;
        assert!(cloud.is_empty());
        assert_eq!(cloud.colors().map(Vec::len), Some(0));
        assert_eq!(cloud.normals().map(Vec::len), Some(0));
        Ok(())
    }

    #[test]
    fn read_ply_rejects_missing_coordinate() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("missing.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nend_header\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MissingProperty("z"))),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_unsupported_format() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("big_endian.ply");
        std::fs::write(
            &path,
            "ply\nformat binary_big_endian 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::UnsupportedFormat(ref name)) if name == "binary_big_endian"),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_truncated_binary_vertex() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("truncated.ply");
        std::fs::write(
            &path,
            b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n\x00\x00\x80\x3f",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_short_ascii_row() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("short.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_reads_after_a_zero_count_element() -> Result<(), Box<dyn std::error::Error>> {
        // A zero-count element has no records to skip, so it may precede the
        // vertex element.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("order_zero.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement face 0\nproperty list uchar int vertex_indices\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_header_rejects_vertex_after_a_populated_element(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("order_populated.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement face 1\nproperty list uchar int vertex_indices\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::VertexNotFirst)),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_duplicate_vertex_property_names() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("duplicate_property.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 99 2 3\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader(
                    "duplicate or trailing vertex property"
                ))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_too_many_vertex_properties() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("too_many_properties.ply");
        let mut header = String::from("ply\nformat ascii 1.0\nelement vertex 0\n");
        for index in 0..=MAX_VERTEX_PROPERTIES {
            header.push_str(&format!("property char p{index}\n"));
        }
        header.push_str("end_header\n");
        std::fs::write(&path, header)?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader("too many vertex properties"))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_out_of_range_integer_in_ignored_property(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("uchar_range.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar alpha\nend_header\n1 2 3 256\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_an_over_long_header_line() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("long_header.ply");
        let comment = "a".repeat(MAX_HEADER_LINE);
        std::fs::write(
            &path,
            format!(
                "ply\nformat ascii 1.0\ncomment {comment}\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
            ),
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader("header line exceeds 4096 bytes"))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_an_over_long_ascii_row() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("long_row.ply");
        let row = "1".repeat(MAX_ASCII_ROW + 1);
        std::fs::write(
            &path,
            format!(
                "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n{row}\n"
            ),
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_a_list_property_in_the_vertex_element(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("list.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty list uchar int extra\nend_header\n1 2 3 1 0\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::UnsupportedProperty)),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_an_unknown_property_type() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("type.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float128 x\nproperty float y\nproperty float z\nend_header\n1 2 3\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::UnsupportedType(ref name)) if name == "float128"),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_an_ascii_row_with_extra_values() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("extra.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3 4\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_a_non_numeric_ascii_value() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("nan.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 nope 3\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn initial_capacity_is_bounded() {
        assert_eq!(initial_capacity(0), 0);
        assert_eq!(initial_capacity(10), 10);
        assert_eq!(initial_capacity(usize::MAX), INITIAL_CAPACITY);
    }

    #[test]
    fn binary_capacity_uses_remaining_bytes() {
        assert_eq!(binary_capacity(1_000_000, 27, 27 * 3), 3);
        assert_eq!(binary_capacity(1_000_000, 27, 0), 0);
        assert_eq!(binary_capacity(2, 27, usize::MAX), 2);
        assert_eq!(
            binary_capacity(usize::MAX, 27, usize::MAX),
            INITIAL_CAPACITY
        );
        assert_eq!(binary_capacity(1, 0, usize::MAX), 1);
    }

    #[test]
    fn read_ply_accepts_crlf_line_endings() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let ascii = dir.path().join("crlf_ascii.ply");
        std::fs::write(
            &ascii,
            b"ply\r\nformat ascii 1.0\r\nelement vertex 1\r\n\
              property float x\r\nproperty float y\r\nproperty float z\r\n\
              end_header\r\n1 2 3\r\n",
        )?;
        assert_eq!(read_ply(&ascii)?.points(), &vec![[1.0, 2.0, 3.0]]);

        let binary = dir.path().join("crlf_binary.ply");
        let mut bytes = b"ply\r\nformat binary_little_endian 1.0\r\n\
                          element vertex 1\r\nproperty float x\r\n\
                          property float y\r\nproperty float z\r\n\
                          end_header\r\n"
            .to_vec();
        for value in [1.0f32, 2.0, 3.0] {
            bytes.extend(value.to_le_bytes());
        }
        std::fs::write(&binary, bytes)?;
        assert_eq!(read_ply(&binary)?.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_passes_through_non_finite_ascii_values() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("non_finite.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             end_header\nnan inf -inf\n",
        )?;

        let cloud = read_ply(&path)?;
        assert!(cloud.points()[0][0].is_nan());
        assert_eq!(cloud.points()[0][1], f64::INFINITY);
        assert_eq!(cloud.points()[0][2], f64::NEG_INFINITY);
        Ok(())
    }

    #[test]
    fn read_line_bounded_retries_an_interrupted_refill() {
        struct Interrupted<R> {
            inner: R,
            pending: bool,
        }

        impl<R: std::io::Read> std::io::Read for Interrupted<R> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                self.inner.read(buffer)
            }
        }

        impl<R: std::io::BufRead> std::io::BufRead for Interrupted<R> {
            fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
                if self.pending {
                    self.pending = false;
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
                }
                self.inner.fill_buf()
            }

            fn consume(&mut self, amount: usize) {
                self.inner.consume(amount);
            }
        }

        let mut reader = Interrupted {
            inner: std::io::Cursor::new(b"hello\n".to_vec()),
            pending: true,
        };
        let mut bytes = Vec::new();
        assert!(read_line_bounded(&mut reader, &mut bytes, MAX_HEADER_LINE).unwrap());
        assert_eq!(bytes, b"hello\n");
    }

    #[test]
    fn read_line_bounded_accepts_a_split_utf8_character() {
        // A one-byte BufReader splits the two bytes of `é` across fill_buf
        // calls; validation must happen after the whole line is assembled.
        let mut reader =
            std::io::BufReader::with_capacity(1, std::io::Cursor::new("é\n".as_bytes()));
        let mut bytes = Vec::new();
        assert!(read_line_bounded(&mut reader, &mut bytes, MAX_HEADER_LINE).unwrap());
        assert_eq!(std::str::from_utf8(&bytes).unwrap(), "é\n");
    }

    #[test]
    fn read_ply_accepts_a_non_ascii_comment() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("unicode_comment.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\ncomment café\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_ignores_a_non_vertex_scalar_property() -> Result<(), Box<dyn std::error::Error>> {
        // A scalar property of a trailing element must not enter the vertex
        // layout; if it did, the row would need a fourth value.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("face_scalar.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             element face 1\nproperty float area\n\
             end_header\n1 2 3\n4.5\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_rejects_a_wrong_format_version() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("version.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 2.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader("unsupported format version"))
            ),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_rejects_trailing_tokens_on_structured_lines(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cases = [
            (
                "format",
                "ply\nformat ascii 1.0 extra\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
                "trailing tokens on format line",
            ),
            (
                "element",
                "ply\nformat ascii 1.0\nelement vertex 0 extra\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
                "trailing tokens on element line",
            ),
            (
                "property",
                "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x extra\nproperty float y\nproperty float z\nend_header\n",
                "duplicate or trailing vertex property",
            ),
        ];
        for (name, contents, reason) in cases {
            let path = dir.path().join(format!("{name}.ply"));
            std::fs::write(&path, contents)?;
            let result = read_ply(&path);
            assert!(
                matches!(result, Err(PlyError::MalformedHeader(got)) if got == reason),
                "{name}: got {result:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn read_ply_rejects_an_empty_ascii_body() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("empty_body.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_accepts_lines_at_the_size_limits() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("limits.ply");
        // 4096-byte header line including the newline.
        let comment = "a".repeat(MAX_HEADER_LINE - "comment \n".len());
        // 65536-byte ASCII row including the newline; extra whitespace is
        // allowed between values.
        let row = format!("1 2 3{}\n", " ".repeat(MAX_ASCII_ROW - "1 2 3\n".len()));
        std::fs::write(
            &path,
            format!(
                "ply\nformat ascii 1.0\ncomment {comment}\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n{row}"
            ),
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_rejects_a_truncated_body_for_a_large_declared_count(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // The header asks for 1.1M vertices but the body is empty; the reader
        // must fail on the first record instead of trusting the count.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("huge.ply");
        std::fs::write(
            &path,
            "ply\nformat binary_little_endian 1.0\nelement vertex 1100000\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )?;

        let result = read_ply(&path);
        assert!(
            matches!(result, Err(PlyError::MalformedVertex { index: 0 })),
            "got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn scalar_types_decode_and_parse_every_name() {
        let names = [
            ("char", ScalarType::I8),
            ("int8", ScalarType::I8),
            ("uchar", ScalarType::U8),
            ("uint8", ScalarType::U8),
            ("short", ScalarType::I16),
            ("int16", ScalarType::I16),
            ("ushort", ScalarType::U16),
            ("uint16", ScalarType::U16),
            ("int", ScalarType::I32),
            ("int32", ScalarType::I32),
            ("uint", ScalarType::U32),
            ("uint32", ScalarType::U32),
            ("float", ScalarType::F32),
            ("float32", ScalarType::F32),
            ("double", ScalarType::F64),
            ("float64", ScalarType::F64),
        ];
        for (name, expected) in names {
            assert_eq!(ScalarType::from_name(name), Some(expected), "{name}");
        }
        assert_eq!(ScalarType::from_name("float128"), None);

        let binary = [
            (ScalarType::I8, (-4i8).to_le_bytes().to_vec(), -4.0),
            (ScalarType::U8, vec![255], 255.0),
            (ScalarType::I16, (-2i16).to_le_bytes().to_vec(), -2.0),
            (ScalarType::U16, 6u16.to_le_bytes().to_vec(), 6.0),
            (ScalarType::I32, (-7i32).to_le_bytes().to_vec(), -7.0),
            (ScalarType::U32, 3u32.to_le_bytes().to_vec(), 3.0),
            (ScalarType::F32, 8.5f32.to_le_bytes().to_vec(), 8.5),
            (ScalarType::F64, 1.5f64.to_le_bytes().to_vec(), 1.5),
        ];
        for (ty, bytes, expected) in binary {
            assert_eq!(ty.read_le(&bytes), expected, "{ty:?}");
        }

        let ascii = [
            (ScalarType::I8, "-4", -4.0),
            (ScalarType::U8, "255", 255.0),
            (ScalarType::I16, "-2", -2.0),
            (ScalarType::U16, "6", 6.0),
            (ScalarType::I32, "-7", -7.0),
            (ScalarType::U32, "3", 3.0),
            (ScalarType::F32, "8.5", 8.5),
            (ScalarType::F64, "1.5", 1.5),
        ];
        for (ty, token, expected) in ascii {
            assert_eq!(ty.parse_ascii(token), Some(expected), "{ty:?}");
        }
        assert_eq!(ScalarType::I32.parse_ascii("1.5"), None);
        assert_eq!(ScalarType::U8.parse_ascii("-1"), None);

        // Declared-width validation.
        assert_eq!(ScalarType::U8.parse_ascii("255"), Some(255.0));
        assert_eq!(ScalarType::U8.parse_ascii("256"), None);
        assert_eq!(ScalarType::I8.parse_ascii("127"), Some(127.0));
        assert_eq!(ScalarType::I8.parse_ascii("128"), None);
        assert_eq!(ScalarType::I8.parse_ascii("-128"), Some(-128.0));
        assert_eq!(ScalarType::I8.parse_ascii("-129"), None);
        assert_eq!(ScalarType::U16.parse_ascii("65535"), Some(65535.0));
        assert_eq!(ScalarType::U16.parse_ascii("65536"), None);
        // `float` rounds like the binary decoder; `double` keeps its precision.
        assert_eq!(ScalarType::F32.parse_ascii("16777217"), Some(16777216.0));
        assert_eq!(ScalarType::F64.parse_ascii("16777217"), Some(16777217.0));
    }

    #[test]
    fn read_ply_clamps_float_colors() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("float_colors.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property float red\nproperty float green\nproperty float blue\n\
             end_header\n1 2 3 300.4 -1 12.6\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.colors().unwrap(), &vec![[255, 0, 13]]);
        Ok(())
    }

    #[test]
    fn read_ply_ignores_ascii_rows_after_the_declared_count(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("extra_rows.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n4 5 6\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_rejects_malformed_headers() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cases = [
            (
                "no_magic",
                "not_ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "expected 'ply' magic",
            ),
            (
                "no_format",
                "ply\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "element before format line",
            ),
            (
                "format_after_element",
                "ply\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nformat ascii 1.0\nend_header\n".to_owned(),
                "element before format line",
            ),
            (
                "duplicate_format",
                "ply\nformat ascii 1.0\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "duplicate or misplaced format line",
            ),
            (
                "duplicate_vertex",
                "ply\nformat ascii 1.0\nelement vertex 0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "duplicate vertex element",
            ),
            (
                "unknown_keyword",
                "ply\nformat ascii 1.0\nbogus\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "unknown header keyword",
            ),
            (
                "missing_end_header",
                "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\n".to_owned(),
                "missing end_header",
            ),
            (
                "missing_format",
                "ply\nend_header\n".to_owned(),
                "missing format line",
            ),
            (
                "missing_vertex",
                "ply\nformat ascii 1.0\nend_header\n".to_owned(),
                "missing vertex element",
            ),
            (
                "property_before_element",
                "ply\nformat ascii 1.0\nproperty float x\nend_header\n".to_owned(),
                "property before element",
            ),
            (
                "malformed_format",
                "ply\nformat ascii\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "malformed format line",
            ),
            (
                "malformed_element",
                "ply\nformat ascii 1.0\nelement\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "malformed element line",
            ),
            (
                "missing_element_count",
                "ply\nformat ascii 1.0\nelement vertex\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "missing element count",
            ),
            (
                "invalid_element_count",
                "ply\nformat ascii 1.0\nelement vertex nope\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "invalid element count",
            ),
            (
                "malformed_property",
                "ply\nformat ascii 1.0\nelement vertex 0\nproperty\nproperty float y\nproperty float z\nend_header\n".to_owned(),
                "malformed property line",
            ),
            (
                "malformed_list_property",
                "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar\nend_header\n".to_owned(),
                "malformed list property",
            ),
            (
                "trailing_property_tokens",
                "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty float area extra\nend_header\n".to_owned(),
                "trailing tokens on property line",
            ),
        ];

        for (name, contents, reason) in cases {
            let path = dir.path().join(format!("{name}.ply"));
            std::fs::write(&path, contents)?;
            let result = read_ply(&path);
            assert!(
                matches!(result, Err(PlyError::MalformedHeader(got)) if got == reason),
                "{name}: got {result:?}"
            );
        }

        // A binary vertex record wider than MAX_VERTEX_BYTES is rejected.
        let path = dir.path().join("wide_record.ply");
        let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 0\n");
        header.push_str("property float x\nproperty float y\nproperty float z\n");
        for index in 0..1022 {
            header.push_str(&format!("property float p{index}\n"));
        }
        header.push_str("end_header\n");
        std::fs::write(&path, header)?;
        let result = read_ply(&path);
        assert!(
            matches!(
                result,
                Err(PlyError::MalformedHeader(
                    "vertex record exceeds 4096 bytes"
                ))
            ),
            "wide record: got {result:?}"
        );
        Ok(())
    }

    #[test]
    fn read_ply_parses_integer_and_double_coordinates() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("types.ply");
        std::fs::write(
            &path,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty int x\nproperty short y\nproperty double z\nend_header\n-3 4 5.5\n",
        )?;

        let cloud = read_ply(&path)?;
        assert_eq!(cloud.points(), &vec![[-3.0, 4.0, 5.5]]);
        Ok(())
    }

    #[test]
    fn read_ply_binary_still_reads_the_fixed_layout() -> Result<(), Box<dyn std::error::Error>> {
        // 27-byte XYZRgbNormals record, written by hand.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("fixed.ply");
        let properties = [
            ("float", "x"),
            ("float", "y"),
            ("float", "z"),
            ("uchar", "red"),
            ("uchar", "green"),
            ("uchar", "blue"),
            ("float", "nx"),
            ("float", "ny"),
            ("float", "nz"),
        ];
        std::fs::write(
            &path,
            binary_ply(1, &properties, &layout_values(true, true)),
        )?;

        let cloud = read_ply_binary(&path, PlyType::XYZRgbNormals)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        assert_eq!(cloud.colors().unwrap(), &vec![[10, 20, 30]]);
        assert_eq!(cloud.normals().unwrap(), &vec![[0.0, 0.0, 1.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_binary_decodes_opensplat_sh_colors() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("opensplat.ply");
        let mut names = vec![
            "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        names.extend((0..45).map(|i| format!("f_rest_{i}")));
        names.extend(["opacity", "scale_0", "scale_1", "scale_2"].map(String::from));
        names.extend((0..4).map(|i| format!("rot_{i}")));

        let mut bytes = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
        for name in &names {
            bytes.push_str(&format!("property float {name}\n"));
        }
        bytes.push_str("end_header\n");
        let mut bytes = bytes.into_bytes();

        let mut values = vec![0.0f32; names.len()];
        values[..9].copy_from_slice(&[
            1.0,
            2.0,
            3.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.5 / SH_C0,
            -0.5 / SH_C0,
        ]);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, bytes)?;

        let cloud = read_ply_binary(&path, PlyType::OpenSplat)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        assert_eq!(cloud.colors().unwrap(), &vec![[128, 255, 0]]);
        assert_eq!(cloud.normals().unwrap(), &vec![[0.0, 0.0, 1.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_binary_accepts_a_long_header_line() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("long_header.ply");
        let comment = "a".repeat(MAX_HEADER_LINE);
        let mut bytes = format!(
            "ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex 1\n\
             property float x\nproperty float y\nproperty float z\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\n\
             property float nx\nproperty float ny\nproperty float nz\nend_header\n"
        )
        .into_bytes();
        bytes.extend_from_slice(&layout_values(true, true));
        std::fs::write(&path, bytes)?;

        let cloud = read_ply_binary(&path, PlyType::XYZRgbNormals)?;
        assert_eq!(cloud.points(), &vec![[1.0, 2.0, 3.0]]);
        Ok(())
    }

    #[test]
    fn read_ply_binary_returns_io_for_invalid_utf8_header() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("invalid_utf8.ply");
        let mut bytes = b"ply\nformat binary_little_endian 1.0\ncomment ".to_vec();
        bytes.push(0xff);
        bytes.extend_from_slice(
            b"\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n\
              property uchar red\nproperty uchar green\nproperty uchar blue\n\
              property float nx\nproperty float ny\nproperty float nz\nend_header\n",
        );
        bytes.extend_from_slice(&layout_values(true, true));
        std::fs::write(&path, bytes)?;

        let result = read_ply_binary(&path, PlyType::XYZRgbNormals);
        assert!(matches!(result, Err(PlyError::Io(_))), "got {result:?}");
        Ok(())
    }
}
