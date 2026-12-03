//! PLY writers for [`PointCloud`] and [`TriangleMesh`], following the PLY format
//! (<https://paulbourke.net/dataformats/ply/>).
//!
//! The point-cloud writers emit `x, y, z` as `f32`, then optional
//! `red, green, blue` as `u8`, then optional `nx, ny, nz` as `f32`.
//! Colors and normals are optional; the header declares only the properties
//! that are present. [`read_ply`](super::read_ply) reads every combination
//! back, and the full 27-byte layout also round-trips through
//! [`read_ply_binary`](super::read_ply_binary) with
//! [`PlyType::XYZRgbNormals`](super::PlyType).
//!
//! Coordinates and normals are narrowed from the cloud's `f64` to the `f32`
//! PLY stores. A value that is not finite as `f32` (including a finite `f64`
//! that overflows `f32`) is rejected instead of writing a vertex with an
//! invalid value. The cloud's coordinate frame, axes, handedness and units are
//! written unchanged; no conversion is applied.
//!
//! [`write_ply_mesh`] writes a binary little-endian triangle mesh with the
//! same vertex order (position, colors, normals) and the same finite and
//! attribute-length policy, plus a face list.

use std::fs::File;
use std::io::{BufWriter, Error, ErrorKind, Write};
use std::path::Path;

use super::parser::Format;
use super::PlyError;
use crate::mesh::TriangleMesh;
use crate::pointcloud::filter::attribute_length_mismatch;
use crate::pointcloud::PointCloud;

/// Writes a triangle mesh as a binary little-endian PLY file
/// (<https://paulbourke.net/dataformats/ply/>).
///
/// Vertices carry `float x y z`, then `uchar red green blue` when the mesh has
/// colors, then `float nx ny nz` when it has normals; faces are
/// `list uchar uint vertex_indices`. The vertex layout matches
/// [`write_ply_binary`] and the full-layout reader.
///
/// Coordinates and normals are narrowed to `f32`; a value that is not finite
/// as `f32` is rejected. Attribute lengths must be empty or one per vertex.
///
/// # Arguments
///
/// * `path` - Output file.
/// * `mesh` - The mesh; `normals` and `colors` must be empty or one per
///   vertex, and every index must address a vertex.
///
/// # Returns
///
/// `Ok(())` once the file is written.
///
/// # Errors
///
/// [`PlyError::AttributeLengthMismatch`] if colors or normals do not have one
/// entry per vertex, [`PlyError::NonFiniteValue`] if a vertex or normal is not
/// finite as `f32`, or [`PlyError::Io`] on a write failure (the file may be
/// left partly written) or with [`std::io::ErrorKind::InvalidInput`] for a
/// triangle index out of range. Validation runs before the file is created.
///
/// # Example
///
/// ```no_run
/// use kornia_3d::io::ply::write_ply_mesh;
/// use kornia_3d::mesh::TriangleMesh;
///
/// let mesh = TriangleMesh {
///     vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
///     triangles: vec![[0, 1, 2]],
///     ..TriangleMesh::default()
/// };
/// write_ply_mesh("triangle.ply", &mesh)?;
/// # Ok::<(), kornia_3d::io::ply::PlyError>(())
/// ```
pub fn write_ply_mesh(path: impl AsRef<Path>, mesh: &TriangleMesh) -> Result<(), PlyError> {
    let n = mesh.vertices.len();
    let has_normals = !mesh.normals.is_empty();
    let has_colors = !mesh.colors.is_empty();
    if has_normals && mesh.normals.len() != n {
        return Err(PlyError::AttributeLengthMismatch {
            attribute: "normals",
            len: mesh.normals.len(),
            expected: n,
        });
    }
    if has_colors && mesh.colors.len() != n {
        return Err(PlyError::AttributeLengthMismatch {
            attribute: "colors",
            len: mesh.colors.len(),
            expected: n,
        });
    }
    if mesh.triangles.iter().flatten().any(|&i| i as usize >= n) {
        return Err(PlyError::Io(Error::new(
            ErrorKind::InvalidInput,
            "triangle index out of range",
        )));
    }
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        if vertex.iter().any(|coord| !coord.is_finite()) {
            return Err(PlyError::NonFiniteValue {
                attribute: "point",
                index,
            });
        }
    }
    if has_normals {
        for (index, normal) in mesh.normals.iter().enumerate() {
            if normal.iter().any(|coord| !coord.is_finite()) {
                return Err(PlyError::NonFiniteValue {
                    attribute: "normal",
                    index,
                });
            }
        }
    }

    let mut w = BufWriter::new(std::fs::File::create(path)?);
    write_vertex_header(
        &mut w,
        n,
        has_colors,
        has_normals,
        Format::BinaryLittleEndian,
    )?;
    writeln!(w, "element face {}", mesh.triangles.len())?;
    writeln!(w, "property list uchar uint vertex_indices")?;
    writeln!(w, "end_header")?;
    for i in 0..n {
        write_vertex_record(
            &mut w,
            mesh.vertices[i],
            has_colors.then(|| mesh.colors[i]),
            has_normals.then(|| mesh.normals[i]),
            Format::BinaryLittleEndian,
        )?;
    }
    for t in &mesh.triangles {
        w.write_all(&[3u8])?;
        for i in t {
            w.write_all(&i.to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

impl Format {
    /// Value of the header's `format` line.
    fn name(self) -> &'static str {
        match self {
            Format::Ascii => "ascii",
            Format::BinaryLittleEndian => "binary_little_endian",
        }
    }
}

/// Write the vertex portion of the PLY header shared by the point-cloud and
/// mesh writers. The caller appends any remaining elements and `end_header`.
fn write_vertex_header(
    w: &mut impl Write,
    vertex_count: usize,
    has_colors: bool,
    has_normals: bool,
    format: Format,
) -> std::io::Result<()> {
    writeln!(w, "ply")?;
    writeln!(w, "format {} 1.0", format.name())?;
    writeln!(w, "element vertex {vertex_count}")?;
    writeln!(w, "property float x")?;
    writeln!(w, "property float y")?;
    writeln!(w, "property float z")?;
    if has_colors {
        writeln!(w, "property uchar red")?;
        writeln!(w, "property uchar green")?;
        writeln!(w, "property uchar blue")?;
    }
    if has_normals {
        writeln!(w, "property float nx")?;
        writeln!(w, "property float ny")?;
        writeln!(w, "property float nz")?;
    }
    Ok(())
}

/// Write one vertex in the shared order: position, color, normal.
fn write_vertex_record(
    w: &mut impl Write,
    position: [f32; 3],
    color: Option<[u8; 3]>,
    normal: Option<[f32; 3]>,
    format: Format,
) -> std::io::Result<()> {
    match format {
        Format::BinaryLittleEndian => {
            for coord in position {
                w.write_all(&coord.to_le_bytes())?;
            }
            if let Some(color) = color {
                w.write_all(&color)?;
            }
            if let Some(normal) = normal {
                for coord in normal {
                    w.write_all(&coord.to_le_bytes())?;
                }
            }
        }
        Format::Ascii => {
            write!(w, "{} {} {}", position[0], position[1], position[2])?;
            if let Some(color) = color {
                write!(w, " {} {} {}", color[0], color[1], color[2])?;
            }
            if let Some(normal) = normal {
                write!(w, " {} {} {}", normal[0], normal[1], normal[2])?;
            }
            writeln!(w)?;
        }
    }
    Ok(())
}

/// Write a point cloud as an ASCII PLY file
/// (<https://paulbourke.net/dataformats/ply/>).
///
/// The vertex properties are written in the order `x, y, z`, then
/// `red, green, blue` if the cloud has colors, then `nx, ny, nz` if it has
/// normals. The header declares exactly those properties and the number of
/// vertices, and the body has one line per vertex in the same order.
///
/// [`read_ply`](super::read_ply) reads the resulting ASCII file back.
///
/// # Arguments
///
/// * `path` - Destination file path.
/// * `cloud` - Cloud to write. Colors and normals are written when present.
///
/// # Returns
///
/// `Ok(())` once the file is fully written and flushed.
///
/// # Errors
///
/// * [`PlyError::AttributeLengthMismatch`] if colors or normals do not have
///   one entry per point.
/// * [`PlyError::NonFiniteValue`] if a coordinate or normal is not finite as
///   `f32`.
/// * [`PlyError::Io`] if the file cannot be created or written.
///
/// Validation runs before the file is created, so a rejected cloud leaves an
/// existing file untouched. For a valid cloud, `File::create` truncates the
/// destination before the first write; a write or flush error can leave a
/// truncated or incomplete file. Write to a temporary path first if the
/// original must be preserved.
///
/// Coordinates and normals are written in the cloud's own coordinate
/// convention and units; no axis, handedness or scale conversion is applied.
///
/// # Example
///
/// ```
/// use kornia_3d::io::ply::{read_ply, write_ply_ascii};
/// use kornia_3d::pointcloud::PointCloud;
///
/// let cloud = PointCloud::new(
///     vec![[1.0, 2.0, 3.0]],
///     Some(vec![[10, 20, 30]]),
///     None,
/// );
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("cloud.ply");
/// write_ply_ascii(&path, &cloud)?;
///
/// let read_back = read_ply(&path)?;
/// assert_eq!(read_back.points(), cloud.points());
/// assert_eq!(read_back.colors(), cloud.colors());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_ply_ascii(path: impl AsRef<Path>, cloud: &PointCloud) -> Result<(), PlyError> {
    write_ply(path.as_ref(), cloud, Format::Ascii)
}

/// Write a point cloud as a little-endian binary PLY file
/// (<https://paulbourke.net/dataformats/ply/>).
///
/// With both colors and normals the record is the 27-byte layout that
/// [`read_ply_binary`](super::read_ply_binary) decodes with
/// [`PlyType::XYZRgbNormals`](super::PlyType): `x, y, z` as `f32`,
/// `red, green, blue` as `u8`, `nx, ny, nz` as `f32`. [`read_ply`](super::read_ply)
/// reads every layout, including the shorter records.
///
/// Coordinates and normals are narrowed to `f32`; values that are not finite
/// as `f32` are rejected rather than written. The cloud's coordinate frame,
/// axes, handedness and units are written unchanged.
///
/// # Arguments
///
/// * `path` - Destination file path.
/// * `cloud` - Cloud to write. Colors and normals are written when present.
///
/// # Returns
///
/// `Ok(())` once the file is fully written and flushed.
///
/// # Errors
///
/// Same as [`write_ply_ascii`].
///
/// # Example
///
/// ```
/// use kornia_3d::io::ply::{read_ply, write_ply_binary};
/// use kornia_3d::pointcloud::PointCloud;
///
/// let cloud = PointCloud::new(
///     vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
///     Some(vec![[255, 0, 0], [0, 255, 0]]),
///     Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
/// );
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("cloud.ply");
/// write_ply_binary(&path, &cloud)?;
///
/// let read_back = read_ply(&path)?;
/// assert_eq!(read_back.len(), cloud.len());
/// assert_eq!(read_back.colors(), cloud.colors());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_ply_binary(path: impl AsRef<Path>, cloud: &PointCloud) -> Result<(), PlyError> {
    write_ply(path.as_ref(), cloud, Format::BinaryLittleEndian)
}

/// Validate the cloud, then write the header and body.
fn write_ply(path: &Path, cloud: &PointCloud, format: Format) -> Result<(), PlyError> {
    // Validate before creating the file so a rejected cloud does not truncate
    // an existing export.
    if let Some(mismatch) = attribute_length_mismatch(cloud) {
        return Err(PlyError::AttributeLengthMismatch {
            attribute: mismatch.attribute,
            len: mismatch.len,
            expected: mismatch.expected,
        });
    }
    validate_finite(cloud)?;

    let colors = cloud.colors();
    let normals = cloud.normals();
    let mut writer = BufWriter::new(File::create(path)?);
    write_vertex_header(
        &mut writer,
        cloud.len(),
        colors.is_some(),
        normals.is_some(),
        format,
    )?;
    writeln!(writer, "end_header")?;
    for (index, point) in cloud.points().iter().enumerate() {
        write_vertex_record(
            &mut writer,
            [point[0] as f32, point[1] as f32, point[2] as f32],
            colors.map(|colors| colors[index]),
            normals.map(|normals| {
                [
                    normals[index][0] as f32,
                    normals[index][1] as f32,
                    normals[index][2] as f32,
                ]
            }),
            format,
        )?;
    }
    writer.flush()?;
    Ok(())
}

/// Reject any coordinate or normal that is not finite after narrowing to the
/// `f32` the file stores, so a finite `f64` that overflows `f32` is caught.
fn validate_finite(cloud: &PointCloud) -> Result<(), PlyError> {
    for (index, point) in cloud.points().iter().enumerate() {
        if point.iter().any(|&coord| !(coord as f32).is_finite()) {
            return Err(PlyError::NonFiniteValue {
                attribute: "point",
                index,
            });
        }
    }
    if let Some(normals) = cloud.normals() {
        for (index, normal) in normals.iter().enumerate() {
            if normal.iter().any(|&coord| !(coord as f32).is_finite()) {
                return Err(PlyError::NonFiniteValue {
                    attribute: "normal",
                    index,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod mesh_tests {
    use super::*;

    /// Bytes before the payload: the header through `end_header\n`.
    fn payload_offset(bytes: &[u8]) -> usize {
        let end = b"end_header\n";
        bytes.windows(end.len()).position(|w| w == end).unwrap() + end.len()
    }

    /// Minimal parser of the files `write_ply_mesh` produces.
    fn read_back(bytes: &[u8]) -> TriangleMesh {
        let pos = payload_offset(bytes);
        let header = std::str::from_utf8(&bytes[..pos]).unwrap();
        let count = |name: &str| -> usize {
            header
                .lines()
                .find_map(|l| l.strip_prefix(&format!("element {name} ")))
                .unwrap()
                .parse()
                .unwrap()
        };
        let (nv, nf) = (count("vertex"), count("face"));
        let normals = header.contains("property float nx");
        let colors = header.contains("property uchar red");
        let mut b = &bytes[pos..];
        let mut f32_ = || {
            let v = f32::from_le_bytes(b[..4].try_into().unwrap());
            b = &b[4..];
            v
        };
        assert!(!colors, "color layout is checked byte-wise");
        let mut mesh = TriangleMesh::new();
        for _ in 0..nv {
            mesh.vertices.push([f32_(), f32_(), f32_()]);
            if normals {
                mesh.normals.push([f32_(), f32_(), f32_()]);
            }
        }
        for _ in 0..nf {
            assert_eq!(b[0], 3);
            let i = |k: usize| u32::from_le_bytes(b[1 + 4 * k..5 + 4 * k].try_into().unwrap());
            mesh.triangles.push([i(0), i(1), i(2)]);
            b = &b[13..];
        }
        assert!(b.is_empty());
        mesh
    }

    fn sample_mesh() -> TriangleMesh {
        TriangleMesh {
            vertices: vec![[0.0, 0.0, 0.0], [1.5, -0.0, 2.0], [0.25, 1.0, -3.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            colors: vec![],
            triangles: vec![[0, 1, 2], [2, 1, 0]],
        }
    }

    #[test]
    fn ply_mesh_round_trip() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mesh.ply");
        let mesh = sample_mesh();
        write_ply_mesh(&path, &mesh)?;
        let back = read_back(&std::fs::read(&path)?);
        assert_eq!(back, mesh);
        // bit-exact floats, including the sign of zero
        assert_eq!(back.vertices[1][1].to_bits(), (-0.0f32).to_bits());
        Ok(())
    }

    #[test]
    fn ply_mesh_colors_layout() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mesh.ply");
        let mut mesh = sample_mesh();
        mesh.normals.clear();
        mesh.colors = vec![[1, 2, 3], [4, 5, 6], [7, 8, 9]];
        write_ply_mesh(&path, &mesh)?;
        let bytes = std::fs::read(&path)?;
        let pos = payload_offset(&bytes);
        // 3 vertices x (12 B position + 3 B color), 2 faces x 13 B
        assert_eq!(bytes.len() - pos, 3 * 15 + 2 * 13);
        assert_eq!(&bytes[pos + 12..pos + 15], &[1, 2, 3]);
        assert_eq!(&bytes[pos + 27..pos + 30], &[4, 5, 6]);
        Ok(())
    }

    #[test]
    fn ply_mesh_golden_bytes() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mesh.ply");
        let mesh = TriangleMesh {
            vertices: vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [-1.0, 0.5, 0.25]],
            normals: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            colors: vec![[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            triangles: vec![[0, 1, 2]],
        };
        write_ply_mesh(&path, &mesh)?;
        let mut want = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n\
            property float x\nproperty float y\nproperty float z\n\
            property uchar red\nproperty uchar green\nproperty uchar blue\n\
            property float nx\nproperty float ny\nproperty float nz\n\
            element face 1\nproperty list uchar uint vertex_indices\nend_header\n"
            .to_vec();
        // per vertex: x y z (f32 LE), r g b, nx ny nz (f32 LE); then one face
        #[rustfmt::skip]
        want.extend([
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40,
            1, 2, 3,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f,
            0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x80, 0x40, 0x00, 0x00, 0xa0, 0x40,
            4, 5, 6,
            0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x80, 0x3e,
            7, 8, 9,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x00, 0x00,
            0x03, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
        ]);
        assert_eq!(std::fs::read(path)?, want);
        Ok(())
    }

    fn assert_rejected(mesh: &TriangleMesh) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.ply");
        let r = write_ply_mesh(&path, mesh);
        assert!(matches!(r, Err(PlyError::Io(e)) if e.kind() == ErrorKind::InvalidInput));
        assert!(!path.exists());
    }

    fn assert_attribute_mismatch(mesh: &TriangleMesh, attribute: &'static str) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.ply");
        let r = write_ply_mesh(&path, mesh);
        assert!(
            matches!(r, Err(PlyError::AttributeLengthMismatch { attribute: got, .. }) if got == attribute)
        );
        assert!(!path.exists());
    }

    #[test]
    fn ply_mesh_rejects_bad_index() {
        let mut mesh = sample_mesh();
        mesh.triangles.push([0, 1, 3]);
        assert_rejected(&mesh);
    }

    #[test]
    fn ply_mesh_rejects_attribute_lengths() {
        let mut mesh = sample_mesh();
        mesh.normals = vec![[0.0, 0.0, 1.0]];
        assert_attribute_mismatch(&mesh, "normals");
        let mut mesh = sample_mesh();
        mesh.colors = vec![[255, 0, 0]];
        assert_attribute_mismatch(&mesh, "colors");
    }

    #[test]
    fn ply_mesh_rejects_non_finite() {
        let dir = tempfile::tempdir().unwrap();
        let mut mesh = sample_mesh();
        mesh.vertices[0][0] = f32::NAN;
        let path = dir.path().join("point.ply");
        let r = write_ply_mesh(&path, &mesh);
        assert!(matches!(
            r,
            Err(PlyError::NonFiniteValue {
                attribute: "point",
                index: 0
            })
        ));
        assert!(!path.exists());

        let mut mesh = sample_mesh();
        mesh.normals[1][2] = f32::INFINITY;
        let path = dir.path().join("normal.ply");
        let r = write_ply_mesh(&path, &mesh);
        assert!(matches!(
            r,
            Err(PlyError::NonFiniteValue {
                attribute: "normal",
                index: 1
            })
        ));
        assert!(!path.exists());
    }

    #[test]
    fn ply_mesh_empty() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("empty.ply");
        write_ply_mesh(&path, &TriangleMesh::new())?;
        let bytes = std::fs::read(path)?;
        let text = std::str::from_utf8(&bytes)?;
        assert!(text.ends_with("end_header\n"));
        assert!(text.contains("element vertex 0\n") && text.contains("element face 0\n"));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};

    use super::*;

    /// Read the ASCII header, up to and including `end_header`.
    fn read_header(path: &Path) -> String {
        let file = File::open(path).unwrap();
        let mut header = String::new();
        for line in BufReader::new(file).lines() {
            let line = line.unwrap();
            header.push_str(&line);
            header.push('\n');
            if line == "end_header" {
                break;
            }
        }
        header
    }

    /// The `property ...` lines of a header, in order.
    fn properties(header: &str) -> Vec<&str> {
        header
            .lines()
            .filter(|line| line.starts_with("property "))
            .collect()
    }

    /// The body of an ASCII PLY file, after `end_header`.
    fn ascii_body(path: &Path) -> String {
        let text = std::fs::read_to_string(path).unwrap();
        let (_, body) = text.split_once("end_header\n").unwrap();
        body.to_owned()
    }

    fn full_cloud() -> PointCloud {
        PointCloud::new(
            vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
            Some(vec![[255, 0, 0], [0, 255, 0]]),
            Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        )
    }

    #[test]
    fn binary_xyz_rgb_normals_round_trips_through_read_ply(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("cloud.ply");
        let cloud = full_cloud();

        write_ply_binary(&path, &cloud)?;

        let read_back = super::super::read_ply(&path)?;
        assert_eq!(read_back.len(), cloud.len());
        assert_eq!(read_back.colors(), cloud.colors());
        for (got, expected) in read_back.points().iter().zip(cloud.points()) {
            for i in 0..3 {
                assert!(
                    (got[i] - expected[i]).abs() < 1e-6,
                    "{got:?} vs {expected:?}"
                );
            }
        }
        for (got, expected) in read_back
            .normals()
            .expect("writer always declares normals here")
            .iter()
            .zip(cloud.normals().expect("cloud has normals"))
        {
            for i in 0..3 {
                assert!(
                    (got[i] - expected[i]).abs() < 1e-6,
                    "{got:?} vs {expected:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn full_layout_round_trips_through_read_ply_binary() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("full_binary.ply");
        let cloud = full_cloud();
        write_ply_binary(&path, &cloud)?;

        let read_back = super::super::read_ply_binary(&path, super::super::PlyType::XYZRgbNormals)?;
        assert_eq!(read_back.points(), cloud.points());
        assert_eq!(read_back.colors(), cloud.colors());
        assert_eq!(read_back.normals(), cloud.normals());
        Ok(())
    }

    #[test]
    fn every_layout_round_trips_through_read_ply() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let points = vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]];
        let colors = Some(vec![[255, 0, 0], [0, 255, 0]]);
        let normals = Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]);
        let cases = [
            (None, None),
            (colors.clone(), None),
            (None, normals.clone()),
            (colors.clone(), normals.clone()),
        ];

        for (index, (case_colors, case_normals)) in cases.into_iter().enumerate() {
            let cloud = PointCloud::new(points.clone(), case_colors, case_normals);
            for (suffix, ascii) in [("binary", false), ("ascii", true)] {
                let path = dir.path().join(format!("case_{index}_{suffix}.ply"));
                if ascii {
                    write_ply_ascii(&path, &cloud)?;
                } else {
                    write_ply_binary(&path, &cloud)?;
                }
                let read_back = super::super::read_ply(&path)?;
                assert_eq!(read_back.len(), cloud.len());
                assert_eq!(read_back.colors(), cloud.colors());
                assert_eq!(read_back.normals(), cloud.normals());
                for (got, expected) in read_back.points().iter().zip(cloud.points()) {
                    for i in 0..3 {
                        assert!(
                            (got[i] - expected[i]).abs() < 1e-6,
                            "{got:?} vs {expected:?}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn header_declares_only_present_properties() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let points = vec![[1.0, 2.0, 3.0]];
        let colors = Some(vec![[4, 5, 6]]);
        let normals = Some(vec![[0.0, 0.0, 1.0]]);

        let cases = [
            (
                PointCloud::new(points.clone(), None, None),
                vec!["property float x", "property float y", "property float z"],
                12,
            ),
            (
                PointCloud::new(points.clone(), colors.clone(), None),
                vec![
                    "property float x",
                    "property float y",
                    "property float z",
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                ],
                15,
            ),
            (
                PointCloud::new(points.clone(), None, normals.clone()),
                vec![
                    "property float x",
                    "property float y",
                    "property float z",
                    "property float nx",
                    "property float ny",
                    "property float nz",
                ],
                24,
            ),
            (
                PointCloud::new(points, colors, normals),
                vec![
                    "property float x",
                    "property float y",
                    "property float z",
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                    "property float nx",
                    "property float ny",
                    "property float nz",
                ],
                27,
            ),
        ];

        for (index, (cloud, expected, stride)) in cases.iter().enumerate() {
            let path = dir.path().join(format!("case_{index}.ply"));
            write_ply_binary(&path, cloud)?;
            let header = read_header(&path);
            assert!(
                header.starts_with("ply\nformat binary_little_endian 1.0\n"),
                "header: {header}"
            );
            assert!(header.contains("element vertex 1\n"), "header: {header}");
            assert_eq!(properties(&header), *expected, "header: {header}");
            let file_len = std::fs::metadata(&path)?.len() as usize;
            assert_eq!(
                file_len - header.len(),
                *stride,
                "body stride for case {index}"
            );
        }
        Ok(())
    }

    #[test]
    fn binary_body_has_one_record_per_vertex() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("cloud.ply");
        let cloud = full_cloud();
        write_ply_binary(&path, &cloud)?;

        let header_len = read_header(&path).len();
        let file_len = std::fs::metadata(&path)?.len() as usize;
        assert_eq!(file_len - header_len, cloud.len() * 27);
        Ok(())
    }

    #[test]
    fn binary_xyz_rgb_matches_the_hand_written_record() -> Result<(), Box<dyn std::error::Error>> {
        // Independent fixture: the 15-byte XYZ+RGB record, written from the
        // PLY spec as IEEE-754 little-endian `f32` coordinates plus `u8` colors.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rgb.ply");
        let cloud = PointCloud::new(vec![[1.0, 2.0, 3.0]], Some(vec![[4, 5, 6]]), None);
        write_ply_binary(&path, &cloud)?;

        let bytes = std::fs::read(&path)?;
        let header_len = read_header(&path).len();
        assert_eq!(
            &bytes[header_len..],
            &[
                0x00, 0x00, 0x80, 0x3f, // x = 1.0
                0x00, 0x00, 0x00, 0x40, // y = 2.0
                0x00, 0x00, 0x40, 0x40, // z = 3.0
                4, 5, 6, // red, green, blue
            ]
        );
        Ok(())
    }

    #[test]
    fn ascii_round_trips_values() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("cloud.ply");
        write_ply_ascii(&path, &full_cloud())?;

        let header = read_header(&path);
        assert!(header.starts_with("ply\nformat ascii 1.0\n"), "{header}");

        let body = ascii_body(&path);
        let rows: Vec<Vec<&str>> = body
            .lines()
            .map(|line| line.split_whitespace().collect())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], ["0", "0", "0", "255", "0", "0", "0", "0", "1"]);
        assert_eq!(rows[1], ["1", "2", "3", "0", "255", "0", "0", "1", "0"]);
        Ok(())
    }

    #[test]
    fn ascii_xyz_only_writes_fractional_values() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("xyz.ply");
        let cloud = PointCloud::new(vec![[0.5, -1.25, 2.0]], None, None);
        write_ply_ascii(&path, &cloud)?;

        let header = read_header(&path);
        assert!(header.contains("element vertex 1\n"), "{header}");
        assert_eq!(
            properties(&header),
            vec!["property float x", "property float y", "property float z"]
        );
        let body = ascii_body(&path);
        let rows: Vec<Vec<&str>> = body
            .lines()
            .map(|line| line.split_whitespace().collect())
            .collect();
        assert_eq!(rows, vec![vec!["0.5", "-1.25", "2"]]);
        Ok(())
    }

    #[test]
    fn validation_failure_keeps_an_existing_file() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("keep.ply");
        write_ply_binary(&path, &full_cloud())?;
        let before = std::fs::read(&path)?;

        let bad = PointCloud::new(vec![[0.0, 0.0, 0.0]], Some(Vec::new()), None);
        assert!(write_ply_binary(&path, &bad).is_err());
        assert_eq!(std::fs::read(&path)?, before);

        let non_finite = PointCloud::new(vec![[f64::NAN, 0.0, 0.0]], None, None);
        assert!(write_ply_binary(&path, &non_finite).is_err());
        assert_eq!(std::fs::read(&path)?, before);
        Ok(())
    }

    #[test]
    fn empty_cloud_writes_zero_vertices() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cloud = PointCloud::new(Vec::new(), Some(Vec::new()), Some(Vec::new()));

        let binary = dir.path().join("empty_binary.ply");
        write_ply_binary(&binary, &cloud)?;
        let header = read_header(&binary);
        assert!(header.contains("element vertex 0\n"), "{header}");
        assert_eq!(
            std::fs::metadata(&binary)?.len() as usize,
            header.len(),
            "empty binary file must hold only the header"
        );

        let ascii = dir.path().join("empty_ascii.ply");
        write_ply_ascii(&ascii, &cloud)?;
        assert!(ascii_body(&ascii).is_empty());
        Ok(())
    }

    #[test]
    fn rejects_attribute_length_mismatch() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad.ply");
        let points = vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];

        let bad_colors = PointCloud::new(points.clone(), Some(vec![[0, 0, 0]]), None);
        let err = write_ply_binary(&path, &bad_colors).unwrap_err();
        assert!(
            matches!(
                err,
                PlyError::AttributeLengthMismatch {
                    attribute: "colors",
                    ..
                }
            ),
            "got {err:?}"
        );

        let bad_normals = PointCloud::new(points, None, Some(vec![[0.0, 0.0, 1.0]]));
        let err = write_ply_binary(&path, &bad_normals).unwrap_err();
        assert!(
            matches!(
                err,
                PlyError::AttributeLengthMismatch {
                    attribute: "normals",
                    ..
                }
            ),
            "got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn rejects_non_finite_values() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad.ply");

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            let cloud = PointCloud::new(vec![[bad, 0.0, 0.0]], None, None);
            let err = write_ply_ascii(&path, &cloud).unwrap_err();
            assert!(
                matches!(
                    err,
                    PlyError::NonFiniteValue {
                        attribute: "point",
                        index: 0
                    }
                ),
                "value {bad:?} gave {err:?}"
            );
        }

        let cloud = PointCloud::new(
            vec![[0.0, 0.0, 0.0]],
            None,
            Some(vec![[0.0, f64::NAN, 1.0]]),
        );
        let err = write_ply_binary(&path, &cloud).unwrap_err();
        assert!(
            matches!(
                err,
                PlyError::NonFiniteValue {
                    attribute: "normal",
                    index: 0
                }
            ),
            "got {err:?}"
        );
        Ok(())
    }
}
