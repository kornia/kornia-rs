use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use super::{CameraModelId, ColmapCamera, ColmapImage, ColmapPoint3d};

/// Error types for the COLMAP module.
#[derive(Debug, thiserror::Error)]
pub enum ColmapError {
    /// Error reading or writing file
    #[error("error reading or writing file")]
    IoError(#[from] std::io::Error),

    /// Invalid number of camera parameters
    #[error("Invalid number of camera parameters")]
    InvalidNumCameraParams(usize),

    /// Parse error
    #[error("Parse error {0}")]
    ParseError(String),
}

/// Read the cameras.txt file and return a vector of ColmapCamera structs.
///
/// Lines that are empty or start with `#` are skipped wherever they appear,
/// as COLMAP's own reader does.
///
/// # Arguments
///
/// * `path` - The path to the cameras.txt file.
///
/// # Returns
///
/// A vector of ColmapCamera structs.
pub fn read_cameras_txt(path: impl AsRef<Path>) -> Result<Vec<ColmapCamera>, ColmapError> {
    // open the file and create a buffered reader
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let cameras = reader
        .lines()
        .filter(|line| line.as_ref().map_or(true, |line| !is_skipped(line)))
        .map(|line| -> Result<ColmapCamera, ColmapError> {
            let line = line.map_err(ColmapError::from)?;
            parse_camera_line(&line)
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(cameras)
}

/// Read the points3D.txt file and return a vector of ColmapPoint3d structs.
///
/// Lines that are empty or start with `#` are skipped wherever they appear,
/// as COLMAP's own reader does.
///
/// # Arguments
///
/// * `path` - The path to the points3D.txt file.
///
/// # Returns
///
/// A vector of ColmapPoint3d structs.
pub fn read_points3d_txt(path: impl AsRef<Path>) -> Result<Vec<ColmapPoint3d>, ColmapError> {
    // open the file and create a buffered reader
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let points = reader
        .lines()
        .filter(|line| line.as_ref().map_or(true, |line| !is_skipped(line)))
        .map(|line| -> Result<ColmapPoint3d, ColmapError> {
            let line = line.map_err(ColmapError::from)?;
            parse_point3d_line(&line)
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(points)
}

/// Read the images.txt file and return a vector of ColmapImage structs.
///
/// Lines that are empty or start with `#` are skipped between images, as
/// COLMAP's own reader does; the line after each image line is its POINTS2D
/// line, which may be empty. NAME is the rest of the image line, so it may
/// contain spaces. An image line that is the last line of the file is a
/// [`ColmapError::ParseError`]; COLMAP's reader drops such an image silently.
///
/// # Arguments
///
/// * `path` - The path to the images.txt file.
///
/// # Returns
///
/// A vector of ColmapImage structs.
pub fn read_images_txt(path: impl AsRef<Path>) -> Result<Vec<ColmapImage>, ColmapError> {
    // open the file and create a buffered reader
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut lines = reader.lines();
    let mut images = Vec::new();
    while let Some(line1) = lines.next() {
        let line1 = line1?;
        if is_skipped(&line1) {
            continue;
        }
        // The POINTS2D line always follows its image line, and is empty for
        // an image without observations.
        let line2 = lines
            .next()
            .ok_or_else(|| ColmapError::ParseError("Invalid number of lines".to_string()))??;
        images.push(parse_image_line(&line1, &line2)?);
    }

    Ok(images)
}

/// Whether COLMAP skips `line` between records: empty after trimming, or a
/// `#` comment.
fn is_skipped(line: &str) -> bool {
    let line = line.trim();
    line.is_empty() || line.starts_with('#')
}

/// Utility functions for parsing COLMAP text files
fn parse_part<T: std::str::FromStr>(s: &str) -> Result<T, ColmapError>
where
    T::Err: std::fmt::Display,
{
    s.parse::<T>()
        .map_err(|e| ColmapError::ParseError(format!("{s}: {e}")))
}

/// Parse a camera line and return a ColmapCamera struct.
/// NOTE: The number of parameters depends on the camera model.
///       CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[0], PARAMS[1], ...
fn parse_camera_line(line: &str) -> Result<ColmapCamera, ColmapError> {
    // split the line into parts by whitespace
    let parts = line.split_whitespace().collect::<Vec<_>>();

    if parts.len() < 5 {
        return Err(ColmapError::ParseError(format!(
            "Invalid number of parts: {parts_len}",
            parts_len = parts.len()
        )));
    }

    Ok(ColmapCamera {
        camera_id: parse_part(parts[0])?,
        model_id: parse_camera_model_id(parts[1])?,
        width: parse_part(parts[2])?,
        height: parse_part(parts[3])?,
        params: parts[4..]
            .iter()
            .map(|s| parse_part(s))
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn parse_camera_model_id(model_id: &str) -> Result<CameraModelId, ColmapError> {
    match model_id {
        "SIMPLE_PINHOLE" => Ok(CameraModelId::CameraModelSimplePinhole),
        "PINHOLE" => Ok(CameraModelId::CameraModelPinhole),
        "SIMPLE_RADIAL" => Ok(CameraModelId::CameraModelSimplifiedRadial),
        "RADIAL" => Ok(CameraModelId::CameraModelRadial),
        "OPENCV" => Ok(CameraModelId::CameraModelOpenCV),
        "OPENCV_FISHEYE" => Ok(CameraModelId::CameraModelOpenCVFisheye),
        "FULL_OPENCV" => Ok(CameraModelId::CameraModelFullOpenCV),
        "FOV" => Ok(CameraModelId::CameraModelFOV),
        "SIMPLE_RADIAL_FISHEYE" => Ok(CameraModelId::CameraModelSimpleRadialFisheye),
        "RADIAL_FISHEYE" => Ok(CameraModelId::CameraModelRadialFisheye),
        "THIN_PRISM_FISHEYE" => Ok(CameraModelId::CameraModelThinPrismFisheye),
        _ => Err(ColmapError::ParseError(format!(
            "Invalid camera model id: {model_id}"
        ))),
    }
}

/// Parse a point3d line and return a ColmapPoint3d struct.
/// NOTE: The number of parameters depends on the camera model.
///       POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[0], TRACK[1], ...
fn parse_point3d_line(line: &str) -> Result<ColmapPoint3d, ColmapError> {
    // split the line into parts by whitespace
    let parts = line.split_whitespace().collect::<Vec<_>>();

    // check if the number of parts is correct
    if parts.len() < 8 {
        return Err(ColmapError::ParseError(format!(
            "Invalid number of parts: {}",
            parts.len()
        )));
    }

    Ok(ColmapPoint3d {
        point3d_id: parse_part(parts[0])?,
        xyz: parts[1..4]
            .iter()
            .map(|s| parse_part(s))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| {
                ColmapError::ParseError("Invalid number of xyz coordinates".to_string())
            })?,
        rgb: parts[4..7]
            .iter()
            .map(|s| parse_part(s))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| {
                ColmapError::ParseError("Invalid number of rgb coordinates".to_string())
            })?,
        error: parse_part(parts[7])?,
        track: parts[8..]
            .chunks_exact(2)
            .map(|chunk| -> Result<(u32, u32), ColmapError> {
                Ok((parse_part(chunk[0])?, parse_part(chunk[1])?))
            })
            .collect::<Result<Vec<_>, _>>()?,
    })
}

/// Parse an image line and return a ColmapImage struct.
/// #   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
/// #   POINTS2D[] as (X, Y, POINT3D_ID)
fn parse_image_line(line1: &str, line2: &str) -> Result<ColmapImage, ColmapError> {
    // split the line into parts by whitespace
    let parts1 = line1.split_whitespace().collect::<Vec<_>>();
    // A `#` line in the POINTS2D position holds no points: COLMAP's reader
    // stops at the first token that is not a number.
    let parts2 = if line2.trim_start().starts_with('#') {
        Vec::new()
    } else {
        line2.split_whitespace().collect::<Vec<_>>()
    };
    // Each observation is X, Y, POINT3D_ID: a leftover value means the line
    // is not a POINTS2D line, e.g. the next image line when one is missing.
    if parts2.len() % 3 != 0 {
        return Err(ColmapError::ParseError(format!(
            "Invalid number of POINTS2D values: {}",
            parts2.len()
        )));
    }

    // check if the number of parts is correct (indexed up to parts1[9] below)
    if parts1.len() < 10 {
        return Err(ColmapError::ParseError(format!(
            "Invalid number of image parts: {}",
            parts1.len()
        )));
    }

    // NAME is the rest of the line after CAMERA_ID: names may contain
    // whitespace.
    let name = parts1[..9]
        .iter()
        .fold(line1.trim_start(), |rest, part| {
            rest[part.len()..].trim_start()
        })
        .trim_end()
        .to_string();

    Ok(ColmapImage {
        image_id: parse_part(parts1[0])?,
        rotation: parts1[1..5]
            .iter()
            .map(|s| parse_part(s))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| {
                ColmapError::ParseError("Invalid number of rotation coordinates".to_string())
            })?,
        translation: parts1[5..8]
            .iter()
            .map(|s| parse_part(s))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| {
                ColmapError::ParseError("Invalid number of translation coordinates".to_string())
            })?,
        camera_id: parse_part(parts1[8])?,
        name,
        points2d: parts2
            .chunks_exact(3)
            .map(|chunk| -> Result<(f64, f64, i64), ColmapError> {
                Ok((
                    parse_part(chunk[0])?,
                    parse_part(chunk[1])?,
                    parse_part(chunk[2])?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_image_line_too_few_parts() {
        // Regression: short image lines used to index out of bounds and panic.
        for line1 in ["", "1 2", "1 0 0 0 1 0 0 0 1"] {
            let res = parse_image_line(line1, "");
            assert!(matches!(res, Err(ColmapError::ParseError(_))), "{line1:?}");
        }
        let img = parse_image_line("1 1 0 0 0 0.5 0.5 0.5 2 img.png", "1.0 2.0 -1");
        assert!(img.is_ok());
    }

    #[test]
    fn test_read_images_txt_short_line() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("images.txt");
        std::fs::write(&path, b"#\n#\n#\n#\n1 2\n\n")?;
        let res = read_images_txt(&path);
        assert!(matches!(res, Err(ColmapError::ParseError(_))));
        Ok(())
    }

    /// The header of each file as COLMAP writes it.
    const CAMERAS_HEADER: &str = "# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: 2\n";
    const IMAGES_HEADER: &str = "# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: 2, mean observations per image: 0.5\n";
    const POINTS_HEADER: &str = "# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n# Number of points: 2, mean track length: 1\n";
    const CAMERAS: &str = "1 PINHOLE 640 480 500 500 320 240\n2 PINHOLE 640 480 510 510 320 240\n";
    const IMAGES: &str = "1 1 0 0 0 0 0 0 1 a.png\n10.5 20.5 -1\n2 1 0 0 0 0 0 0 1 b.png\n\n";
    const POINTS: &str = "1 0.5 0.5 0.5 255 0 0 0.1 1 0\n2 0.6 0.6 0.6 255 0 0 0.1\n";

    fn write(dir: &tempfile::TempDir, name: &str, text: &str) -> std::path::PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn test_read_cameras_txt_header_variants() -> Result<(), ColmapError> {
        let dir = tempfile::tempdir()?;
        for text in [
            format!("{CAMERAS_HEADER}{CAMERAS}"),
            // no header: COLMAP reads both cameras
            CAMERAS.to_string(),
            // trailing and inner blank lines, an extra comment, CRLF ends
            format!("{CAMERAS_HEADER}# extra\n\n{CAMERAS}\n  \n"),
            format!("{CAMERAS_HEADER}{CAMERAS}").replace('\n', "\r\n"),
        ] {
            let cameras = read_cameras_txt(write(&dir, "cameras.txt", &text))?;
            let ids = cameras.iter().map(|c| c.camera_id).collect::<Vec<_>>();
            assert_eq!(ids, [1, 2], "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn test_read_points3d_txt_header_variants() -> Result<(), ColmapError> {
        let dir = tempfile::tempdir()?;
        for text in [
            format!("{POINTS_HEADER}{POINTS}"),
            POINTS.to_string(),
            format!("{POINTS_HEADER}\n{POINTS}\n"),
        ] {
            let points = read_points3d_txt(write(&dir, "points3D.txt", &text))?;
            let ids = points.iter().map(|p| p.point3d_id).collect::<Vec<_>>();
            assert_eq!(ids, [1, 2], "{text:?}");
            assert_eq!(points[0].track, [(1, 0)]);
            assert!(points[1].track.is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_read_images_txt_header_variants() -> Result<(), ColmapError> {
        let dir = tempfile::tempdir()?;
        for text in [
            format!("{IMAGES_HEADER}{IMAGES}"),
            IMAGES.to_string(),
            // the empty POINTS2D line of image 2 is kept; the blank line after it is skipped
            format!("{IMAGES_HEADER}\n# extra\n{IMAGES}\n"),
            format!("{IMAGES_HEADER}{IMAGES}").replace('\n', "\r\n"),
        ] {
            let images = read_images_txt(write(&dir, "images.txt", &text))?;
            let names = images.iter().map(|i| i.name.as_str()).collect::<Vec<_>>();
            assert_eq!(names, ["a.png", "b.png"], "{text:?}");
            assert_eq!(images[0].points2d, [(10.5, 20.5, -1)]);
            assert!(images[1].points2d.is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_read_images_txt_missing_points_line() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = write(&dir, "images.txt", "1 1 0 0 0 0 0 0 1 a.png");
        assert!(matches!(
            read_images_txt(path),
            Err(ColmapError::ParseError(_))
        ));
        Ok(())
    }

    #[test]
    fn test_read_images_txt_points_line_is_never_skipped() -> Result<(), ColmapError> {
        // A blank or `#` line right after an image line is its POINTS2D line,
        // not a comment: the next image must still be read as an image.
        let dir = tempfile::tempdir()?;
        for points_line in ["", "   ", "# not a comment here"] {
            let text = format!(
                "1 1 0 0 0 0 0 0 1 a.png\n{points_line}\n2 1 0 0 0 0 0 0 1 b.png\n1.0 2.0 7\n"
            );
            for text in [text.clone(), text.replace('\n', "\r\n")] {
                let images = read_images_txt(write(&dir, "images.txt", &text))?;
                let ids = images.iter().map(|i| i.image_id).collect::<Vec<_>>();
                assert_eq!(ids, [1, 2], "{text:?}");
                assert_eq!(images[1].points2d, [(1.0, 2.0, 7)], "{text:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_parse_image_line_rejects_partial_points2d() {
        let line1 = "1 1 0 0 0 0 0 0 1 a.png";
        // two values, and an image line in the POINTS2D position (10 values)
        for line2 in ["1.0 2.0", "2 1 0 0 0 0 0 0 1 b.png", "1.0 2.0 3 4.0"] {
            let res = parse_image_line(line1, line2);
            assert!(matches!(res, Err(ColmapError::ParseError(_))), "{line2:?}");
        }
    }

    #[test]
    fn test_read_images_txt_missing_points_line_is_an_error() -> Result<(), ColmapError> {
        // Image 1 lacks its POINTS2D line, so image 2's line takes its place.
        let dir = tempfile::tempdir()?;
        let text = "1 1 0 0 0 0 0 0 1 a.png\n2 1 0 0 0 0 0 0 1 b.png\n1.0 2.0 7\n";
        let res = read_images_txt(write(&dir, "images.txt", text));
        assert!(matches!(res, Err(ColmapError::ParseError(_))));
        Ok(())
    }

    #[test]
    fn test_parse_image_line_name_with_spaces() -> Result<(), ColmapError> {
        // Inner whitespace is kept exactly, including runs of spaces.
        let img = parse_image_line("1 1 0 0 0 0 0 0 2 a  b\tc.png", "")?;
        assert_eq!(img.name, "a  b\tc.png");
        let img = parse_image_line("1 1 0 0 0 0 0 0 2   left cam/0001 a.png \r", "")?;
        assert_eq!(img.name, "left cam/0001 a.png");
        assert_eq!(img.camera_id, 2);
        Ok(())
    }
}
