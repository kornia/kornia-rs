//! Tests for `fast_detect_cells_u8_into` and its per-cell 3x3 suppression.

use super::cells::suppress_non_maxima_cell;
use super::{
    fast_detect_cells_u8, fast_detect_cells_u8_into, fast_detect_rect_u8, CellDetectConfig,
    CellDetectError, CellDetectScratch, CellGridOptions, CellKeypoint, FastCorner, Rect,
};
use kornia_image::{Image, ImageSize};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn euroc_frame() -> Result<Image<u8, 1>, Box<dyn std::error::Error>> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/mh01_frame1.png");
    let png = kornia_io::png::read_image_png_mono8(path)?;
    Ok(Image::new(png.size(), png.as_slice().to_vec())?)
}

fn full_grid(image: &Image<u8, 1>) -> CellGridOptions {
    CellGridOptions {
        roi: Rect {
            x: 0,
            y: 0,
            w: image.width(),
            h: image.height(),
        },
        cell_inset: 0,
        suppress_non_maxima: false,
    }
}

fn config(cell_size: usize, cascade: &[f32], target_per_cell: usize) -> CellDetectConfig {
    CellDetectConfig {
        cell_size,
        threshold_cascade: cascade.to_vec(),
        target_per_cell,
        arc_length: 9,
        border: 3,
    }
}

/// `fast_detect_cells_u8_into` groups cells by cell row, so compare in
/// `cell_id` order; the stable sort keeps the order inside each cell.
fn by_cell(mut kps: Vec<CellKeypoint>) -> Vec<CellKeypoint> {
    kps.sort_by_key(|k| k.cell_id);
    kps
}

/// Strict 3x3 maxima of one cell's corners, by brute force.
fn strict_maxima(corners: &[FastCorner]) -> Vec<FastCorner> {
    corners
        .iter()
        .filter(|c| {
            corners.iter().all(|d| {
                let near = (d.xy[0] - c.xy[0]).abs() <= 1.0 && (d.xy[1] - c.xy[1]).abs() <= 1.0;
                d.xy == c.xy || !near || d.response < c.response
            })
        })
        .copied()
        .collect()
}

/// One cell at a time through `fast_detect_rect_u8`: the per-cell threshold
/// cascade, inset, mask and suppression written out directly.
fn reference_cells(
    image: &Image<u8, 1>,
    cfg: &CellDetectConfig,
    grid: CellGridOptions,
    occupancy: Option<&[bool]>,
) -> Vec<CellKeypoint> {
    let x_end = (grid.roi.x + grid.roi.w).min(image.width());
    let y_end = (grid.roi.y + grid.roi.h).min(image.height());
    let nx = (x_end - grid.roi.x).div_ceil(cfg.cell_size);
    let ny = (y_end - grid.roi.y).div_ceil(cfg.cell_size);
    let inset = grid.cell_inset;
    let mut out = Vec::new();
    for cell in 0..nx * ny {
        if occupancy.is_some_and(|occ| occ[cell]) {
            continue;
        }
        let x = grid.roi.x + (cell % nx) * cfg.cell_size;
        let y = grid.roi.y + (cell / nx) * cfg.cell_size;
        let w = cfg.cell_size.min(x_end - x);
        let h = cfg.cell_size.min(y_end - y);
        let inner = Rect {
            x: x + inset,
            y: y + inset,
            w: w.saturating_sub(2 * inset),
            h: h.saturating_sub(2 * inset),
        };
        let last = cfg.threshold_cascade.len() - 1;
        for (rung, &threshold) in cfg.threshold_cascade.iter().enumerate() {
            let mut corners =
                fast_detect_rect_u8(image, inner, threshold, cfg.arc_length, cfg.border);
            if grid.suppress_non_maxima {
                corners = strict_maxima(&corners);
            }
            if corners.is_empty() || (corners.len() < cfg.target_per_cell && rung != last) {
                continue;
            }
            if cfg.target_per_cell < corners.len() {
                corners.sort_by(|a, b| b.response.total_cmp(&a.response));
                corners.truncate(cfg.target_per_cell);
            }
            out.extend(corners.iter().map(|c| CellKeypoint {
                xy: c.xy,
                response: c.response,
                cell_id: cell as u32,
            }));
            break;
        }
    }
    out
}

#[test]
fn into_matches_the_allocating_detector_over_the_full_image() -> TestResult {
    let image = euroc_frame()?;
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    for cfg in [
        CellDetectConfig::default(),
        config(50, &[40.0, 20.0, 10.0, 5.0], 1),
        config(40, &[30.0, 15.0], 3),
        config(64, &[60.0], usize::MAX),
    ] {
        let (nx, ny) = (
            image.width().div_ceil(cfg.cell_size),
            image.height().div_ceil(cfg.cell_size),
        );
        let mask: Vec<bool> = (0..nx * ny).map(|i| i % 3 == 1).collect();
        for occupancy in [None, Some(&mask[..])] {
            let expected = fast_detect_cells_u8(&image, &cfg, occupancy);
            fast_detect_cells_u8_into(
                &image,
                &cfg,
                full_grid(&image),
                occupancy,
                &mut scratch,
                &mut out,
            )?;
            assert!(!expected.is_empty());
            assert_eq!(
                by_cell(out.clone()),
                expected,
                "cell size {}",
                cfg.cell_size
            );
        }
    }
    Ok(())
}

#[test]
fn into_matches_a_per_cell_reference_with_roi_inset_mask_and_suppression() -> TestResult {
    let image = euroc_frame()?;
    let roi = Rect {
        x: 13,
        y: 7,
        w: 700,
        h: 450,
    };
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    for (inset, suppress_non_maxima, target) in [
        (2, true, 1),
        (3, true, 4),
        (2, false, 2),
        (0, true, usize::MAX),
    ] {
        let cfg = config(48, &[40.0, 20.0, 10.0, 5.0], target);
        let grid = CellGridOptions {
            roi,
            cell_inset: inset,
            suppress_non_maxima,
        };
        let cells = roi.w.div_ceil(48) * roi.h.div_ceil(48);
        let mask: Vec<bool> = (0..cells).map(|i| (i / 3) % 2 == 0).collect();
        for occupancy in [None, Some(&mask[..])] {
            let expected = reference_cells(&image, &cfg, grid, occupancy);
            fast_detect_cells_u8_into(&image, &cfg, grid, occupancy, &mut scratch, &mut out)?;
            assert!(!expected.is_empty());
            assert_eq!(
                by_cell(out.clone()),
                expected,
                "inset {inset}, nms {suppress_non_maxima}, target {target}"
            );
        }
    }
    Ok(())
}

#[test]
fn isolated_peaks_survive_inside_their_inset_cells() -> TestResult {
    let size = ImageSize {
        width: 128,
        height: 128,
    };
    let mut pixels = vec![0u8; size.width * size.height];
    for (x, y) in [(30, 30), (80, 30), (30, 80), (80, 80)] {
        pixels[y * size.width + x] = 255;
    }
    let image = Image::new(size, pixels)?;
    let roi = Rect {
        x: 14,
        y: 14,
        w: 100,
        h: 100,
    };
    let grid = CellGridOptions {
        roi,
        cell_inset: 3,
        suppress_non_maxima: true,
    };
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    fast_detect_cells_u8_into(
        &image,
        &config(50, &[40.0, 20.0, 10.0, 5.0], 1),
        grid,
        None,
        &mut scratch,
        &mut out,
    )?;
    let mut found: Vec<(u32, [f32; 2])> = out.iter().map(|k| (k.cell_id, k.xy)).collect();
    found.sort_by_key(|f| f.0);
    assert_eq!(
        found,
        [
            (0, [30.0, 30.0]),
            (1, [80.0, 30.0]),
            (2, [30.0, 80.0]),
            (3, [80.0, 80.0])
        ]
    );
    Ok(())
}

#[test]
fn full_mask_and_roi_outside_the_image_give_no_keypoints() -> TestResult {
    let image = euroc_frame()?;
    let cfg = config(50, &[20.0], 2);
    let mut scratch = CellDetectScratch::default();
    let mut out = Vec::new();
    fast_detect_cells_u8_into(
        &image,
        &cfg,
        full_grid(&image),
        None,
        &mut scratch,
        &mut out,
    )?;
    assert!(!out.is_empty());

    let mask = vec![true; image.width().div_ceil(50) * image.height().div_ceil(50)];
    fast_detect_cells_u8_into(
        &image,
        &cfg,
        full_grid(&image),
        Some(&mask),
        &mut scratch,
        &mut out,
    )?;
    assert!(out.is_empty());

    let outside = CellGridOptions {
        roi: Rect {
            x: 1000,
            y: 0,
            w: 64,
            h: 64,
        },
        ..full_grid(&image)
    };
    fast_detect_cells_u8_into(&image, &cfg, outside, None, &mut scratch, &mut out)?;
    assert!(out.is_empty());
    Ok(())
}

#[test]
fn invalid_arguments_are_errors_and_clear_the_output() -> TestResult {
    let image = euroc_frame()?;
    let grid = full_grid(&image);
    let mut scratch = CellDetectScratch::default();
    let stale = CellKeypoint {
        xy: [1.0, 1.0],
        response: 1.0,
        cell_id: 0,
    };
    let mut out = vec![stale];
    let mut run = |cfg: &CellDetectConfig, grid: CellGridOptions, occupancy: Option<&[bool]>| {
        out.push(stale);
        let result =
            fast_detect_cells_u8_into(&image, cfg, grid, occupancy, &mut scratch, &mut out);
        assert!(out.is_empty());
        result
    };

    assert_eq!(
        run(&config(50, &[], 1), grid, None),
        Err(CellDetectError::EmptyThresholdCascade)
    );
    assert_eq!(
        run(&config(0, &[20.0], 1), grid, None),
        Err(CellDetectError::ZeroCellSize)
    );
    let wide_inset = CellGridOptions {
        cell_inset: 25,
        ..grid
    };
    assert_eq!(
        run(&config(50, &[20.0], 1), wide_inset, None),
        Err(CellDetectError::CellInsetTooLarge {
            cell_inset: 25,
            cell_size: 50
        })
    );
    // 752 x 480 in 50 px cells is a 16 x 10 grid.
    assert_eq!(
        run(&config(50, &[20.0], 1), grid, Some(&[false; 150])),
        Err(CellDetectError::OccupancyLength {
            expected: 160,
            got: 150
        })
    );
    Ok(())
}

fn corner(x: f32, y: f32, response: f32) -> FastCorner {
    FastCorner {
        xy: [x, y],
        response,
    }
}

#[test]
fn suppression_keeps_strict_maxima_and_ignores_pixels_outside_the_cell() {
    let cell = Rect {
        x: 8,
        y: 8,
        w: 32,
        h: 24,
    };
    let (mut scores, mut keep) = (Vec::new(), Vec::new());
    let mut corners = vec![
        corner(10.0, 10.0, 0.5),
        corner(11.0, 11.0, 0.3), // diagonal neighbour of a stronger corner
        corner(20.0, 20.0, 0.4), // equal pair: neither is a strict maximum
        corner(21.0, 20.0, 0.4),
        corner(8.0, 15.0, 0.1),  // on the cell's left edge
        corner(39.0, 31.0, 0.2), // bottom-right pixel of the cell
        corner(30.0, 12.0, 0.2), // two pixels from the next corner
        corner(32.0, 12.0, 0.9),
    ];
    suppress_non_maxima_cell(&mut corners, cell, &mut scores, &mut keep);
    assert_eq!(
        corners,
        [
            corner(10.0, 10.0, 0.5),
            corner(8.0, 15.0, 0.1),
            corner(39.0, 31.0, 0.2),
            corner(30.0, 12.0, 0.2),
            corner(32.0, 12.0, 0.9),
        ]
    );

    // The scratch carries no scores from the previous call: a weak corner
    // where a strong one was suppresses nothing.
    let mut corners = vec![corner(11.0, 10.0, 0.05), corner(21.0, 20.0, 0.05)];
    suppress_non_maxima_cell(&mut corners, cell, &mut scores, &mut keep);
    assert_eq!(corners.len(), 2);
    assert!(scores.iter().all(|&s| s == 0.0));
}
