mod responses;
pub use responses::*;

mod fast;
pub use fast::*;

mod orb;
pub use orb::*;

mod r#match;
pub use r#match::*;

mod cells;
#[cfg(test)]
mod cells_tests;
mod corner_subpix;
mod good_features;
pub use cells::{
    fast_detect_cells_u8, fast_detect_cells_u8_into, fast_detect_pyramid_u8, fast_detect_rect_u8,
    CellDetectConfig, CellDetectError, CellDetectScratch, CellGridOptions, CellKeypoint,
    FastCorner, PyramidKeypoint, Rect,
};
pub use corner_subpix::{corner_sub_pix, CORNER_SUB_PIX_MAX_HALF_WIN};
pub use good_features::{good_features_to_track, GoodFeaturesParams, GoodFeaturesScratch};

pub(crate) mod sift;
/// The SIFT API: the two entry points, the matcher, and the types they exchange.
///
/// The per-stage kernels (blur, extremum search, orientation assignment,
/// descriptor) are deliberately *not* re-exported. They take raw slices plus
/// explicit strides and only make sense in the order the pipeline calls them,
/// so publishing them would commit this crate to signatures that exist to serve
/// one caller.
///
/// `SiftConfigError` does belong here: it is the error half of both entry
/// points' `Result`, so without it a caller can neither match on a failure nor
/// implement `From` to carry one through `?`.
pub use sift::{
    l2_sq, l2_sq_scalar, sift_detect_and_compute, sift_match_descriptors,
    sift_match_descriptors_scalar, FirstOctave, SiftConfig, SiftConfigError, SiftFeatures,
    SiftKeypoint, SiftWorkspace, DESCR_LEN, ORI_HIST_BINS, SIFT_IMG_BORDER, SIFT_MAX_INTERP_STEPS,
};
