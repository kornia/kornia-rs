//! Run with `cargo run -p kornia_3d_rerun -- camera`, `pnp`, or `cloud`.
mod camera_projection;
mod pnp_pose;
mod pointcloud_filter;

use rerun::blueprint::{
    components::PanelState, Blueprint, Grid, SelectionPanel, Spatial2DView, Spatial3DView,
    TimePanel,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

type Scene = fn(&rerun::RecordingStream) -> Result<()>;

fn main() -> Result<()> {
    const USAGE: &str = "usage: kornia_3d_rerun <camera|pnp|cloud> [--save FILE.rrd]";
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or(USAGE)?;
    let (scene, layout): (Scene, Blueprint) = match name.as_str() {
        "camera" => (
            camera_projection::run,
            Blueprint::new(
                Grid::new([
                    Spatial3DView::new("Pinhole")
                        .with_contents(["/pinhole/**", "- /pinhole/image/**"])
                        .into(),
                    Spatial2DView::new("Pinhole pixels")
                        .with_origin("/pinhole/image")
                        .into(),
                    Spatial3DView::new("Fisheye")
                        .with_contents(["/fisheye/**", "- /fisheye/image/**"])
                        .into(),
                    Spatial2DView::new("Fisheye pixels")
                        .with_origin("/fisheye/image")
                        .into(),
                ])
                .with_grid_columns(2),
            ),
        ),
        "pnp" => (
            pnp_pose::run,
            Blueprint::new(Spatial3DView::new(
                "Ground truth (blue) and estimate (gold)",
            )),
        ),
        "cloud" => (
            pointcloud_filter::run,
            Blueprint::new(Spatial3DView::new(
                "Input (grey), kept (green) and removed (orange)",
            )),
        ),
        _ => return Err(USAGE.into()),
    };
    let builder = rerun::RecordingStreamBuilder::new("Kornia 3D");
    let rec = match (args.next().as_deref(), args.next(), args.next()) {
        (None, None, None) => builder.spawn()?,
        (Some("--save"), Some(path), None) => builder.save(path)?,
        _ => return Err(USAGE.into()),
    };
    layout
        .with_selection_panel(SelectionPanel::from_state(PanelState::Collapsed))
        .with_time_panel(TimePanel::new().with_state(PanelState::Collapsed))
        .send(&rec, Default::default())?;
    scene(&rec)
}
