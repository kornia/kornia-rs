# Visualize the kornia-3d examples

Install a Rerun viewer matching the workspace SDK and put `rerun` on your PATH.
Run one scene from the workspace root. All data is synthetic.

```sh
cargo run -p kornia_3d_rerun -- camera
cargo run -p kornia_3d_rerun -- pnp
cargo run -p kornia_3d_rerun -- cloud
```

Append `--save scene.rrd` to any command to record without launching the viewer.

- **Camera** — The frusta show nominal intrinsics. The orange pixels come from
  the distorted pinhole and fisheye models. The fisheye canvas extends 64 pixels
  to the right to show the wide-angle point beyond the original 640 px image.
  Camera axes point right, down and forward.
- **PnP** — Green points are RANSAC inliers and orange points are outliers.
  The poses nearly coincide. The blue ground-truth plane is drawn at 1 m and
  the gold estimate at 0.7 m so both outlines are visible without moving the cameras.
- **Cloud** — Grey points are the original samples. Toggle the grid to inspect
  the 10 cm cells. Green marks the 27 retained centroids and orange the three
  isolated centroids that the filter removes.
