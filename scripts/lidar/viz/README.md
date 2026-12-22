# LiDAR odometry viewer

Look at a `lidar_odometry` (3D) or `lidar2d_odometry` (2D) run: the map,
our trajectory (against ground truth when given) and the scan at each step.

1. Run an example with `--viz <dir>` (see its README).
2. Pack the directory into one HTML page (three.js from a CDN; no server
   needed, open the file):

   ```bash
   python3 make_page.py <dir> run.html [--gt gt_poses.npy] [--title "KITTI 07"]
   ```

   The page plays through the scans. Drag to orbit (3D) or pan (2D), and use
   **follow** to ride along with the sensor.
3. Optional, a GIF for a README or a PR, recorded headless:

   ```bash
   npm install && npx playwright install chromium   # once
   node record.mjs run.html frames/ [--view overview|follow] [--every 2]
   python3 make_gif.py frames/ run.gif [--width 720]  # needs Pillow
   ```

   `record.mjs` renders on the GPU through ANGLE/Vulkan (it works headless on
   a Jetson Orin); set `VIZ_SOFTWARE_GL=1` to use SwiftShader instead.

Why not rerun (which other examples use): a page that opens with no install
and a GIF recorded headless are what this is for; rerun gives neither.

## Dataset format

`viz.json` gives `dims` (2 or 3), the number of `poses`, of `map` points and,
per kept scan, `[frame, points]`. `poses.f32`, `map.f32` and `scans.f32` are
little-endian f32 `x y z` rows (`z = 0` in 2D), in the world frame; the scans
are concatenated in the order listed.
