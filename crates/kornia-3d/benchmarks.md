# kornia-3d benchmarks

Add a dated section when you measure again after a change or on another machine.

## Analytic rig refine against kornia-slam's LM and PoseLib 2.0.5: 2026-12-27

| Field | Value |
|---|---|
| Commit | `aab13e42` (#2058) against main `823c32a0`, same worktree and target dir |
| Machine | x86_64 laptop, Linux, 12 threads, one core pinned |
| Rust | 1.98.1, `bench` profile |

```sh
RAYON_NUM_THREADS=1 taskset -c 3 cargo bench -p kornia-3d --bench bench_pnp -- \
  '^refine_pose_lm_analytic/|^kslam_rig_lm_reference/' --warm-up-time 1 --measurement-time 3
KORNIA_REFINE_OBSERVATIONS=/tmp/refine.txt \
  cargo bench -p kornia-3d --bench bench_pnp -- '^refine_pose_lm_analytic/'
OMP_NUM_THREADS=1 taskset -c 3 python crates/kornia-3d/benches/bench_poselib_refine.py /tmp/refine.txt
```

Without the kornia-slam reference patch from #2058, the first command prints only the
`refine_pose_lm_analytic` rows.

The `refine_pose_lm_analytic` group refines `scene` from a start 1° and about 1 % of the depth
off: L2 at 20, 200 and 1000 points, and Huber (4 px) at 200 points with 25 % outliers.
`two_camera` cases see every second observation through a second camera turned 0.5 rad and 12 cm
to the side. Main ran only the `mono_*` cases, as a throwaway copy of the group; main and the
branch ran interleaved, three rounds. Each cell is the criterion median in µs, per round.

| Case | main | branch |
|---|--:|--:|
| `mono_l2/20` | 1.97, 1.97, 2.03 | 1.95, 1.96, 1.95 |
| `mono_l2/200` | 15.89, 15.42, 15.41 | 15.43, 15.36, 15.35 |
| `mono_l2/1000` | 77.19, 75.00, 77.98 | 75.12, 74.92, 74.69 |
| `mono_huber/200` | 16.65, 16.68, 16.62 | 16.53, 16.64, 16.55 |
| `rig_l2/20` | | 1.80, 1.79, 1.86 |
| `rig_l2/200` | | 13.94, 13.99, 13.93 |
| `rig_l2/1000` | | 67.87, 68.06, 67.74 |
| `rig_huber/200` | | 15.69, 16.15, 15.68 |
| `rig_two_camera_l2/200` | | 16.83, 17.18, 16.81 |
| `rig_two_camera_huber/200` | | 19.12, 18.72, 18.70 |

The table above is from the 2026-12-27 run, whose timed closures did not pass their inputs
through `black_box`. Since `9678dd8d` they do, and the bench also prints the fastest of 5 rounds of
200 calls per case next to Criterion's estimate, as `bench_linalg` does. A separate run at
`9678dd8d` (2027-01-01, same machine and flags, three rounds back to back; the timed code is
the same at the PR head, whose later commits change only docs, the printed prefix and an import
path) gave the values below,
each round's Criterion median next to its best-of line. Other jobs kept the machine's load average
at 4 to 5 during the run, so these times are up to 60 % above the table above and vary more
between rounds.

| Case | Criterion median, µs | Best of 5 × 200 calls, µs |
|---|--:|--:|
| `mono_l2/20` | 2.25, 2.29, 2.04 | 2.31, 2.37, 2.09 |
| `mono_l2/200` | 18.06, 17.99, 17.57 | 17.65, 18.77, 17.34 |
| `mono_l2/1000` | 90.07, 82.59, 82.57 | 84.50, 83.62, 90.19 |
| `mono_huber/200` | 19.33, 18.26, 22.10 | 17.29, 18.00, 19.16 |
| `rig_l2/20` | 2.36, 2.21, 1.91 | 2.04, 2.04, 1.85 |
| `rig_l2/200` | 17.28, 17.18, 17.22 | 17.15, 16.15, 17.44 |
| `rig_l2/1000` | 80.14, 79.09, 79.82 | 80.06, 75.98, 87.61 |
| `rig_huber/200` | 16.34, 17.00, 18.47 | 22.94, 16.22, 16.49 |
| `rig_two_camera_l2/200` | 26.79, 21.11, 18.92 | 24.44, 19.40, 18.11 |
| `rig_two_camera_huber/200` | 22.62, 19.61, 23.66 | 21.34, 20.25, 20.49 |

kornia-slam's rig LM core (`rig_pnp.rs` at kornia-slam `71f4e3d`, its `refine` and helpers
ported verbatim into a throwaway bench group; the patch is in #2058) on the same observations
and start, at most 50 iterations. The pose difference is against `refine_rig_pose_lm_analytic`.

| Case | kornia-slam LM, µs | `refine_rig_pose_lm_analytic`, µs | Iterations (kornia / kornia-slam) | Pose difference |
|---|--:|--:|--:|--:|
| `l2/20` | 2.74, 2.75, 2.75 | 1.80 | 3 / 4 | 1.4e-7 rad, 1.2e-7 |
| `l2/200` | 21.88, 21.99, 21.34 | 13.94 | 3 / 4 | 7.1e-8 rad, 4.4e-8 |
| `l2/1000` | 104.38, 107.22, 104.52 | 67.87 | 3 / 4 | 2.4e-8 rad, 2.8e-8 |
| `huber/200` | 23.20, 23.67, 23.10 | 15.69 | 3 / 4 | 5.7e-10 rad, 1.8e-8 |
| `two_camera_l2/200` | 23.99, 24.02, 24.28 | 16.83 | 3 / 4 | 4.4e-8 rad, 3.8e-8 |
| `two_camera_huber/200` | 25.43, 25.47, 25.85 | 18.72 | 3 / 4 | 1.9e-9 rad, 1.8e-8 |

PoseLib 2.0.5 (numpy 2.4.6) on the observations the branch binary wrote: `refine_absolute_pose`
for one camera, `refine_generalized_absolute_pose` for two, with the same loss (`TRIVIAL` for L2,
`HUBER` at 4 px) and PoseLib's default stopping rule. Its time is the median per call from Python
with `timeit`, so it includes the binding call and the array conversion on every call.

| Case | Iterations (kornia / PoseLib) | Rotation, rad | Translation | PoseLib, µs | kornia, µs |
|---|--:|--:|--:|--:|--:|
| `rig_l2/20` | 3 / 3 | 1.4e-7 | 1.2e-7 | 8.09 | 1.80 |
| `rig_l2/200` | 3 / 3 | 7.2e-8 | 4.4e-8 | 44.82 | 13.94 |
| `rig_l2/1000` | 3 / 3 | 2.4e-8 | 2.8e-8 | 203.97 | 67.87 |
| `rig_huber/200` | 3 / 4 | 5.6e-10 | 1.8e-8 | 60.42 | 15.69 |
| `rig_two_camera_l2/200` | 3 / 3 | 4.4e-8 | 3.8e-8 | 43.25 | 16.83 |
| `rig_two_camera_huber/200` | 3 / 4 | 1.9e-9 | 1.8e-8 | 59.59 | 18.72 |

## UP2P against P3P in the PnP RANSAC: 2026-12-23

| Field | Value |
|---|---|
| Commit | main `93359c94` plus this change |
| Machine | AWS m6i.2xlarge, Intel Xeon Platinum 8375C, shared with other builds |
| Rust | 1.100.1, `bench` profile |

```sh
cargo bench -p kornia-3d --bench bench_up2p
```

The bench file describes the 1,000 scenes of each row. The angle is the error of the vertical that
UP2P gets. Each cell is the share of poses found in percent, then the time of one call in µs: the
best of three calls per scene, then averaged (median of three runs, which differ by up to 10 %). The
command also prints the draws and the errors.

| Matches | Noise | Wrong | P3P | UP2P 0° | 0.5° | 1° | 2° | 5° |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 100 | 0.5 px | 30 % | 100.0 (36) | 100.0 (28) | 100.0 (28) | 100.0 (27) | 99.9 (26) | 97.6 (66) |
| 100 | 0.5 px | 50 % | 100.0 (50) | 100.0 (27) | 100.0 (28) | 100.0 (27) | 100.0 (30) | 92.0 (106) |
| 100 | 0.5 px | 80 % | 100.0 (468) | 100.0 (66) | 100.0 (68) | 99.5 (74) | 87.6 (132) | 22.0 (222) |
| 100 | 1 px | 30 % | 100.0 (33) | 100.0 (26) | 100.0 (30) | 100.0 (29) | 99.9 (33) | 93.8 (119) |
| 100 | 1 px | 50 % | 100.0 (55) | 100.0 (27) | 100.0 (28) | 100.0 (29) | 99.7 (44) | 82.2 (164) |
| 100 | 1 px | 80 % | 100.0 (470) | 100.0 (69) | 100.0 (71) | 99.3 (94) | 80.9 (174) | 14.4 (228) |
| 20 | 0.5 px | 30 % | 100.0 (16) | 100.0 (10) | 100.0 (11) | 99.4 (13) | 76.8 (48) | 13.4 (122) |
| 20 | 0.5 px | 50 % | 100.0 (37) | 100.0 (12) | 99.8 (13) | 90.8 (31) | 43.9 (84) | 4.0 (144) |
| 20 | 0.5 px | 80 % | 81.5 (380) | 99.2 (55) | 61.3 (107) | 6.1 (143) | 0.6 (165) | 0.1 (174) |
| 20 | 1 px | 30 % | 100.0 (16) | 100.0 (10) | 99.7 (12) | 97.2 (17) | 65.2 (55) | 7.9 (123) |
| 20 | 1 px | 50 % | 100.0 (38) | 100.0 (13) | 99.4 (15) | 84.9 (36) | 35.8 (89) | 1.8 (143) |
| 20 | 1 px | 80 % | 68.6 (378) | 96.2 (58) | 57.7 (111) | 5.1 (142) | 0.5 (163) | 0.0 (172) |

## EPnP and SQPnP on flat targets: 2026-12-23

EPnP now hands flat points to SQPnP. Same machine, command and scenes as in the section below, with
`RAYON_NUM_THREADS=1` and Rust 1.99.1, on main `2841d4bb` plus this change. `refine_pose_lm` is
also faster than on 2026-12-22.

Failures in 2,000 scenes, in percent (no pose, or a rotation more than 5° off):

| Scene | `sqpnp` | `sqpnp_lm` | `p3p_ransac` | `epnp` | `epnp_lm` |
|---|--:|--:|--:|--:|--:|
| `flat_20pt_6m_1px` | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 |
| `flat_20pt_15m_1px` | 9.3 | 8.8 | 13.2 | 9.3 | 8.8 |
| `flat_20pt_20m_1px` | 16.4 | 15.8 | 26.6 | 16.4 | 15.8 |
| `flat_50pt_20m_1px` | 8.4 | 7.7 | 17.8 | 8.4 | 7.7 |
| `flat_10pt_6m_3px` | 13.8 | 13.4 | 15.9 | 13.8 | 13.4 |
| `cube_20pt_6m_1px` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Time of one call, in µs (criterion's estimate):

| Scene | `sqpnp` | `sqpnp_lm` | `p3p_ransac` | `epnp` | `epnp_lm` |
|---|--:|--:|--:|--:|--:|
| `flat_20pt_6m_1px` | 55.8 | 93.7 | 24.2 | 56.4 | 96.4 |
| `flat_20pt_15m_1px` | 60.6 | 107 | 25.6 | 60.7 | 108 |
| `flat_20pt_20m_1px` | 70.3 | 121 | 26.2 | 70.5 | 121 |
| `flat_50pt_20m_1px` | 84.9 | 201 | 48.0 | 85.8 | 204 |
| `flat_10pt_6m_3px` | 53.7 | 80.1 | 18.7 | 54.0 | 80.4 |
| `cube_20pt_6m_1px` | 33.4 | 72.7 | 22.7 | 32.1 | 75.9 |

On flat points `solve_pnp` with EPnP takes 2.2 to 3.7 times as long as before (0.3 px noise, best of
45 passes over 200 scenes, in µs):

| Points | 4 | 20 | 200 | 1000 | 5000 |
|---|--:|--:|--:|--:|--:|
| main | 25.9 | 28.7 | 55.4 | 175 | 779 |
| this change | 67.4 | 63.4 | 166 | 622 | 2917 |

## SQPnP on flat targets: 2026-12-22

| Field | Value |
|---|---|
| Commit | `ca770ecc` |
| Machine | NVIDIA Jetson Orin Nano, 6 × Cortex-A78AE, power mode MAXN_SUPER |
| Rust | 1.99.1, `bench` profile |

```sh
cargo bench -p kornia-3d --bench bench_sqpnp -- --warm-up-time 1 --measurement-time 3
```

The names give the shape, the number of points, the distance and the pixel noise. The bench file
describes the scenes. `p3p_ransac` uses a threshold of three standard deviations of the noise.

Failures in 2,000 scenes, in percent (no pose, or a rotation more than 5° off):

| Scene | `sqpnp` | `sqpnp_lm` | `p3p_ransac` | `epnp` | `epnp_lm` |
|---|--:|--:|--:|--:|--:|
| `flat_20pt_6m_1px` | 0.0 | 0.0 | 0.1 | 99.0 | 54.2 |
| `flat_20pt_15m_1px` | 9.3 | 9.3 | 13.2 | 99.2 | 65.0 |
| `flat_20pt_20m_1px` | 16.4 | 16.2 | 26.6 | 99.1 | 68.5 |
| `flat_50pt_20m_1px` | 8.4 | 8.3 | 17.8 | 98.8 | 69.5 |
| `flat_10pt_6m_3px` | 13.8 | 13.6 | 15.9 | 98.2 | 57.6 |
| `cube_20pt_6m_1px` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Time of one call, in µs (criterion's estimate):

| Scene | `sqpnp` | `sqpnp_lm` | `p3p_ransac` | `epnp` | `epnp_lm` |
|---|--:|--:|--:|--:|--:|
| `flat_20pt_6m_1px` | 55.9 | 879 | 24.1 | 23.3 | 867 |
| `flat_20pt_15m_1px` | 60.3 | 844 | 25.6 | 23.0 | 962 |
| `flat_20pt_20m_1px` | 70.2 | 862 | 26.2 | 23.0 | 1026 |
| `flat_50pt_20m_1px` | 85.3 | 2201 | 47.9 | 27.3 | 1685 |
| `flat_10pt_6m_3px` | 53.7 | 556 | 18.8 | 21.8 | 423 |
| `cube_20pt_6m_1px` | 33.5 | 987 | 22.7 | 32.0 | 1090 |
