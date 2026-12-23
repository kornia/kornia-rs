# kornia-3d benchmarks

Add a dated section when you measure again after a change or on another machine.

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
