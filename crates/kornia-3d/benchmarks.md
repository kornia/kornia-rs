# kornia-3d benchmarks

Add a dated section when you measure again after a change or on another machine.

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
| `flat_20pt_6m_1px` | 55.8 | 94.7 | 24.1 | 56.8 | 95.6 |
| `flat_20pt_15m_1px` | 60.4 | 107 | 25.6 | 61.1 | 109 |
| `flat_20pt_20m_1px` | 70.1 | 121 | 26.2 | 71.0 | 121 |
| `flat_50pt_20m_1px` | 85.2 | 205 | 47.8 | 86.5 | 207 |
| `flat_10pt_6m_3px` | 53.6 | 80.1 | 18.8 | 54.3 | 80.9 |
| `cube_20pt_6m_1px` | 33.5 | 71.7 | 22.6 | 32.0 | 76.6 |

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
