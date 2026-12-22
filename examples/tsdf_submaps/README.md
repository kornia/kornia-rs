# TSDF submaps: two agents, one office

Two agents map one office into TSDF submaps (`SubmapTsdf`) and the result
is written to a Rerun `.rrd` file. Each agent spawns a new submap after
1.25 m of travel or a 90 degree turn.

With `--drift`, agent B reports poses with a synthetic odometry drift; at
the end each of its submaps is moved back with the drift known at its spawn
(`SubmapTsdf::set_submap_poses`), a stand-in for a loop closure.

## Dataset

The CP-SLAM two-agent Replica sequences: download `Office-0.zip` from
<https://huggingface.co/datasets/wssy37/CP-SLAM_dataset> and unzip it.
Each of `office_0_part1` and `office_0_part2` holds `traj.txt` (one
row-major 4x4 camera-to-world pose per line, both in the same world frame)
and `results/depthNNNNNN.png` / `results/frameNNNNNN.jpg`.

## Run

```bash
cargo run --release -p tsdf_submaps -- \
    --agent-a office_0_part1 --agent-b office_0_part2 --drift 0.3
```

It prints the submaps each agent spawned and the integrate time per batch
(median and p95, numpy-style linear interpolation).

## View

```bash
rerun tsdf_submaps.rrd   # or drag the file into https://app.rerun.io
```

Agent B's mesh before the correction is `world/mesh_drifted/agent_b`; the
final meshes are `world/mesh/<agent>`.
