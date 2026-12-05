"""Mesh accuracy and completeness against a Replica ground-truth mesh (NICE-SLAM style).

Prints one JSON line on stdout (logs on stderr). Exit 0 on success or on an
empty prediction (0 vertices, 0 triangles: null metrics); exit 2 on an input
error (the JSON line then carries "error").

N points are sampled uniformly by area on the prediction and on the GT (numpy
RNG, distinct fixed seeds). Reported in cm:
  accuracy_cm          mean distance pred sample -> nearest GT sample
  completeness_cm      mean distance GT sample -> nearest pred sample
  completion_ratio_pct % GT samples within --thresh-cm of the prediction
  precision_pct        % pred samples within --thresh-cm of the GT
  f_score_pct          harmonic mean of the two
  *_surf_*             the same with point-to-surface distances (Open3D
                       RaycastingScene), free of the sample-spacing floor

Both meshes must be in the traj.txt world frame (no alignment is done).
--cull-to-frustum keeps only GT samples seen by at least one integrated frame:
camera z in [0.1, 7) m, inside the 1200x680 image, and not behind the sensor
depth by more than 5 cm. traj.txt poses are camera-to-world with OpenCV axes.
The GT mask is cached under --cache-dir.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

# Replica: 1200x680, fx=fy=600, published cx=599.5, cy=339.5 (pixel centres at
# half-integers); with rint (centres at integers) that is 599.0, 339.0, as in
# examples/tsdf_replica. Depth scale 6553.5.
INTR = dict(w=1200, h=680, fx=600.0, fy=600.0, cx=599.0, cy=339.0, depth_scale=6553.5)
SEED_PRED, SEED_GT = 0, 1
CULL_DMIN, CULL_DMAX, CULL_MARGIN = 0.1, 7.0, 0.05
DEFAULT_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "kornia-tsdf-score")

_PLY_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
          "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fan(rows):
    """Polygons (1-D index arrays) -> (triangles (m, 3), polygons with more than 3 vertices)."""
    tri, split = [], 0
    for r in rows:
        split += int(len(r) > 3)
        tri.extend((r[0], r[i], r[i + 1]) for i in range(1, len(r) - 1))
    return np.array(tri, dtype=np.int64).reshape(-1, 3), split


def read_ply(path):
    """Own PLY reader: Open3D silently keeps only the triangles of a mesh with quads, and the
    Replica GT meshes are all quads. ascii and binary, vertex then face element, polygons
    fan-triangulated. Returns (V (n, 3) float64, T (m, 3) int64, polygons split)."""
    with open(path, "rb") as f:
        buf = f.read()
    e = buf.index(b"\n", buf.index(b"end_header")) + 1
    hdr = buf[:e].decode("latin-1").splitlines()
    fmt = next((line.split()[1] for line in hdr if line.startswith("format ")), None)
    if fmt is None:
        raise ValueError(f"{path}: PLY header has no format line")
    elems = []
    for line in hdr:
        w = line.split()
        if w and w[0] == "element":
            elems.append(dict(name=w[1], n=int(w[2]), props=[]))
        elif w and w[0] == "property":
            elems[-1]["props"].append(w[1:])
    if not elems or elems[0]["name"] != "vertex":
        raise ValueError("PLY: first element must be 'vertex'")
    end = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt)
    is_ascii = fmt == "ascii"
    if not is_ascii and end is None:
        raise ValueError(f"PLY format {fmt} unsupported")
    off, li = e, 0
    lines = buf[e:].split(b"\n") if is_ascii else None
    V, T, split = None, np.zeros((0, 3), np.int64), 0
    for el in elems:
        n, props = el["n"], el["props"]
        if el["name"] == "vertex":
            if any(p[0] == "list" for p in props):
                raise ValueError("PLY: list property in vertex element unsupported")
            if is_ascii and n == 0:
                V = np.zeros((0, 3))
            elif is_ascii:
                a = np.array(b" ".join(lines[li:li + n]).split(), dtype=np.float64).reshape(n, -1)
                li += n
                cols = [p[1] for p in props]
                V = a[:, [cols.index("x"), cols.index("y"), cols.index("z")]]
            else:
                dt = np.dtype([(p[1], end + _PLY_T[p[0]]) for p in props])
                a = np.frombuffer(buf, dtype=dt, count=n, offset=off)
                off += n * dt.itemsize
                V = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
        elif el["name"] == "face":
            if len(props) != 1 or props[0][0] != "list":
                raise ValueError("PLY: face element must be a single list property")
            _, ct, it, _ = props[0]
            if is_ascii:
                rows = [np.array(line.split(), dtype=np.int64)[1:] for line in lines[li:li + n]]
                T, split = _fan(rows)
            elif n:
                cdt, idt = np.dtype(end + _PLY_T[ct]), np.dtype(end + _PLY_T[it])
                raw = np.frombuffer(buf, dtype=np.uint8, offset=off)
                k = int(np.frombuffer(raw[:cdt.itemsize], dtype=cdt)[0])
                rec = cdt.itemsize + k * idt.itemsize
                fast = rec * n <= len(raw)
                if fast:
                    m = raw[:rec * n].reshape(n, rec)
                    cnt = np.frombuffer(np.ascontiguousarray(m[:, :cdt.itemsize]).tobytes(), dtype=cdt)
                    fast = bool((cnt == k).all())
                if fast:  # one polygon size: vectorised
                    F = np.frombuffer(np.ascontiguousarray(m[:, cdt.itemsize:]).tobytes(),
                                      dtype=idt).reshape(n, k).astype(np.int64)
                    T = (np.concatenate([F[:, [0, i, i + 1]] for i in range(1, k - 1)])
                         if k >= 3 else np.zeros((0, 3), np.int64))
                    split = n if k > 3 else 0
                else:  # mixed polygon sizes: walk
                    rows, p = [], off
                    for _ in range(n):
                        c = int(np.frombuffer(buf, dtype=cdt, count=1, offset=p)[0])
                        p += cdt.itemsize
                        rows.append(np.frombuffer(buf, dtype=idt, count=c, offset=p).astype(np.int64))
                        p += c * idt.itemsize
                    T, split = _fan(rows)
        else:
            break
    if T.size and (T.min() < 0 or T.max() >= len(V)):
        raise ValueError("PLY: face index out of range")
    return V, T, split


def load_mesh(path):
    """-> (legacy Open3D mesh, V, T, polygons split)."""
    import open3d as o3d
    v, t, split = read_ply(path)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(t.astype(np.int32)))
    return m, v, t, split


def sample_surface(v, t, n, seed):
    """n points uniform by area; deterministic in seed. -> (points, total area) or (None, 0)."""
    tri = v[t]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tot = area.sum()
    if not np.isfinite(tot) or tot <= 0:
        return None, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(t), size=n, p=area / tot)
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    a, b, c = 1 - r1, r1 * (1 - r2), r1 * r2
    p = a[:, None] * tri[idx, 0] + b[:, None] * tri[idx, 1] + c[:, None] * tri[idx, 2]
    return p, float(tot)


def parse_frames(spec, n_total):
    s = [int(x) if x else None for x in (spec.split(":") + ["", ""])[:3]]
    return list(range(n_total))[slice(*s)]


def depth_path(depth_dir, fi):
    return os.path.join(depth_dir, f"depth{fi:06d}.png")


def depth_stamps(depth_dir, frame_ids):
    """(size, mtime) of each selected depth image, so the mask cache sees changed depth."""
    stats = (os.stat(depth_path(depth_dir, fi)) for fi in frame_ids)
    return [(st.st_size, st.st_mtime_ns) for st in stats]


def visible_mask(points, traj, frame_ids, depth_dir):
    """A point is seen if in at least one frame its camera z is in [CULL_DMIN, CULL_DMAX), it
    projects inside the image, the sensor depth there is valid and z <= depth + CULL_MARGIN."""
    import open3d as o3d
    seen = np.zeros(len(points), bool)
    w, h = INTR["w"], INTR["h"]
    for k, fi in enumerate(frame_ids):
        R, t = traj[fi][:3, :3], traj[fi][:3, 3]
        pc = (points - t) @ R  # R^T (p - t)
        z = pc[:, 2]
        idx = np.nonzero((z >= CULL_DMIN) & (z < CULL_DMAX))[0]
        if idx.size == 0:
            continue
        zz = z[idx]
        u = np.rint(INTR["fx"] * pc[idx, 0] / zz + INTR["cx"]).astype(np.int64)
        vv = np.rint(INTR["fy"] * pc[idx, 1] / zz + INTR["cy"]).astype(np.int64)
        inb = (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
        idx, zz, u, vv = idx[inb], zz[inb], u[inb], vv[inb]
        if idx.size == 0:
            continue
        img = o3d.io.read_image(depth_path(depth_dir, fi))
        dp = np.asarray(img).astype(np.float64)[vv, u] / INTR["depth_scale"]
        seen[idx[(dp > 0) & (dp < CULL_DMAX) & (zz <= dp + CULL_MARGIN)]] = True
        if (k + 1) % 250 == 0:
            log(f"  visibility {k + 1}/{len(frame_ids)} seen={seen.mean() * 100:.1f}%")
    return seen


def nn_dist(src, dst, workers):
    from scipy.spatial import cKDTree
    return cKDTree(dst).query(src, workers=workers)[0]


def surf_dist(mesh_legacy, pts):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy))
    return sc.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy().astype(np.float64)


def mean_and_ratio(d, thr):
    return float(d.mean()), float((d < thr).mean() * 100.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh", help="predicted mesh (PLY), traj.txt world frame")
    ap.add_argument("--gt", required=True, help="ground-truth mesh (PLY), e.g. Replica/room0_mesh.ply")
    ap.add_argument("-n", "--num-points", type=int, default=200000)
    ap.add_argument("--thresh-cm", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=3, help="KD-tree threads")
    ap.add_argument("--cull-to-frustum", action="store_true",
                    help="drop GT samples no integrated frame saw (needs --traj)")
    ap.add_argument("--traj", help="scene traj.txt; depth is read from results/ next to it")
    ap.add_argument("--frames", default="0:2000:1", help="python slice START:STOP:STEP of the integrated frames")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE, help="GT visibility mask cache")
    a = ap.parse_args(argv)

    import open3d as o3d
    t0 = time.time()
    out = dict(mesh=os.path.abspath(a.mesh), gt=os.path.abspath(a.gt), n_points=a.num_points,
               seed_pred=SEED_PRED, seed_gt=SEED_GT, thresh_cm=a.thresh_cm, open3d=o3d.__version__,
               cull_to_frustum=bool(a.cull_to_frustum))

    def fail(msg):
        out["error"] = msg
        print(json.dumps(out))
        sys.exit(2)

    for p in (a.mesh, a.gt):
        if not os.path.isfile(p):
            fail(f"file not found: {p}")
    try:
        gm, gv, gt, gsplit = load_mesh(a.gt)
    except (OSError, ValueError) as ex:
        fail(f"cannot read GT: {ex!r}")
    if len(gt) == 0:
        fail("GT has no triangles")
    try:
        pm, pv, pt, psplit = load_mesh(a.mesh)
    except (OSError, ValueError) as ex:
        fail(f"cannot read pred mesh: {ex!r}")
    out.update(pred_vertices=len(pv), pred_triangles=len(pt), gt_vertices=len(gv), gt_triangles=len(gt),
               gt_polygons_split=gsplit, pred_polygons_split=psplit)
    if len(pt) == 0 and len(pv) > 0:
        fail("pred has vertices but no triangles: not a mesh")
    if len(pt) == 0:
        out.update(empty=True, accuracy_cm=None, completeness_cm=None, completion_ratio_pct=None,
                   precision_pct=None, f_score_pct=None, accuracy_surf_cm=None, completeness_surf_cm=None,
                   completion_ratio_surf_pct=None, precision_surf_pct=None, wall_s=round(time.time() - t0, 2))
        print(json.dumps(out))
        return 0
    out["empty"] = False

    thr = a.thresh_cm / 100.0
    pp, parea = sample_surface(pv, pt, a.num_points, SEED_PRED)
    if pp is None:
        fail("pred has zero total triangle area")
    gp, garea = sample_surface(gv, gt, a.num_points, SEED_GT)
    if gp is None:
        fail("GT has zero total triangle area")
    out.update(pred_area_m2=round(parea, 4), gt_area_m2=round(garea, 4), gt_points_total=len(gp))

    if a.cull_to_frustum:
        if not a.traj:
            fail("--cull-to-frustum needs --traj")
        depth_dir = os.path.join(os.path.dirname(os.path.abspath(a.traj)), "results")
        try:
            traj = np.loadtxt(a.traj).reshape(-1, 4, 4)
            fids = parse_frames(a.frames, len(traj))
            stamps = depth_stamps(depth_dir, fids)
        except (OSError, ValueError) as ex:
            fail(f"cannot read the culling inputs: {ex!r}")
        if not fids:
            fail("--frames selects no frames")
        out["cull"] = dict(frames=a.frames, n_frames=len(fids), dmin=CULL_DMIN, dmax=CULL_DMAX,
                           margin_m=CULL_MARGIN, traj=os.path.abspath(a.traj))
        key = hashlib.sha256(json.dumps([sha256_file(a.gt), a.frames, SEED_GT, a.num_points, CULL_DMIN, CULL_DMAX,
                                         CULL_MARGIN, sorted(INTR.items()), sha256_file(a.traj), stamps]).encode())
        os.makedirs(a.cache_dir, exist_ok=True)
        cp = os.path.join(a.cache_dir, f"gtmask_{os.path.basename(a.gt)}_{key.hexdigest()[:16]}.npz")
        if os.path.isfile(cp):
            gmask = np.load(cp)["mask"]
            out["gt_mask_cache"] = "hit"
        else:
            log("computing GT visibility mask ...")
            gmask = visible_mask(gp, traj, fids, depth_dir)
            np.savez_compressed(cp, mask=gmask)
            out["gt_mask_cache"] = "miss"
        gp = gp[gmask]
        if len(gp) == 0:
            fail("GT cull removed every point")
    out.update(gt_points_kept=len(gp), gt_kept_frac=round(len(gp) / out["gt_points_total"], 4))

    d_pg = nn_dist(pp, gp, a.workers)  # accuracy direction
    d_gp = nn_dist(gp, pp, a.workers)  # completeness direction
    acc, prec = mean_and_ratio(d_pg, thr)
    comp, cr = mean_and_ratio(d_gp, thr)
    out.update(accuracy_cm=round(acc * 100, 4), completeness_cm=round(comp * 100, 4),
               completion_ratio_pct=round(cr, 3), precision_pct=round(prec, 3),
               f_score_pct=round(2 * cr * prec / (cr + prec), 3) if cr + prec > 0 else 0.0)
    sa, sp = mean_and_ratio(surf_dist(gm, pp), thr)  # pred sample -> GT surface
    sc, scr = mean_and_ratio(surf_dist(pm, gp), thr)  # GT sample -> pred surface
    out.update(accuracy_surf_cm=round(sa * 100, 4), completeness_surf_cm=round(sc * 100, 4),
               completion_ratio_surf_pct=round(scr, 3), precision_surf_pct=round(sp, 3),
               accuracy_median_cm=round(float(np.median(d_pg)) * 100, 4),
               completeness_median_cm=round(float(np.median(d_gp)) * 100, 4),
               wall_s=round(time.time() - t0, 2))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
