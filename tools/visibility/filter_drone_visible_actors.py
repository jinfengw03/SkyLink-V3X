#!/usr/bin/env python3
"""
Post-collection visibility filter for the drone.

For each timestamp_* in a run folder:
- Load drone LiDAR, build an occupancy grid in the drone local frame, and compute a simple LOS visibility mask.
- Load timestamp-level objects.pkl and annotate each actor with a boolean flag `visible_to_drone` based on LOS.
- Save an augmented pickle `objects_with_visibility.pkl` in the same timestamp folder.

Only the drone is considered as the observer. If LiDAR or odometry is missing, the timestamp is skipped.

Conventions
- Drone frame: +X forward, +Y right, +Z up (same as SensorTransformer).
- Poses use [x, y, z, roll, yaw, pitch] order when passed to SensorTransformer.
- Grid is centered at the drone with configurable size/resolution; visibility computed via los_visibility_from_occupancy.
"""
import argparse
import importlib.util
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

# Load the local lidar_visibility (sibling file) explicitly to avoid picking up any installed package copy.
_THIS_DIR = Path(__file__).resolve().parent
_LIDAR_VIS_PATH = _THIS_DIR / "lidar_visibility.py"
spec = importlib.util.spec_from_file_location("local_lidar_visibility", _LIDAR_VIS_PATH)
lidar_vis = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(lidar_vis)
BEVGrid = lidar_vis.BEVGrid
build_occupancy_from_lidar = lidar_vis.build_occupancy_from_lidar
los_visibility_from_occupancy = lidar_vis.los_visibility_from_occupancy

# Ensure repo root is on path for SensorTransformer import
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skylink_v2x.core.autonomy_stack.perception.sensor_transformer import SensorTransformer


DEFAULT_BEV_RES = 0.5
DEFAULT_BEV_SIZE = (512, 512)  # (H, W)
DEFAULT_MAX_RANGE = 120.0
DEFAULT_Z_THRESH = 0.5
# By default, ignore blockers that sit well below the drone. Use None to include all points.
DEFAULT_MIN_BLOCKER_Z_LOCAL = -2.0


def load_metadata(meta_pkl_path):
    with open(meta_pkl_path, "rb") as f:
        return pickle.load(f)


def estimate_ground_z_from_lidar(points_world: np.ndarray, percentile: float = 5.0) -> float:
    if points_world.shape[0] == 0:
        return 0.0
    zs = points_world[:, 2]
    try:
        return float(np.percentile(zs, percentile))
    except Exception:
        return float(zs.min())


def transform_points(points_xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    if points_xyz.shape[0] == 0:
        return points_xyz
    pts_h = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1), dtype=np.float32)])
    out = (T @ pts_h.T).T[:, :3]
    return out


def actor_visible_los(actor_xy_local: np.ndarray, vis_bev: np.ndarray, grid: BEVGrid) -> bool:
    r, c = grid.world_to_grid(np.array([actor_xy_local[0]]), np.array([actor_xy_local[1]]))
    r, c = int(r[0]), int(c[0])
    H, W = vis_bev.shape
    if r < 0 or r >= H or c < 0 or c >= W:
        return False
    return bool(vis_bev[r, c] > 0)


def process_timestamp(ts_path: str, cfg: dict) -> None:
    """
    Process one timestamp folder.
    Writes objects_with_visibility.pkl alongside objects.pkl.
    """
    agent_dirs = [d for d in os.listdir(ts_path) if d.startswith("agent_")]
    drone_agent = None
    for ad in agent_dirs:
        meta = os.path.join(ts_path, ad, "metadata.pkl")
        if not os.path.exists(meta):
            continue
        data = load_metadata(meta)
        if data.get("agent_type", "") == "drone":
            drone_agent = ad
            break
    if drone_agent is None:
        print(f"[Filter] Skip {ts_path}: no drone agent found")
        return

    drone_path = os.path.join(ts_path, drone_agent)
    meta_path = os.path.join(drone_path, "metadata.pkl")
    if not os.path.exists(meta_path):
        print(f"[Filter] Skip {ts_path}: drone metadata missing")
        return
    meta = load_metadata(meta_path)

    # LiDAR cloud
    pcd_path = os.path.join(drone_path, "lidar.pcd")
    if not os.path.exists(pcd_path):
        print(f"[Filter] Skip {ts_path}: drone lidar.pcd missing")
        return
    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points).astype(np.float32)

    # Drone pose (world)
    odom = meta.get("odometry", {})
    drone_world_cords = odom.get("ego_pos", None)
    if drone_world_cords is None or len(drone_world_cords) < 6:
        print(f"[Filter] Skip {ts_path}: drone odometry missing")
        return
    T_drone_world = SensorTransformer.cords_to_transform_matrix(drone_world_cords)
    T_world_to_drone = np.linalg.inv(T_drone_world)

    # LiDAR relative pose (w.r.t. drone)
    lidar_meta = meta.get("lidar", {})
    lidar_cords = lidar_meta.get("lidar_pose", None)
    if lidar_cords is None or len(lidar_cords) < 6:
        # assume lidar is at drone origin if missing
        lidar_cords = [0, 0, 0, 0, 0, 0]
    T_lidar_rel = SensorTransformer.cords_to_transform_matrix(lidar_cords)
    T_lidar_world = T_drone_world @ T_lidar_rel

    # LiDAR points to world
    points_world = transform_points(points, T_lidar_world)
    # LiDAR points to drone local
    points_local = transform_points(points_world, T_world_to_drone)

    # Ground estimation
    ground_z_world = cfg.get("ground_z", None)
    if ground_z_world is None:
        if cfg.get("estimate_ground_z", True):
            # Estimate directly in the drone-local frame to avoid errors when the drone is off-origin.
            ground_z_local = estimate_ground_z_from_lidar(points_local)
        else:
            ground_z_local = 0.0
    else:
        # Transform provided world ground height into the drone frame at the drone's XY.
        ground_pt_world = np.array([drone_world_cords[0], drone_world_cords[1], ground_z_world, 1.0], dtype=np.float32)
        ground_z_local = float((T_world_to_drone @ ground_pt_world)[2])

    # Build BEV grid in drone local frame
    res = float(cfg.get("bev_resolution", DEFAULT_BEV_RES))
    size = tuple(cfg.get("bev_size", DEFAULT_BEV_SIZE))
    origin_xy = (-size[1]*res/2.0, -size[0]*res/2.0)
    grid = BEVGrid(origin_xy, size, res)

    # Occupancy and LOS visibility (drone at (0,0))
    # Optionally drop points far below the drone so ground-level vehicles do not block LOS from an aerial viewpoint.
    min_blocker_z_local = cfg.get("min_blocker_z_local", DEFAULT_MIN_BLOCKER_Z_LOCAL)
    if min_blocker_z_local is not None:
        points_for_occ = points_local[points_local[:, 2] >= float(min_blocker_z_local)]
    else:
        points_for_occ = points_local

    occ = build_occupancy_from_lidar(
        points_for_occ,
        grid,
        z_thresh=float(cfg.get("z_thresh", DEFAULT_Z_THRESH)),
        ground_z=ground_z_local,
        ego_xy=(0.0, 0.0),
        clear_radius=cfg.get("ego_clear_radius", None),
        clear_polygons_world=None,
        clear_margin_m=cfg.get("ego_clear_margin", None),
    )
    vis_bev, _, _ = los_visibility_from_occupancy(
        grid,
        occ,
        ego_xy=(0.0, 0.0),
        max_range=float(cfg.get("max_range", DEFAULT_MAX_RANGE)),
        step=res,
        vehicle_label_map=None,
        include_first_vehicle_blocker=False,
        blocker_min_hits=0,
    )

    debug_stats = bool(cfg.get("debug_stats", False))
    actor_total = 0
    actor_visible = 0
    actor_oob = 0

    # Load objects and annotate visibility
    obj_pkl = os.path.join(ts_path, "objects.pkl")
    if not os.path.exists(obj_pkl):
        print(f"[Filter] Skip {ts_path}: objects.pkl missing")
        return
    with open(obj_pkl, "rb") as f:
        objects = pickle.load(f)
    if not isinstance(objects, dict):
        print(f"[Filter] Skip {ts_path}: objects.pkl not a dict")
        return

    annotated = {}
    for k, entry in objects.items():
        if not isinstance(entry, dict):
            annotated[k] = entry
            continue
        loc = entry.get("location", None)
        visible = False
        actor_total += 1
        if loc is not None and len(loc) >= 2:
            # transform actor position to drone local
            try:
                actor_world = np.array([loc[0], loc[1], loc[2] if len(loc) > 2 else 0.0, 1.0], dtype=np.float32)
                actor_local = (T_world_to_drone @ actor_world)[:3]
                in_grid = grid.world_to_grid(np.array([actor_local[0]]), np.array([actor_local[1]]))
                rr, cc = int(in_grid[0][0]), int(in_grid[1][0])
                in_bounds = (0 <= rr < grid.size[0]) and (0 <= cc < grid.size[1])
                if not in_bounds:
                    actor_oob += 1
                visible = actor_visible_los(actor_local[:2], vis_bev, grid)
                if visible:
                    actor_visible += 1
            except Exception:
                visible = False
        new_entry = dict(entry)
        new_entry["visible_to_drone"] = bool(visible)
        annotated[k] = new_entry

    if debug_stats:
        vis_count = int(np.count_nonzero(vis_bev))
        occ_count = int(np.count_nonzero(occ))
        max_range = float(cfg.get("max_range", DEFAULT_MAX_RANGE))
        print(
            f"[Filter][Debug] {ts_path}: res={res}, size={size}, max_range={max_range}, ground_z_local={ground_z_local:.3f}, "
            f"min_blocker_z_local={min_blocker_z_local}, occ_cells={occ_count}, vis_cells={vis_count}, "
            f"actors={actor_total}, visible={actor_visible}, out_of_bounds={actor_oob}"
        )

    out_path = os.path.join(ts_path, "objects_with_visibility.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(annotated, f)
    print(f"[Filter] {ts_path}: wrote {out_path}, {len(annotated)} actors annotated")


def iter_timestamp_dirs(root: str):
    """Yield absolute paths to all timestamp_* folders under root.

    Supports two layouts:
    - legacy: root contains timestamp_* directly (single run)
    - multi-run: root contains run_*/.../timestamp_* (top-level run folder)
    """
    for dirpath, dirnames, _ in os.walk(root):
        ts_dirs = [d for d in dirnames if d.startswith("timestamp_")]
        if ts_dirs:
            for ts in sorted(ts_dirs):
                yield os.path.join(dirpath, ts)
            # prevent descending into timestamp_* folders themselves
            dirnames[:] = [d for d in dirnames if not d.startswith("timestamp_")]


def run(run_folder: str, cfg: dict):
    only_ts = cfg.get("only_timestamp", None)
    for ts_path in iter_timestamp_dirs(run_folder):
        ts_name = os.path.basename(ts_path)
        if only_ts is not None and ts_name != only_ts:
            continue
        process_timestamp(ts_path, cfg)


def parse_args():
    ap = argparse.ArgumentParser(description="Annotate per-actor visibility to drone using LiDAR LOS")
    ap.add_argument("--run-folder", required=True, help="Path to a run folder (contains timestamp_* subfolders)")
    ap.add_argument("--bev-resolution", type=float, default=DEFAULT_BEV_RES)
    ap.add_argument("--bev-size", type=int, nargs=2, default=list(DEFAULT_BEV_SIZE), help="H W of BEV grid")
    ap.add_argument("--max-range", type=float, default=DEFAULT_MAX_RANGE)
    ap.add_argument("--z-thresh", type=float, default=DEFAULT_Z_THRESH)
    ap.add_argument(
        "--min-blocker-z",
        type=str,
        default=str(DEFAULT_MIN_BLOCKER_Z_LOCAL),
        help="Minimum local Z (meters) to keep a point as a blocker; use 'none' to disable filtering",
    )
    ap.add_argument("--ego-clear-radius", type=float, default=2.0)
    ap.add_argument("--ego-clear-margin", type=float, default=None)
    ap.add_argument("--no-estimate-ground-z", action="store_true")
    ap.add_argument("--only-timestamp", type=str, default=None, help="Process only one timestamp (e.g., timestamp_000010)")
    ap.add_argument("--ground-z", type=float, default=None, help="If set, use this ground Z in world frame instead of estimating")
    ap.add_argument("--debug-stats", action="store_true", help="Print per-timestamp occupancy/visibility stats for debugging")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = {
        "bev_resolution": args.bev_resolution,
        "bev_size": args.bev_size,
        "max_range": args.max_range,
        "z_thresh": args.z_thresh,
    "min_blocker_z_local": None if str(args.min_blocker_z).lower() == "none" else float(args.min_blocker_z),
    "ego_clear_radius": args.ego_clear_radius,
        "ego_clear_margin": args.ego_clear_margin,
        "estimate_ground_z": not args.no_estimate_ground_z,
        "only_timestamp": args.only_timestamp,
        "ground_z": args.ground_z,
        "debug_stats": args.debug_stats,
    }
    run(args.run_folder, cfg)


if __name__ == "__main__":
    main()
