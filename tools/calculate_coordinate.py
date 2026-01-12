#!/usr/bin/env python3
"""
Back-project a pixel from a saved dataset image to a 3D world coordinate on the ground plane.

Defaults:
- Image: the drone's front-tilted RGB (`drone_cam_front_tilted.png`).
- Pixel: the top-middle pixel of the image.
- Ground plane: z = 0 in world coordinates.

The script reads camera intrinsics/extrinsics from `metadata.pkl` inside a timestamp folder.
Extrinsics stored in metadata are LiDAR-to-camera transforms; we recover the camera pose in
world coordinates using the saved LiDAR pose.
"""

import argparse
import os
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def cords_to_transform_matrix(cords):
	"""Convert [x, y, z, roll, yaw, pitch] to a 4x4 homogeneous transform.

	This mirrors `SensorTransformer.cords_to_transform_matrix` used during data collection
	so results stay consistent with the saved metadata.
	"""

	x, y, z, roll, yaw, pitch = cords

	cy = np.cos(np.deg2rad(yaw))
	sy = np.sin(np.deg2rad(yaw))
	cr = np.cos(np.deg2rad(roll))
	sr = np.sin(np.deg2rad(roll))
	cp = np.cos(np.deg2rad(pitch))
	sp = np.sin(np.deg2rad(pitch))

	T = np.eye(4)
	T[0, 3] = x
	T[1, 3] = y
	T[2, 3] = z

	T[0, 0] = cp * cy
	T[0, 1] = cy * sp * sr - sy * cr
	T[0, 2] = -cy * sp * cr - sy * sr
	T[1, 0] = sy * cp
	T[1, 1] = sy * sp * sr + cy * cr
	T[1, 2] = -sy * sp * cr + cy * sr
	T[2, 0] = sp
	T[2, 1] = -cp * sr
	T[2, 2] = cp * cr

	return T


def load_metadata(meta_path: Path):
	with open(meta_path, "rb") as f:
		return pickle.load(f)


def find_default_agent(ts_path: Path) -> Optional[str]:
	"""Pick an agent folder. Prefer the drone, otherwise the first agent_* found."""

	agent_dirs = sorted([d for d in ts_path.iterdir() if d.is_dir() and d.name.startswith("agent_")])
	for agent_dir in agent_dirs:
		meta_path = agent_dir / "metadata.pkl"
		if not meta_path.exists():
			continue
		meta = load_metadata(meta_path)
		if meta.get("agent_type") == "drone":
			return agent_dir.name
	return agent_dirs[0].name if agent_dirs else None


def get_image_size(image_path: Path, intrinsic: np.ndarray) -> Tuple[int, int]:
	"""Return (width, height) using the image if present, else infer from intrinsics."""

	if image_path.exists():
		with Image.open(image_path) as im:
			return im.size  # (width, height)
	# Fallback from intrinsics (cx, cy assumed at width/2, height/2)
	cx, cy = intrinsic[0, 2], intrinsic[1, 2]
	width = int(round(cx * 2))
	height = int(round(cy * 2))
	return width, height


def backproject_to_ground(
	K: np.ndarray,
	T_lidar_world: np.ndarray,
	T_lidar_to_cam: np.ndarray,
	pixel: Tuple[float, float],
	ground_z: float = 0.0,
):
	"""Back-project a pixel to the ground plane (world z = ground_z).

	Args:
		K: 3x3 intrinsic matrix.
		T_lidar_world: 4x4 transform from LiDAR frame to world.
		T_lidar_to_cam: 4x4 transform from LiDAR frame to camera frame (stored in metadata as extrinsic).
		pixel: (u, v) pixel coordinates.
		ground_z: target plane height in world coordinates.

	Returns:
		world_point (x, y, z) on the ground plane.
	"""

	# Camera pose in world: T_cam_world = T_lidar_world @ inv(T_lidar_to_cam)
	T_cam_world = T_lidar_world @ np.linalg.inv(T_lidar_to_cam)
	R_cam_world = T_cam_world[:3, :3]
	cam_pos_world = T_cam_world[:3, 3]

	# Ray in camera frame. Camera convention matches SensorTransformer: X=forward, Y=right, Z=up.
	# Projection model used during data collection: u = fx * (Y / X) + cx, v = fy * (-Z / X) + cy.
	fx, fy = K[0, 0], K[1, 1]
	cx, cy = K[0, 2], K[1, 2]
	u, v = float(pixel[0]), float(pixel[1])
	ray_cam = np.array([1.0, (u - cx) / fx, -(v - cy) / fy], dtype=np.float64)

	# Ray in world frame
	ray_world = R_cam_world @ ray_cam
	ray_world = ray_world / np.linalg.norm(ray_world)

	if abs(ray_world[2]) < 1e-6:
		raise ValueError("Ray is parallel to ground plane; no intersection.")

	t = (ground_z - cam_pos_world[2]) / ray_world[2]
	if t < 0:
		raise ValueError("Intersection occurs behind the camera; check inputs.")

	point_world = cam_pos_world + t * ray_world
	return point_world


def main():
	ap = argparse.ArgumentParser(description="Back-project a pixel to world ground point using dataset calibration.")
	ap.add_argument("--run-folder", required=True, help="Path to a run folder (contains timestamp_* subfolders)")
	ap.add_argument("--timestamp", default=None, help="Timestamp folder name (e.g., timestamp_000000). If omitted, the first timestamp is used.")
	ap.add_argument("--agent", default=None, help="Agent folder name (e.g., agent_000170). If omitted, pick the drone if available.")
	ap.add_argument("--camera-name", default="drone_cam_front_tilted", help="Camera key in metadata (default: drone_cam_front_tilted)")
	ap.add_argument("--u", type=float, default=None, help="Pixel column (u). Defaults to image top-middle.")
	ap.add_argument("--v", type=float, default=None, help="Pixel row (v). Defaults to image top-middle (v=0).")
	ap.add_argument("--ground-z", type=float, default=0.0, help="Ground plane height in world coordinates (default: 0.0)")
	args = ap.parse_args()

	run_folder = Path(args.run_folder).expanduser().resolve()
	if not run_folder.exists():
		raise FileNotFoundError(f"Run folder not found: {run_folder}")

	# Resolve timestamp folder
	if args.timestamp:
		ts_path = run_folder / args.timestamp
	else:
		ts_candidates = sorted([d for d in run_folder.iterdir() if d.is_dir() and d.name.startswith("timestamp_")])
		if not ts_candidates:
			raise FileNotFoundError(f"No timestamp_* folders under {run_folder}")
		ts_path = ts_candidates[0]

	if not ts_path.exists():
		raise FileNotFoundError(f"Timestamp folder not found: {ts_path}")

	# Resolve agent folder
	agent_name = args.agent if args.agent else find_default_agent(ts_path)
	if agent_name is None:
		raise FileNotFoundError(f"No agent_* folder found in {ts_path}")
	agent_path = ts_path / agent_name
	meta_path = agent_path / "metadata.pkl"
	if not meta_path.exists():
		raise FileNotFoundError(f"metadata.pkl not found at {meta_path}")

	meta = load_metadata(meta_path)
	cam_meta = meta.get(args.camera_name)
	if cam_meta is None:
		raise KeyError(f"Camera '{args.camera_name}' not found in metadata keys: {list(meta.keys())}")

	intrinsic = np.asarray(cam_meta.get("intrinsic"), dtype=np.float64)
	extrinsic = np.asarray(cam_meta.get("extrinsic"), dtype=np.float64)
	lidar_pose = meta.get("lidar", {}).get("lidar_pose", None)
	if lidar_pose is None:
		raise KeyError("lidar_pose missing in metadata; required to recover camera pose in world.")

	# Recover LiDAR pose in world. lidar_pose is stored in ego frame; combine with ego odometry.
	ego_pose = meta.get("odometry", {}).get("ego_pos", None)
	if ego_pose is None:
		raise KeyError("odometry.ego_pos missing; required to lift lidar pose to world frame.")

	T_ego_world = cords_to_transform_matrix(ego_pose)
	T_lidar_rel = cords_to_transform_matrix(lidar_pose)
	T_lidar_world = T_ego_world @ T_lidar_rel
	width, height = get_image_size(agent_path / f"{args.camera_name}.png", intrinsic)

	# Default pixel: top-middle
	u = args.u if args.u is not None else width / 2.0
	v = args.v if args.v is not None else 0.0

	world_pt = backproject_to_ground(
		intrinsic,
		T_lidar_world,
		extrinsic,
		pixel=(u, v),
		ground_z=args.ground_z,
	)

	print("=== Back-projection result ===")
	print(f"Run folder:      {run_folder}")
	print(f"Timestamp:       {ts_path.name}")
	print(f"Agent:           {agent_name}")
	print(f"Camera:          {args.camera_name}")
	print(f"Pixel (u, v):    ({u:.2f}, {v:.2f})")
	print(f"Ground z:        {args.ground_z}")
	print(f"World coordinate: x={world_pt[0]:.6f}, y={world_pt[1]:.6f}, z={world_pt[2]:.6f}")


if __name__ == "__main__":
	main()
