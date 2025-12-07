#!/usr/bin/env python3
"""
Compose a video from a dataset run by selecting one agent's image per timestamp.

Examples:
  - Drone RGB (agent_002544, file: bev_camera.png):
      python skylink_v2x/data_analysis/make_video.py \
        --run-folder skylink_data/leaderboard/2025_10_14_17_50_22 \
        --agent-id 2544 \
        --image-pattern bev_camera.png \
        --out video_drone_bev_camera.mp4

  - Vehicle visibility overlay per agent (mask_actor_{agent_id}_overlay.png):
      python skylink_v2x/data_analysis/make_video.py \
        --run-folder skylink_data/leaderboard/2025_10_14_17_50_22 \
        --agent-id 2512 \
        --image-pattern mask_actor_{agent_id}_overlay.png \
        --out video_agent_002512_visibility.mp4

Notes:
  - {agent_id} in --image-pattern is replaced with zero-padded 6-digit id (e.g., 002512).
  - If sizes differ across timestamps, frames are resized to the first valid frame or to --size if provided.
  - Missing frames are skipped with a warning.
"""
import os
import cv2
import sys
import argparse
from typing import List, Optional, Tuple


def zero_pad_id(agent_id: int) -> str:
    return f"{agent_id:06d}"


def find_timestamp_dirs(run_folder: str) -> List[str]:
    items = []
    try:
        items = [d for d in os.listdir(run_folder) if d.startswith('timestamp_')]
    except Exception:
        return []
    # ensure natural order by numeric suffix
    def ts_key(name: str) -> int:
        try:
            return int(name.split('_')[-1])
        except Exception:
            return 0
    items.sort(key=ts_key)
    return items


def resolve_image_path(ts_path: str, agent_id: int, image_pattern: str) -> Optional[str]:
    agent_dir = os.path.join(ts_path, f"agent_{zero_pad_id(agent_id)}")
    if not os.path.isdir(agent_dir):
        return None
    # Substitute placeholders
    filename = image_pattern.replace('{agent_id}', zero_pad_id(agent_id)).replace('{agent_id_raw}', str(agent_id))
    img_path = os.path.join(agent_dir, filename)
    return img_path if os.path.exists(img_path) else None


def iter_frame_paths(run_folder: str, agent_id: int, image_pattern: str) -> List[Tuple[str, str]]:
    paths = []
    for ts in find_timestamp_dirs(run_folder):
        ts_path = os.path.join(run_folder, ts)
        p = resolve_image_path(ts_path, agent_id, image_pattern)
        if p is not None:
            paths.append((ts, p))
    return paths


def open_video_writer(out_path: str, fps: int, frame_size: Tuple[int, int]):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    return cv2.VideoWriter(out_path, fourcc, float(fps), frame_size)


def main():
    parser = argparse.ArgumentParser(description='Make a video from one agent image across timestamps.')
    parser.add_argument('--run-folder', required=True, help='Path to a run folder containing timestamp_* directories')
    parser.add_argument('--agent-id', type=int, required=True, help='Agent numeric id, e.g., 2544 for agent_002544')
    parser.add_argument('--image-pattern', required=True, help='Filename inside agent folder. Supports {agent_id} (zero-padded) and {agent_id_raw}. e.g., bev_camera.png or mask_actor_{agent_id}_overlay.png')
    parser.add_argument('--out', default=None, help='Output video path (.mp4). Default: run-folder/video_agent_<id>_<stem>.mp4')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--size', type=int, nargs=2, default=None, help='Optional output size (width height). If omitted, uses first frame size.')
    parser.add_argument('--annotate', action='store_true', help='Overlay timestamp text on frames')
    args = parser.parse_args()

    run_folder = args.run_folder.rstrip('/')
    agent_id = args.agent_id
    image_pattern = args.image_pattern

    frames = iter_frame_paths(run_folder, agent_id, image_pattern)
    if not frames:
        print(f"[make_video] No frames found for agent {zero_pad_id(agent_id)} with pattern '{image_pattern}' in {run_folder}")
        sys.exit(1)

    # Determine output path
    if args.out is None:
        stem = os.path.splitext(os.path.basename(image_pattern))[0]
        out_path = os.path.join(run_folder, f"video_agent_{zero_pad_id(agent_id)}_{stem}.mp4")
    else:
        out_path = args.out

    # Read first frame to establish size
    first_ts, first_path = frames[0]
    img0 = cv2.imread(first_path, cv2.IMREAD_COLOR)
    if img0 is None:
        print(f"[make_video] Failed to read first frame: {first_path}")
        sys.exit(1)
    if args.size is not None:
        width, height = args.size[0], args.size[1]
        frame_size = (int(width), int(height))
        if img0.shape[1] != frame_size[0] or img0.shape[0] != frame_size[1]:
            img0 = cv2.resize(img0, frame_size, interpolation=cv2.INTER_AREA)
    else:
        frame_size = (img0.shape[1], img0.shape[0])

    vw = open_video_writer(out_path, fps=args.fps, frame_size=frame_size)
    if not vw.isOpened():
        print(f"[make_video] Failed to open VideoWriter for {out_path}")
        sys.exit(1)

    def annotate(img, text):
        if not args.annotate:
            return img
        overlay = img.copy()
        cv2.putText(overlay, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        return overlay

    # Write first
    vw.write(annotate(img0, first_ts))
    written = 1

    # Write rest
    for ts, img_path in frames[1:]:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[make_video] WARN: failed to read {img_path}, skip")
            continue
        if img.shape[1] != frame_size[0] or img.shape[0] != frame_size[1]:
            img = cv2.resize(img, frame_size, interpolation=cv2.INTER_AREA)
        vw.write(annotate(img, ts))
        written += 1

    vw.release()
    print(f"[make_video] Done: wrote {written} frames to {out_path}")


if __name__ == '__main__':
    main()
