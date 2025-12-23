#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from PIL import Image

def visualize_npz(npz_path, image_path=None):
    if not os.path.exists(npz_path):
        print(f"Error: File {npz_path} not found.")
        return

    # Load NPZ data
    data = np.load(npz_path)
    vis_bev = data['vis_bev']
    res = data['resolution'][0]
    size = data['size']
    
    # Create figure
    fig_count = 2 if image_path else 1
    fig, axes = plt.subplots(1, fig_count, figsize=(8 * fig_count, 8))
    if fig_count == 1:
        ax_bev = axes
    else:
        ax_bev = axes[0]
        ax_img = axes[1]

    # 1. Visualize BEV Visibility
    # Extent: [left, right, bottom, top] in meters relative to drone
    half_w = (size[1] * res) / 2.0
    half_h = (size[0] * res) / 2.0
    extent = [-half_w, half_w, -half_h, half_h]
    
    im = ax_bev.imshow(vis_bev, extent=extent, origin='lower', cmap='viridis')
    ax_bev.set_title(f"BEV Visibility (Drone Frame)\n{os.path.basename(npz_path)}")
    
    # CARLA/Skylink drone frame: +X forward, +Y right.
    # To make +Y (Right) be on the right of +X (Forward):
    # If +X points Right, +Y must point Down.
    ax_bev.set_xlabel("Forward +X (m)")
    ax_bev.set_ylabel("Right +Y (m)")
    ax_bev.invert_yaxis() # Make +Y point down so it's on the right of +X
    
    # Mark Drone Position (Center)
    ax_bev.plot(0, 0, 'ro', markersize=10, label='Drone')
    
    # Add forward (+X) and right (+Y) arrows with text annotations
    # Note: since y-axis is inverted, a positive y-offset in arrow() points down.
    ax_bev.arrow(0, 0, 8, 0, head_width=2, head_length=3, fc='red', ec='red', label='Forward (+X)')
    ax_bev.text(8.5, 0.5, '+X forward', color='red')
    ax_bev.arrow(0, 0, 0, 8, head_width=2, head_length=3, fc='blue', ec='blue', label='Right (+Y)')
    ax_bev.text(0.5, 8.5, '+Y right', color='blue')
    
    ax_bev.grid(True, linestyle='--', alpha=0.6)
    ax_bev.set_aspect('equal')
    ax_bev.legend()

    # 2. Visualize Drone Image (Optional)
    if image_path:
        if os.path.exists(image_path):
            img = Image.open(image_path)
            ax_img.imshow(img)
            ax_img.set_title(f"Drone Camera View\n{os.path.basename(image_path)}")
            ax_img.axis('off')
        else:
            print(f"Warning: Image {image_path} not found.")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize visibility NPZ in drone frame.")
    parser.add_argument("npz", help="Path to the .npz file")
    parser.add_argument("--image", help="Optional path to the corresponding drone camera image (e.g. bev_camera.png)")
    
    args = parser.parse_args()
    visualize_npz(args.npz, args.image)
