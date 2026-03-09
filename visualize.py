"""
SMPL-X Pose Visualisation.

Renders a generated sign pose sequence either as:
  1. A 3D SMPL-X mesh (requires ``pyrender`` and a SMPL-X body model).
  2. A 3D skeleton stick-figure (fallback, requires only ``matplotlib``).

Usage::

    python visualize.py \\
        --pose_file output/generated.npy \\
        --output_dir output/frames/ \\
        --gif output/animation.gif

Output: one PNG frame per time step, optionally stitched into a GIF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Try to import pyrender (optional heavy dependency)
try:
    import pyrender
    import trimesh
    HAS_PYRENDER = True
except ImportError:
    HAS_PYRENDER = False

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection

# SMPL-X joint connectivity for the skeleton visualisation
# Each tuple (parent, child) draws one bone
SKELETON_EDGES = [
    # Spine / torso
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    # Left arm
    (3, 13), (13, 14), (14, 15), (15, 16), (16, 17),
    # Right arm
    (3, 9), (9, 10), (10, 11), (11, 12),
    # Right hand (simplified)
    (20, 21), (21, 22), (22, 23), (23, 24),
    # Left hand (simplified)
    (20, 25), (25, 26), (26, 27), (27, 28),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualise SMPL-X sign pose sequence.")
    parser.add_argument("--pose_file", required=True, help="Path to generated .npy pose file (T, 153).")
    parser.add_argument("--output_dir", default="output/frames", help="Directory for output PNG frames.")
    parser.add_argument("--gif", default=None, help="Optional path to save animated GIF.")
    parser.add_argument("--smplx_model_path", default=None, help="Path to SMPL-X model dir (for mesh rendering).")
    parser.add_argument("--fps", type=int, default=25, help="Frames per second for GIF output.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Mesh rendering (pyrender path)
# ---------------------------------------------------------------------------


def render_mesh_frame(
    pose_params: np.ndarray,
    smplx_model,
    renderer: "pyrender.OffscreenRenderer",
    img_size: int = 512,
) -> np.ndarray:
    """
    Render one SMPL-X mesh frame using pyrender.

    Args:
        pose_params:  153-dim axis-angle pose vector for one frame.
        smplx_model:  Loaded smplx.SMPLX model.
        renderer:     pyrender OffscreenRenderer.
        img_size:     Output image size (square).

    Returns:
        RGB image ``(img_size, img_size, 3)`` as uint8.
    """
    import torch

    body_pose = torch.from_numpy(pose_params[3:66]).float().unsqueeze(0)  # body joints
    output = smplx_model(body_pose=body_pose, return_verts=True)
    vertices = output.vertices.detach().cpu().numpy()[0]  # (V, 3)
    faces = smplx_model.faces

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh_pyrender = pyrender.Mesh.from_trimesh(mesh)

    scene = pyrender.Scene()
    scene.add(mesh_pyrender)

    # Basic camera and light
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=1.0)
    cam_pose = np.eye(4)
    cam_pose[2, 3] = 2.5  # place camera 2.5 m back
    scene.add(camera, pose=cam_pose)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=cam_pose)

    color, _ = renderer.render(scene)
    return color


# ---------------------------------------------------------------------------
# Skeleton rendering (matplotlib fallback)
# ---------------------------------------------------------------------------


def render_skeleton_frame(
    pose_params: np.ndarray,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """
    Render a simplified 3D skeleton using axis-angle joint positions.

    Since we don't run forward kinematics here, we use the raw axis-angle
    vectors as pseudo 3D coordinates.  This gives a rough qualitative
    visualisation of the motion.

    Args:
        pose_params:   153-dim pose vector for one frame.
        frame_idx:     Current frame number (for title).
        total_frames:  Total number of frames (for title).

    Returns:
        RGBA image as ``(H, W, 4)`` NumPy array.
    """
    # Reshape to (51, 3) — treat as 3D positions (proxy visualisation)
    joints = pose_params.reshape(51, 3)

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"Frame {frame_idx + 1}/{total_frames}", fontsize=9)

    # Plot joints
    ax.scatter(joints[:, 0], joints[:, 2], joints[:, 1], c="steelblue", s=20, depthshade=True)

    # Draw skeleton edges
    for (i, j) in SKELETON_EDGES:
        if i < len(joints) and j < len(joints):
            xs = [joints[i, 0], joints[j, 0]]
            ys = [joints[i, 2], joints[j, 2]]
            zs = [joints[i, 1], joints[j, 1]]
            ax.plot(xs, ys, zs, color="coral", linewidth=1.5)

    ax.set_axis_off()
    fig.tight_layout(pad=0)

    # Render figure to numpy array
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    buf = buf.reshape(h, w, 4)  # ARGB
    plt.close(fig)
    # Convert ARGB → RGBA
    rgba = np.concatenate([buf[:, :, 1:], buf[:, :, :1]], axis=2)
    return rgba


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    pose_file = Path(args.pose_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pose sequence
    pose_seq = np.load(str(pose_file))  # (T, 153)
    if pose_seq.ndim != 2 or pose_seq.shape[1] != 153:
        raise ValueError(f"Expected (T, 153) pose array, got {pose_seq.shape}.")

    T = pose_seq.shape[0]
    print(f"[INFO] Loaded {T} frames from {pose_file}")

    # Decide rendering mode
    use_mesh = HAS_PYRENDER and args.smplx_model_path is not None
    if use_mesh:
        print("[INFO] Rendering mode: SMPL-X mesh (pyrender)")
    else:
        print("[INFO] Rendering mode: skeleton stick-figure (matplotlib fallback)")

    # Optionally set up pyrender renderer and SMPL-X model
    renderer = None
    smplx_model = None
    if use_mesh:
        import smplx as smplx_lib
        renderer = pyrender.OffscreenRenderer(512, 512)
        smplx_model = smplx_lib.create(
            args.smplx_model_path,
            model_type="smplx",
            use_pca=False,
        )

    frame_paths = []
    for t in range(T):
        frame_path = output_dir / f"frame_{t:04d}.png"
        frame_paths.append(frame_path)

        if use_mesh:
            img = render_mesh_frame(pose_seq[t], smplx_model, renderer)
            import imageio
            imageio.imwrite(str(frame_path), img)
        else:
            img_rgba = render_skeleton_frame(pose_seq[t], t, T)
            import imageio
            imageio.imwrite(str(frame_path), img_rgba)

    if renderer is not None:
        renderer.delete()

    print(f"[INFO] Saved {T} frames to {output_dir}")

    # Optionally create GIF
    if args.gif:
        import imageio
        gif_path = Path(args.gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        frames = [imageio.imread(str(p)) for p in frame_paths]
        imageio.mimsave(str(gif_path), frames, fps=args.fps)
        print(f"[INFO] Animated GIF saved to {gif_path}")


if __name__ == "__main__":
    main()
