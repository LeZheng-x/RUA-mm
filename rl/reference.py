"""World-frame references. A row holds base xy/yaw and gripper xyz/quaternion (wxyz)."""

import mujoco
import numpy as np
import torch

from rl.scenes import LAYOUTS


def load_poses(path, task):
    with np.load(path, allow_pickle=False) as archive:
        base, tip = archive["base"], archive["eef"]
    if base.ndim != 2 or base.shape[1] != 3 or tip.shape != (len(base), 7) or not len(base):
        raise ValueError("expected base[T,3], eef[T,7]")
    if task == "navigation" and len(base) != 1:
        raise ValueError("navigation accepts exactly one terminal pose")
    if task == "tracking" and len(base) < 2:
        raise ValueError("tracking requires at least two 50 Hz samples")
    rows = np.column_stack((base, tip)).astype(np.float32)
    norm = np.linalg.norm(rows[:, 6:], axis=-1, keepdims=True)
    if not np.isfinite(rows).all() or np.any(norm < 1e-6):
        raise ValueError("nonfinite pose or invalid quaternion")
    rows[:, 6:] /= norm
    return rows


def demo(model, layout, ticks):
    """Generate reachable examples via FK. The base heading is tangent to the path."""
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    samples = np.empty((ticks + 1, 10), np.float32)
    sign = {"left": 1.0, "right": -1.0}.get(layout, 0.0)
    for i, t in enumerate(np.linspace(0, 1, ticks + 1)):
        s = t * t * (3 - 2 * t)
        x = 3.2 * s
        y = sign * 1.17 * np.sin(np.pi * s) ** 2
        yaw = np.arctan2(sign * 1.17 * np.pi * np.sin(2 * np.pi * s), 3.2)
        d.qpos[:3] = [x, y, yaw]
        d.qpos[3:] = model.key("home").qpos[3:] + np.array([0.18, 0.12, -0.15, 0.12, 0.15, 0.2]) * s
        mujoco.mj_kinematics(model, d)
        tip = d.body("gripper")
        samples[i] = np.r_[d.qpos[:3], tip.xpos, tip.xquat]
    return samples


def references(model, task, path, device):
    if path:
        rows = load_poses(path, task)
        arrays = np.broadcast_to(rows, (len(LAYOUTS), *rows.shape)).copy()
    else:
        arrays = np.stack([demo(model, name, 600) for name in LAYOUTS])
        if task == "navigation":
            arrays = arrays[:, -1:].copy()
    return torch.as_tensor(arrays, device=device)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from model import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=list(LAYOUTS), default="left")
    parser.add_argument("--out", type=Path, default=Path("output/examples"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    poses = demo(build_model(training=True), args.scene, 600)
    for name, rows in (("track", poses), ("goal", poses[-1:])):
        path = args.out / f"{name}.npz"
        np.savez(path, base=rows[:, :3], eef=rows[:, 3:])
        print(path, rows.shape)
