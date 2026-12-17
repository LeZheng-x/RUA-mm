"""World-frame references. A row holds base xy/yaw and gripper xyz/quaternion (wxyz)."""

import mujoco
import numpy as np
import torch

from rl.scenes import LAYOUTS


def load_poses(path):
    with np.load(path, allow_pickle=False) as archive:
        base, tip = archive["base"], archive["eef"]
    if base.ndim != 2 or base.shape[1] != 3 or tip.shape != (len(base), 7) or not len(base):
        raise ValueError("expected base[T,3], eef[T,7]")
    if len(base) != 1:
        raise ValueError("navigation accepts exactly one terminal pose")
    rows = np.column_stack((base, tip)).astype(np.float32)
    norm = np.linalg.norm(rows[:, 6:], axis=-1, keepdims=True)
    if not np.isfinite(rows).all() or np.any(norm < 1e-6):
        raise ValueError("nonfinite pose or invalid quaternion")
    rows[:, 6:] /= norm
    return rows


def demo(model):
    """The four layouts share the same reachable terminal pose."""
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    d.qpos[0] = 3.2
    d.qpos[3:] += [0.18, 0.12, -0.15, 0.12, 0.15, 0.2]
    mujoco.mj_kinematics(model, d)
    tip = d.body("gripper")
    return np.r_[d.qpos[:3], tip.xpos, tip.xquat].astype(np.float32)[None]


def references(model, path, device):
    rows = load_poses(path) if path else demo(model)
    return torch.as_tensor(rows, device=device).expand(len(LAYOUTS), -1, -1)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from model import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/examples"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = demo(build_model(training=True))
    path = args.out / "goal.npz"
    np.savez(path, base=rows[:, :3], eef=rows[:, 3:])
    print(path, rows.shape)
