"""Build collision-checked local paths, then transform each scene at episode reset."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from rl.drive import DriveConfig
from rl.scenes import LAYOUTS


@dataclass(frozen=True)
class Sampling:
    paths_per_scene: int = 64
    min_distance: float = 2.4
    max_distance: float = 4.0
    lateral: float = 0.55
    heading: float = 0.65
    arm_scale: float = 1.0
    obstacle_jitter: float = 0.12
    world_shift: float = 1.5
    world_yaw: float = math.pi

    def __post_init__(self):
        if type(self.paths_per_scene) is not int or self.paths_per_scene < 1:
            raise ValueError("paths_per_scene must be a positive integer")
        for key, value in vars(self).items():
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid sampling.{key}")
        if not 0 < self.min_distance < self.max_distance <= 5:
            raise ValueError("sampling distances must satisfy 0 < min_distance < max_distance <= 5")
        if self.heading >= math.pi / 2 or self.world_yaw > math.pi:
            raise ValueError("heading must be below pi/2 and world_yaw at most pi")
        if self.world_shift > 2.0 or self.arm_scale > 1.5:
            raise ValueError("world_shift must be <= 2 and arm_scale <= 1.5")


TICKS = 600
DT = 0.02
ARM_SPAN = np.array([1.05, 0.44, 0.40, 0.6, 0.7, 1.1])


def candidate(model, layout, rng, cfg):
    """Cubic endpoint tangents plus a lateral detour, with a smooth time law."""
    length = rng.uniform(cfg.min_distance, cfg.max_distance)
    start = 1.6 - length / 2 + rng.uniform(-0.18, 0.18)
    y0, y1 = rng.uniform(-cfg.lateral, cfg.lateral, 2)
    slope0, slope1 = np.tan(rng.uniform(-cfg.heading, cfg.heading, 2)) * length
    t = np.linspace(0.0, 1.0, TICKS + 1)
    s = t * t * (3 - 2 * t)
    bend = {"left": 1, "right": -1}.get(layout, 0)
    amplitude = bend * rng.uniform(1.05, 1.52) if bend else rng.uniform(-0.22, 0.22)
    # Hermite interpolation with exact endpoint derivatives.
    a = 2 * (y0 - y1) + slope0 + slope1
    b = 3 * (y1 - y0) - 2 * slope0 - slope1
    y = ((a * s + b) * s + slope0) * s + y0 + amplitude * np.sin(np.pi * s) ** 2
    dy = (3 * a * s + 2 * b) * s + slope0 + amplitude * np.pi * np.sin(2 * np.pi * s)
    base = np.column_stack((start + length * s, y, np.arctan2(dy, length)))
    arm = model.key("home").qpos[3:] + rng.uniform(-1, 1, (2, 6)) * ARM_SPAN * cfg.arm_scale
    joints = arm[0] + s[:, None] * (arm[1] - arm[0])
    walls = np.array(LAYOUTS[layout]) + rng.uniform(
        -cfg.obstacle_jitter, cfg.obstacle_jitter, (2, 2)
    )
    return np.column_stack((base, joints)), walls


def feasible(q, limits):
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        return False
    cfg = DriveConfig()
    velocity = np.diff(q, axis=0) / DT
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    yaw_rate = velocity[:, 2]
    wheels = (speed[:, None] + yaw_rate[:, None] * np.array([-0.5, 0.5]) * cfg.track) / cfg.radius
    return (
        speed.max() <= cfg.linear
        and np.abs(yaw_rate).max() <= cfg.angular
        and np.abs(wheels).max() <= cfg.omega
        and np.abs(np.diff(wheels, axis=0)).max() / DT <= cfg.alpha
        and np.abs(velocity[:, 3:]).max() <= 1.6
    )


def checked_path(model, data, q, walls):
    """Check every 50 Hz pose against both walls using the training collision geometry."""
    if not feasible(q, model.jnt_range):
        return None
    data.mocap_pos[:, :2] = walls
    tip = data.body("gripper")
    rows = np.empty((len(q), 10), np.float32)
    rows[:, :3] = q[:, :3]
    # Try sparse samples first so obstructed paths fail early.
    for i in CHECK_ORDER:
        data.qpos[:] = q[i]
        mujoco.mj_fwdPosition(model, data)
        if data.ncon or tip.xpos[2] < 0.24:
            return None
        rows[i, 3:6] = tip.xpos
        rows[i, 6:] = tip.xquat
    return rows


CHECK_ORDER = tuple(sorted(range(TICKS + 1), key=lambda i: i % 20))


def build_bank(model, layouts, seed, cfg):
    """Check each path at 50 Hz, including paths used only to choose navigation goals."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for layout in layouts:
        rng = np.random.default_rng([seed, list(LAYOUTS).index(layout)])
        for _ in range(cfg.paths_per_scene):
            for _ in range(256):
                q, walls = candidate(model, layout, rng, cfg)
                if np.linalg.norm(q[-1, :2] - q[0, :2]) > cfg.max_distance:
                    continue
                rows = checked_path(model, data, q, walls)
                if rows is not None:
                    yield q, walls, rows
                    break
            else:
                raise ValueError(
                    f"No feasible path for {layout} after 256 trials. Check sampling ranges."
                )


def rotate_xy(xy, c, s):
    x, y = xy.unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c), -1)


class EpisodeSampler:
    def __init__(self, model, cfg):
        self.cfg = cfg.sampling
        names = list(LAYOUTS) if cfg.scene == "mixed" else [cfg.scene]
        self.mixed = cfg.scene == "mixed"
        paths = list(build_bank(model, names, cfg.seed, self.cfg))

        def tensor(a):
            return torch.as_tensor(np.stack(a), device=cfg.device, dtype=torch.float32)

        self.starts = tensor([q[0].copy() for q, _, _ in paths])
        self.walls = tensor([w for _, w, _ in paths])
        self.refs = tensor([r if cfg.task == "tracking" else r[-1:] for _, _, r in paths])
        # Centre trajectories before rotation so all headings fit the planar joint range.
        centres = [(q[0, :2] + q[-1, :2]) / 2 for q, _, _ in paths]
        self.centres = tensor(centres)
        radii = np.array(
            [
                np.linalg.norm(q[:, :2] - centre, axis=1).max()
                for (q, _, _), centre in zip(paths, centres, strict=True)
            ]
        )
        bound = np.min(np.abs(model.jnt_range[:2])) - 0.1
        if np.any(radii > bound):
            raise ValueError("sampled path exceeds planar limits")
        self.shift = tensor(np.minimum(self.cfg.world_shift, bound - radii))

    def sample(self, layout, generator):
        size = len(layout)
        kw = {"device": layout.device, "generator": generator}
        idx = torch.randint(self.cfg.paths_per_scene, (size,), **kw)
        if self.mixed:
            idx += layout * self.cfg.paths_per_scene
        starts = self.starts[idx]
        refs = self.refs[idx]
        centre = self.centres[idx, None]
        angle = (torch.rand(size, **kw) * 2 - 1) * self.cfg.world_yaw
        offset = (torch.rand((size, 1, 2), **kw) * 2 - 1) * self.shift[idx, None, None]
        cos_yaw, sin_yaw = angle[:, None].cos(), angle[:, None].sin()

        def transform(xy):
            return rotate_xy(xy - centre, cos_yaw, sin_yaw) + offset

        starts[:, :2] = transform(starts[:, None, :2])[:, 0]
        starts[:, 2] += angle
        refs[:, :, :2] = transform(refs[:, :, :2])
        refs[:, :, 2] += angle[:, None]
        refs[:, :, 3:5] = transform(refs[:, :, 3:5])
        # Left-multiply the world-frame EEF quaternion by the scene's yaw.
        c, s = (angle / 2).cos(), (angle / 2).sin()
        w, x, y, z = refs[:, :, 6:].unbind(-1)
        cw, sz = c[:, None], s[:, None]
        refs[:, :, 6:] = torch.stack(
            (cw * w - sz * z, cw * x - sz * y, cw * y + sz * x, cw * z + sz * w), -1
        )
        wall_xy = transform(self.walls[idx])
        zero = torch.zeros_like(c)
        wall_quat = torch.stack((c, zero, zero, s), 1)
        return starts, refs, wall_xy, wall_quat
