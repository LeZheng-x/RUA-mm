"""MuJoCo supervision and contact-based scoring, isolated from policy inputs."""

from dataclasses import dataclass

import mujoco
import numpy as np

from controls import Teleop
from grasp.control import DT
from grasp.scene import OBJECT, TOP
from model import build_model
from rl.grasp.skill import COLORS, HEIGHT, PERIOD, SHAPES, WIDTH, Target


@dataclass(frozen=True)
class Layout:
    targets: tuple[Target, ...]
    xy: np.ndarray


def sample_layout(rng, repeated_shape):
    """Two hard negatives for the first query, shuffled independently of position."""
    a, b = rng.choice(list(COLORS), 2, replace=False).tolist()
    targets = tuple(
        Target(color, shape)
        for color, shape in zip((a, a, b), shapes_for(repeated_shape), strict=True)
    )
    x = rng.uniform(2.675, 2.735, 3)
    y = rng.permutation([-0.155, 0.0, 0.155]) + rng.uniform(-0.012, 0.012, 3)
    return Layout(targets, np.column_stack([x, y]))


def shapes_for(repeated_shape):
    other = next(shape for shape in SHAPES if shape != repeated_shape)
    return repeated_shape, other, repeated_shape


def cameras():
    result = []
    for elevation in (-90, -18):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [2.67, 0, 0.64]
        cam.distance, cam.azimuth, cam.elevation = 0.56, 180, elevation
        result.append(cam)
    return result


def rgb_pair(renderer, data, views, *, far=None):
    rgb = np.empty((len(views), HEIGHT, WIDTH, 3), dtype=np.uint8)
    for camera, image in zip(views, rgb, strict=True):
        renderer.update_scene(data, camera=camera)
        if far is not None:
            for eye in renderer.scene.camera:
                eye.frustum_far = far
        renderer.render(out=image)
    return rgb


def servo_tick(arm, data, action):
    """Apply one IK update. The caller owns the physics clock."""
    command = np.asarray(action)
    if command.shape != (4,) or not np.isfinite(command).all():
        raise ValueError("expected four finite action values")
    twist = np.zeros(6)
    twist[:3] = command[:3].clip(-1, 1)
    opening = np.clip(command[3], 0, 1) * 0.055
    arm.move_tip(data, twist, DT)
    fingers = arm.fingers
    data.ctrl[fingers] += np.clip(opening - data.ctrl[fingers], -0.12 * DT, 0.12 * DT)


def stable_lift(data, item, joint):
    lifted = data.geom(item).xpos[2] > OBJECT[2] + 0.05
    slow = np.linalg.norm(data.joint(joint).qvel[:3]) < 0.025
    return lifted and slow


class Table:
    def __init__(self, repeated_shape):
        self.shape = repeated_shape
        self.model = build_model(grasp=True, grasp_shapes=shapes_for(repeated_shape))
        self.data = mujoco.MjData(self.model)
        self.arm = Teleop(self.model)
        self.cameras = cameras()
        self.items = [self.model.geom(f"item{i}").id for i in range(3)]
        self.pads = {self.model.body(f"{side}_pad").id for side in ("left", "right")}
        self.substeps = round(DT / self.model.opt.timestep)

    def reset(self, layout):
        if tuple(t.shape for t in layout.targets) != shapes_for(self.shape):
            raise ValueError("layout shapes must match the compiled MuJoCo objects")
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        for i, target in enumerate(layout.targets):
            d.joint(f"pose{i}").qpos[:2] = layout.xy[i]
            m.geom_rgba[self.items[i], :3] = COLORS[target.color]
        mujoco.mj_forward(m, d)

    def image(self, renderer):
        return rgb_pair(renderer, self.data, self.cameras)

    def renderer(self):
        return mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)

    def held(self):
        contacts = {item: set() for item in self.items}
        for a, b in self.data.contact.geom:
            if a in contacts:
                contacts[a].add(self.model.geom_bodyid[b])
            if b in contacts:
                contacts[b].add(self.model.geom_bodyid[a])
        return [i for i, item in enumerate(self.items) if self.pads <= contacts[item]]

    def step(self, action, frame=None):
        """Hold the continuous servo command over five 20 ms IK updates."""
        d = self.data
        for _ in range(round(PERIOD / DT)):
            servo_tick(self.arm, d, action)
            mujoco.mj_step(self.model, d, nstep=self.substeps)
            mujoco.mj_forward(self.model, d)
            if frame is not None:
                frame(d)

    def score(self, index):
        held = self.held()
        if any(i != index for i in held):
            return "wrong_object"
        if index not in held:
            return None
        return "stable" if stable_lift(self.data, self.items[index], f"pose{index}") else None


class Teacher:
    """Simulation-only demonstrator. No geometry or phase labels enter the dataset."""

    def __init__(self, table, xy):
        self.table = table
        self.goal = np.array([xy[0] - 0.008, xy[1], TOP + 0.10])
        self.closing = False

    def action(self):
        table = self.table
        arm, d = table.arm, table.data
        tip = d.body(arm.tip).xpos
        cmd = arm.commanded_tip(d)
        error = self.goal - tip
        delta = self.goal - cmd
        if max(abs(error[:2])) < 0.014 and abs(error[2]) < 0.012:
            self.closing = True
        if self.closing:
            lift = d.ctrl[arm.fingers].mean() < 0.014
            v = np.zeros(3)
            if lift:
                v[2] = (0.72 - cmd[2]) / 0.021
            return np.r_[v.clip(-1, 1), 0.08]
        # Keep the pads above the objects until aligned, then lower.
        if max(abs(error[:2])) > 0.049 and tip[2] > 0.69:
            delta[2] += 0.13
        v = np.clip(delta / 0.027, -1, 1)
        return np.r_[v, 1.0]


def resting(action):
    """An initial velocity near zero with an open gripper means no approach."""
    return np.max(np.abs(action[:3])) < 0.20 and action[3] > 0.95


def rollout(table, renderer, index, target, act, *, frame=None, decisions=80):
    """Score continuously at 50 Hz. act only receives fresh RGB and the requested tokens."""
    stable = 0
    result = None

    def monitor(data):
        nonlocal stable, result
        status = table.score(index)
        stable = stable + 1 if status == "stable" else 0
        if status == "wrong_object":
            result = status
        if stable * DT >= 0.5 and result is None:
            result = "success"
        if frame is not None:
            frame(data, rgb, action)

    for tick in range(decisions):
        rgb = table.image(renderer)
        action = act(rgb, target)
        if tick == 0 and resting(action):
            if frame is not None:
                frame(table.data, rgb, action)
            return "abstain"
        table.step(action, monitor)
        if result:
            return result
    return "timeout"
