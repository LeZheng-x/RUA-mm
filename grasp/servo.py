"""Run S0 on the live session, sharing the policy inputs and IK with training."""

from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError

import mujoco
import numpy as np

from grasp.control import DT
from grasp.scene import DOCK
from grasp.trajectory import turn_delta
from model import ROOT
from rl.grasp.simulation import cameras, resting, rgb_pair, servo_tick, stable_lift
from rl.grasp.skill import HEIGHT, PERIOD, WIDTH


def resolve_checkpoint(checkpoint):
    if checkpoint is None:
        raise ValueError("S0_CHECKPOINT 未配置，请填写 servo.pt 路径")
    path = Path(checkpoint).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise ValueError(f"找不到 S0 权重 {path}，请检查 S0_CHECKPOINT 路径")
    return path


@contextmanager
def load_servo(model, target, checkpoint, timeout):
    if not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("S0_TIMEOUT 必须是正数")
    path = resolve_checkpoint(checkpoint)

    import torch

    from rl.grasp.policy import GraspPolicy

    torch.set_num_threads(2)
    try:
        policy = GraspPolicy.load(path)
    except (OSError, RuntimeError, ValueError, KeyError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"无法加载 S0 权重 {path} · {exc}") from exc
    print(f"S0 · {target.label} · {path}", flush=True)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        yield Servo(policy, renderer, target, timeout)


class Servo:
    def __init__(self, policy, renderer, target, timeout):
        self.policy = policy
        self.renderer = renderer
        self.views = cameras()
        self.target = target
        self.goal = target
        self.timeout = timeout
        self.act = None

    def align(self, data):
        # Final correction within the navigation arrival tolerance, using actuators only.
        delta = np.subtract(DOCK, data.ctrl[:2])
        data.ctrl[:2] += delta * min(1, 0.10 * DT / max(np.linalg.norm(delta), 1e-8))
        data.ctrl[2] += np.clip(turn_delta(0, data.ctrl[2]), -DT, DT)
        data.ctrl[9:11] = np.minimum(0.055, data.ctrl[9:11] + 0.12 * DT)

    def docked(self, data):
        return bool(
            np.linalg.norm(data.qpos[:2] - DOCK) < 0.0001
            and abs(turn_delta(0, data.qpos[2])) < 0.0001
            and np.max(abs(data.qpos[3:9] - data.model.key("home").ctrl[3:9])) < 0.01
            and min(data.qpos[9:11]) > 0.052
        )

    def start(self, goal):
        self.goal = goal
        self.act = self.policy.start(goal)
        self.ticks = self.stable = 0

    def cancel(self):
        self.act = None

    def control(self, arm, data):
        if self.ticks % round(PERIOD / DT) == 0:
            # Keep distant navigation obstacles outside the tabletop cameras' range.
            rgb = rgb_pair(self.renderer, data, self.views, far=1.5)
            self.action = np.asarray(self.act(rgb, self.goal))
            if self.ticks == 0 and resting(self.action):
                raise ValueError(f"S0 未确认目标 {self.goal.label}，保持原位")
        servo_tick(arm, data, self.action)
        self.ticks += 1

    def complete(self, data, task):
        if task.held and stable_lift(data, task.target, "object_pose"):
            self.stable += 1
        else:
            self.stable = 0
        if self.stable * DT >= 0.5:
            return True
        if self.ticks * DT >= self.timeout:
            raise ValueError("S0 抓取超时，未稳定夹起目标")
        return False
