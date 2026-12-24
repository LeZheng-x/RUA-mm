"""Run Dexterous S0 on the live session, sharing the RGB inputs and IK with training."""

from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError

import mujoco
import numpy as np

from dexterous.control import DT
from dexterous.model import ROOT
from rl.dexterous.simulation import resting, rgb_pair, servo_tick
from rl.dexterous.skill import HEIGHT, PERIOD, WIDTH, DexterousGoal


def resolve_checkpoint(checkpoint) -> Path:
    if checkpoint is None:
        raise ValueError("DEXTEROUS_S0_CHECKPOINT 未配置，请填写 dexterous servo.pt 路径")
    path = Path(checkpoint).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise ValueError(f"找不到灵巧手 S0 权重 {path}，请检查 DEXTEROUS_S0_CHECKPOINT 路径")
    return path


@contextmanager
def load_servo(model: mujoco.MjModel, checkpoint, timeout: float):
    if not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("DEXTEROUS_S0_TIMEOUT 必须是正数")
    path = resolve_checkpoint(checkpoint)

    import torch

    from rl.dexterous.policy import DexterousGraspPolicy

    torch.set_num_threads(2)
    try:
        policy = DexterousGraspPolicy.load(path)
    except (OSError, RuntimeError, ValueError, KeyError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"无法加载灵巧手 S0 权重 {path} · {exc}") from exc
    print(f"Dexterous S0 · {path}", flush=True)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        yield DexterousServo(policy, renderer, timeout)


class DexterousServo:
    def __init__(self, policy, renderer, timeout: float):
        self.policy = policy
        self.renderer = renderer
        self.timeout = float(timeout)
        self.goal: DexterousGoal | None = None
        self.act = None
        self.action = np.zeros(4, dtype=np.float64)
        self.ticks = 0

    def start(self, goal: DexterousGoal) -> None:
        self.goal = goal
        self.act = self.policy.start(goal)
        self.action = np.zeros(4, dtype=np.float64)
        self.ticks = 0

    def cancel(self) -> None:
        self.act = None
        self.goal = None

    def control(self, teleop, data: mujoco.MjData) -> None:
        if self.act is None or self.goal is None:
            raise RuntimeError("Dexterous S0 未启动")
        if self.ticks % round(PERIOD / DT) == 0:
            rgb = rgb_pair(self.renderer, data, self.goal.arm)
            self.action = np.asarray(self.act(rgb, self.goal), dtype=np.float64)
            if self.ticks == 0 and resting(self.action):
                raise ValueError(f"S0 未确认目标 {self.goal.target.label}，保持原位")
        servo_tick(teleop, data, self.goal.arm, self.action)
        self.ticks += 1

    def complete(self, task) -> bool:
        if task.success:
            return True
        if self.ticks * DT >= self.timeout:
            raise ValueError("灵巧手 S0 执行超时，未将目标放入蓝色篮子")
        return False
