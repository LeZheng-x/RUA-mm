"""Position waypoints -> independent differential-drive PID -> planar joint servos."""

import math
from dataclasses import dataclass

import torch


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def body_xy(delta, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y = delta.unbind(-1)
    return torch.stack((c * x + s * y, -s * x + c * y), -1)


@dataclass(frozen=True)
class DriveConfig:
    # PIDD remani_planner/plan_manage/config/mm_param.yaml
    track: float = 0.343
    radius: float = 0.16
    omega: float = 10.0
    alpha: float = 20.0
    linear: float = 0.9
    angular: float = 1.45
    kp: tuple = (3.5, 4.0)
    ki: tuple = (0.2, 0.08)
    kd: tuple = (0.04, 0.03)


class DifferentialDrive:
    def __init__(self, n, device, dt=0.02, config=DriveConfig()):
        self.cfg, self.dt = config, dt
        self.gains = torch.tensor([config.kp, config.ki, config.kd], device=device)
        self.limits = torch.tensor([config.linear, config.angular], device=device)
        self.wheels = torch.zeros(n, 2, device=device)
        self.previous = torch.zeros_like(self.wheels)
        self.integral = torch.zeros_like(self.wheels)
        self.command = torch.zeros(n, 3, device=device)

    def reset(self, ids, pose):
        self.command[ids] = pose
        self.wheels[ids] = self.previous[ids] = self.integral[ids] = 0

    def step(self, pose, goal):
        cfg, dt = self.cfg, self.dt
        x, y = body_xy(goal[:, :2] - pose[:, :2], pose[:, 2]).unbind(-1)
        # Reverse for targets behind the chassis. Blend to terminal yaw near the waypoint.
        bearing = torch.atan2(y, x)
        steering = torch.where(bearing.abs() > math.pi / 2, wrap(bearing + math.pi), bearing)
        weight = ((torch.hypot(x, y) - 0.015) / 0.12).clamp(0, 1)
        angle = weight * steering + (1 - weight) * wrap(goal[:, 2] - pose[:, 2])
        error = torch.stack((x, angle), 1)
        self.integral = (self.integral + error * dt).clamp(-0.35, 0.35)
        kp, ki, kd = self.gains
        control = kp * error + ki * self.integral + kd * (error - self.previous) / dt
        self.previous = error
        v, w = control.clamp(-self.limits, self.limits).unbind(-1)
        requested = torch.stack((v - w * cfg.track / 2, v + w * cfg.track / 2), 1) / cfg.radius
        delta = requested.clamp(-cfg.omega, cfg.omega) - self.wheels
        self.wheels += delta.clamp(-cfg.alpha * dt, cfg.alpha * dt)
        left, right = (self.wheels * cfg.radius).unbind(-1)
        distance, turn = (right + left) * dt / 2, (right - left) * dt / cfg.track
        yaw = self.command[:, 2] + turn / 2
        self.command += torch.stack((distance * yaw.cos(), distance * yaw.sin(), turn), 1)
        return self.command
