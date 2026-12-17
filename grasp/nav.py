"""Run the trained policy on the nine original DOFs of one live MuJoCo world."""

import mujoco
import numpy as np
import torch
from mujoco_lidar import LivoxGenerator

from grasp.astar import heading
from model import ENV_GROUP, SITE
from rl.drive import DifferentialDrive
from rl.lidar import range_image
from rl.observation import errors, goal_error, robot_state
from rl.policy import Policy, waypoints


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32)


def terminal_pose(model, x, y, station="pick", arm=None):
    """Face the selected station and hold a fixed tool pose relative to the chassis."""
    goal = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, goal, model.key("home").id)
    goal.qpos[:3] = [x, y, heading((x, y), station)]
    if arm is not None:
        goal.qpos[3:9] = arm
    mujoco.mj_kinematics(model, goal)
    tip = goal.body("gripper")
    return np.r_[goal.qpos[:3], tip.xpos, tip.xquat]


class Navigator:
    horizon = 1000

    def __init__(self, model, path):
        self.model = model
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        if cfg["task"] != "navigation":
            raise ValueError("需要 navigation 权重")
        self.policy = Policy(cfg["chunk"])
        self.policy.load_state_dict(checkpoint["policy"])
        self.update = checkpoint["update"]
        self.execute = cfg["execute"]
        self.stride = cfg["stride"]
        self.tolerance = tensor([0.045, 0.18, 0.10, cfg.get("eef_rot_tol", 0.25)])
        self.drive = DifferentialDrive(1, "cpu")
        self.limits = tensor(model.actuator_ctrlrange[:9])
        self.pattern = LivoxGenerator("mid360")
        self.groups = np.zeros(mujoco.mjNGROUP, np.uint8)
        self.groups[ENV_GROUP] = 1

    def start(self, data, x, y, station="pick", carry=False):
        self.carry = carry
        arm = data.ctrl[3:9] if carry else None
        self.goal = tensor(terminal_pose(self.model, x, y, station, arm))[None]
        self.drive.reset(slice(None), tensor(data.qpos[:3]))
        self.ticks = 0
        self.pattern.currStartIndex = 0

    def scan(self, data):
        # Advance the same 10 Hz MID-360 segments and stride used in rl.lidar.
        a, b = self.pattern.sample_ray_angles(self.stride)
        local = np.column_stack((np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)))
        site = data.site(SITE)
        rays = local @ site.xmat.reshape(3, 3).T
        dist = np.empty(len(a))
        mujoco.mj_multiRay(
            self.model,
            data,
            site.xpos,
            rays.ravel(),
            self.groups,
            True,
            -1,
            np.empty(len(a), np.int32),
            dist,
            None,
            len(a),
            200.0,
        )
        points = site.xpos + dist[:, None] * rays
        points[:, :2] -= data.qpos[:2]
        points = points @ data.body("base_link_z").xmat.reshape(3, 3)
        return range_image(tensor(points)[None], torch.from_numpy(dist >= 0.1)[None])

    @torch.no_grad()
    def step(self, data):
        """One 20 ms control tick. On completion the caller takes over the servos."""
        tip = data.body("gripper")
        q = tensor(data.qpos[:9])[None]
        pos, quat = tensor(tip.xpos)[None], tensor(tip.xquat)[None]
        delta = goal_error(q, pos, quat, self.goal)
        if (errors(delta)[0] < self.tolerance).all():
            return "arrived"
        if self.ticks >= self.horizon:
            return "timeout"
        if self.ticks % 5 == 0:
            self.image = self.scan(data)
        index = self.ticks % self.execute
        if index == 0:
            state = robot_state(
                q,
                tensor(data.qvel[:9])[None],
                pos,
                quat,
                self.drive.wheels,
                tensor([self.ticks / self.horizon]),
            )
            dist, _ = self.policy(state, delta, self.image)
            self.targets = waypoints(q, dist.mean[:, : self.execute], self.limits)[0]
        command = self.targets[index]
        ctrl = self.drive.step(q[:, :3], command[None, :3])
        data.ctrl[:3] = ctrl.clamp_(*self.limits[:3].T)[0].numpy()
        if not self.carry:
            data.ctrl[3:9] = command[3:].numpy()
        self.ticks += 1
        return None
