"""Vectorized whole-body tasks using mjlab Simulation and the MID-360 pattern."""

from dataclasses import dataclass

import torch
import warp as wp
from mjlab.sim import Simulation, SimulationCfg
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_box_minus

from model import build_model
from rl.drive import DifferentialDrive, body_xy, wrap
from rl.lidar import Lidar
from rl.policy import waypoints
from rl.reference import references
from rl.sampling import EpisodeSampler, Sampling
from rl.scenes import DIRECTIONS, LAYOUTS


@dataclass
class Config:
    task: str
    num_envs: int = 4
    scene: str = "mixed"
    target: str | None = None
    chunk: int = 50
    execute: int = 50
    stride: int = 8
    device: str = "cuda:0"
    gamma: float = 0.998
    seed: int = 42
    eef_rot_tol: float = 0.25
    sampling: Sampling | None = None

    def __post_init__(self):
        if not 0 < self.eef_rot_tol <= torch.pi:
            raise ValueError("eef_rot_tol must be in (0, pi]")
        if self.task not in ("tracking", "navigation") or self.scene not in ("mixed", "field", *LAYOUTS):
            raise ValueError("invalid task or scene")
        if self.scene == "field" and (self.task != "navigation" or not self.sampling or self.target):
            raise ValueError("field requires navigation sampling without a fixed target")
        if (
            self.num_envs < 1
            or self.stride < 1
            or not 1 <= self.execute <= self.chunk
            or self.execute % 5
        ):
            raise ValueError(
                "execute must be a positive multiple of 5 <= chunk, envs and stride positive"
            )


class WholeBody:
    def __init__(self, cfg):
        self.cfg = cfg
        n, device = cfg.num_envs, cfg.device
        self.layout_names = DIRECTIONS if cfg.scene == "field" else tuple(LAYOUTS)
        self.model = build_model(training=True, field=cfg.scene == "field")
        self.sampler = EpisodeSampler(self.model, cfg) if cfg.sampling and not cfg.target else None
        if self.sampler:
            self.refs = self.sampler.refs.new_empty((n, *self.sampler.refs.shape[1:]))
        else:
            self.fixed_refs = references(self.model, cfg.task, cfg.target, device)
            self.refs = self.fixed_refs.new_empty((n, *self.fixed_refs.shape[1:]))
        self.rng = torch.Generator(device=device).manual_seed(cfg.seed)
        self.horizon = self.refs.shape[1] - 1 if cfg.task == "tracking" else 1000
        self.sim = Simulation(num_envs=n, cfg=SimulationCfg(), model=self.model, device=device)
        self.d = self.sim.data
        self.lidar = Lidar(self.sim, cfg.stride)
        self.drive = DifferentialDrive(n, device)
        self.tip = self.model.body("gripper").id
        self.home = torch.as_tensor(self.model.key("home").qpos, device=device, dtype=torch.float32)
        self.limits = torch.as_tensor(
            self.model.actuator_ctrlrange, device=device, dtype=torch.float32
        )
        self.layouts = torch.tensor(list(LAYOUTS.values()), device=device)
        self.ids = torch.arange(n, device=device)
        self.layout = self.ids % len(self.layout_names)
        self.ticks = torch.zeros_like(self.ids)
        self.tracked = torch.zeros_like(self.ids)
        self.nacon = wp.to_torch(self.sim.wp_data.nacon)
        self.world = wp.to_torch(self.sim.wp_data.contact.worldid)
        self.contact_ids = torch.arange(len(self.world), device=device)
        self.reset(self.ids, initial=True)
        self.image = self.lidar.scan(self.sim)

    def reset(self, ids, initial=False):
        self.sim.reset(ids)
        self.ticks[ids] = 0
        self.tracked[ids] = 0
        if initial:
            self.rng.manual_seed(self.cfg.seed)
            self.layout[ids] = ids % len(self.layout_names)
        if self.cfg.scene not in ("mixed", "field"):
            self.layout[ids] = list(LAYOUTS).index(self.cfg.scene)
        elif not initial:
            self.layout[ids] = torch.randint(
                len(self.layout_names), ids.shape, device=self.cfg.device, generator=self.rng
            )
        layout = self.layout[ids]
        if self.sampler:
            start, refs, xy, quat = self.sampler.sample(layout, self.rng)
            self.d.mocap_quat[ids] = quat
        else:
            start, refs, xy = self.home, self.fixed_refs[layout], self.layouts[layout]
        self.refs[ids] = refs
        self.d.mocap_pos[ids, :, :2] = xy
        self.d.qpos[ids] = start
        self.d.ctrl[ids] = start
        self.drive.reset(ids, self.d.qpos[ids, :3])
        self.sim.forward()

    def contacts(self):
        # Only robot-to-obstacle pairs are enabled for this model.
        valid = self.contact_ids < self.nacon[0]
        hit = torch.zeros_like(self.ticks)
        hit.scatter_add_(0, self.world.long().clamp(0, len(hit) - 1), valid.long())
        return hit > 0

    def target(self, ahead=0):
        return self.refs[self.ids, (self.ticks + ahead).clamp_max(self.refs.shape[1] - 1)]

    def error(self, ref):
        q = self.d.qpos[:]
        base = body_xy(ref[:, :2] - q[:, :2], q[:, 2])
        yaw = wrap(ref[:, 2] - q[:, 2])
        delta = ref[:, 3:6] - self.d.xpos[:, self.tip]
        rot = quat_box_minus(ref[:, 6:], self.d.xquat[:, self.tip])
        return torch.cat(
            (
                base,
                yaw[:, None],
                body_xy(delta[:, :2], q[:, 2]),
                delta[:, 2:],
                body_xy(rot[:, :2], q[:, 2]),
                rot[:, 2:],
            ),
            1,
        )

    def observe(self):
        q = self.d.qpos[:]
        # Goal contains only the next reference or the terminal navigation target.
        goal = self.error(self.target(self.cfg.execute))
        state = torch.cat(
            (
                q,
                self.d.qvel[:],
                self.d.xpos[:, self.tip],
                axis_angle_from_quat(self.d.xquat[:, self.tip]),
                self.drive.wheels / 10,
                (self.ticks / self.horizon)[:, None],
            ),
            dim=1,
        )
        return state, goal, self.image

    @staticmethod
    def errors(delta):
        return torch.stack(
            (
                delta[:, :2].norm(dim=1),
                delta[:, 2].abs(),
                delta[:, 3:6].norm(dim=1),
                delta[:, 6:].norm(dim=1),
            ),
            dim=1,
        )

    def step(self, latent, on_tick=None):
        cfg = self.cfg
        targets = waypoints(self.d.qpos[:], latent[:, : cfg.execute], self.limits)
        discount = torch.ones_like(self.ticks, dtype=torch.float32)
        done = torch.zeros_like(self.ticks, dtype=torch.bool)
        success, collision = done.clone(), done.clone()
        used = torch.zeros_like(self.ticks)
        previous = self.errors(self.error(self.target()))
        components = torch.zeros(len(done), 4, device=done.device)
        for i, command in enumerate(targets.unbind(1)):
            active = ~done
            ctrl = self.drive.step(self.d.qpos[:, :3], command[:, :3])
            ctrl.clamp_(*self.limits[:3].T)
            self.d.ctrl[:, :3] = ctrl
            self.d.ctrl[:, 3:] = command[:, 3:]
            contact = torch.zeros_like(done)
            for _ in range(10):
                self.sim.step()
                contact |= self.contacts()
            self.sim.forward()
            self.ticks += active.long()
            used += active.long()
            hit = (contact | self.contacts()) & active
            err = self.errors(self.error(self.target()))
            xy, yaw, pos, rot = err.unbind(1)
            reached = (xy < 0.12) & (yaw < 0.18) & (pos < 0.10) & (rot < cfg.eef_rot_tol)
            self.tracked += (active & reached).long()
            timeout = self.ticks >= self.horizon
            score = xy + 0.25 * yaw + pos + 0.2 * rot
            if cfg.task == "tracking":
                win = timeout & reached & (self.tracked >= 0.8 * self.horizon)
                gain = 0.08 * (-3 * score).exp() - 0.02 * score
            else:
                win = reached
                a, b, c, d = previous.unbind(1)
                gain = 3 * (a + 0.25 * b + c + 0.2 * d - score) - 0.003
            win = win & active & ~hit
            # Clearance is a shaping signal from the last measurement, never a scene label.
            near = (0.58 - 5 * self.image.amin(dim=(1, 2))).clamp_min(0)
            components += discount[:, None] * torch.stack(
                (
                    gain * active,
                    -0.04 * near * active,
                    -0.001 * latent[:, i].tanh().square().mean(1) * active,
                    8 * (win.float() - hit.float()),
                ),
                dim=1,
            )
            discount *= cfg.gamma
            previous = torch.where(active[:, None], err, previous)
            collision |= hit
            success |= win
            done |= hit | win | timeout
            if (i + 1) % 5 == 0 and (i + 1 < cfg.execute or on_tick is not None):
                scan_start = self.lidar.pattern.start
                self.image = self.lidar.scan(self.sim)
            if on_tick is not None:
                on_tick(self, success, collision, done)
        # Terminal samples are masked for the rest of their chunk and reset once.
        ids = done.nonzero().flatten()
        if ids.numel():
            self.reset(ids)
            if on_tick is not None:
                # Reuse the same angular sample for any just-reset worlds.
                self.lidar.pattern.start = scan_start
        if on_tick is None or ids.numel():
            self.image = self.lidar.scan(self.sim)
        return (
            components.sum(1),
            discount * (~done),
            used,
            {
                "success": success,
                "collision": collision,
                "done": done,
                "errors": previous,
                "components": components,
            },
        )
