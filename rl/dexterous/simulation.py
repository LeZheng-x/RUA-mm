"""MuJoCo supervision, continuous servo execution, and contact scoring for Dexterous S0."""

from dataclasses import dataclass

import mujoco
import numpy as np

from dexterous.control import DT
from dexterous.controls import DualArmTeleop
from dexterous.model import build_model
from dexterous.scene import (
    BASKET_FLOOR_THICKNESS,
    COLORS,
    OBJECT_SLOTS,
    PARKED_POS,
    SCENES,
    TOP,
    ObjectSpec,
    SceneSpec,
)
from dexterous.task import TabletopGrasp
from rl.dexterous.skill import (
    ARMS,
    COLOR_NAMES,
    HAND_SPEED,
    HEIGHT,
    MAX_SPEED,
    PERIOD,
    WIDTH,
    DexterousGoal,
    DexterousTarget,
)


@dataclass(frozen=True)
class DexterousLayout:
    scene: SceneSpec
    arm: str
    goal: DexterousGoal


def cameras_for_arm(arm: str) -> tuple[str, str]:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    return ("head_rgb", f"{arm}_wrist_rgb")


def rgb_pair(renderer, data, arm: str) -> np.ndarray:
    views = cameras_for_arm(arm)
    rgb = np.empty((len(views), HEIGHT, WIDTH, 3), dtype=np.uint8)
    for camera, image in zip(views, rgb, strict=True):
        renderer.update_scene(data, camera=camera)
        renderer.render(out=image)
    return rgb


def servo_tick(teleop: DualArmTeleop, data: mujoco.MjData, arm: str, action) -> None:
    """Apply one 50 Hz IK + Wuji Hand 2 closure step. Caller owns the MuJoCo clock."""
    command = np.asarray(action, dtype=np.float64)
    if command.shape != (4,) or not np.isfinite(command).all():
        raise ValueError("expected four finite action values [vx, vy, vz, closure]")
    vel = np.clip(command[:3], -1.0, 1.0) * MAX_SPEED
    if np.any(vel):
        teleop.move_ee(data, arm, vel, DT, None)
    desired_closure = float(np.clip(command[3], 0.0, 1.0))
    cur = teleop.closure[arm]
    next_closure = cur + float(np.clip(desired_closure - cur, -HAND_SPEED * DT, HAND_SPEED * DT))
    teleop.set_hand_closure(data, arm, next_closure)


def resting(action) -> bool:
    """Initial velocity near zero with an open hand means abstain (target absent)."""
    cmd = np.asarray(action, dtype=np.float64)
    return bool(np.max(np.abs(cmd[:3])) < 0.18 and cmd[3] < 0.08)


def layout_from_scene(scene_id: int) -> DexterousLayout:
    spec = SCENES[scene_id - 1]
    arm = spec.preferred_arm
    goal = DexterousGoal(arm=arm, target=DexterousTarget(color=spec.target.color, shape=spec.target.shape))
    return DexterousLayout(scene=spec, arm=arm, goal=goal)


def sample_layout(rng: np.random.Generator, arm: str | None = None, multi_prob: float = 0.65) -> DexterousLayout:
    """Sample a randomized 1-cube or 3-cube tabletop layout covering all benchmark scenes."""
    chosen_arm = arm if arm is not None else str(rng.choice(ARMS))
    sign = 1.0 if chosen_arm == "left" else -1.0
    basket_x = float(rng.uniform(0.205, 0.235))
    basket_y = float(rng.uniform(-0.025, 0.025))
    multi = bool(rng.random() < multi_prob)

    if not multi:
        color = str(rng.choice(COLOR_NAMES))
        slot = int(rng.integers(0, len(OBJECT_SLOTS)))
        tx = float(rng.uniform(0.06, 0.13))
        ty = sign * float(rng.uniform(0.22, 0.34))
        objects = (ObjectSpec(slot=slot, color=color, xy=(tx, ty), is_target=True),)
    else:
        chosen_colors = [str(c) for c in rng.choice(COLOR_NAMES, 3, replace=False)]
        slots = [int(s) for s in rng.permutation(len(OBJECT_SLOTS))]
        # Outer on active side, inner on active side (clear of basket), opposite side.
        outer_xy = (float(rng.uniform(0.06, 0.13)), sign * float(rng.uniform(0.25, 0.34)))
        target_idx = 0 if rng.random() < 0.75 else 1
        inner_y_lo = 0.15 if target_idx == 1 else 0.105
        inner_xy = (float(rng.uniform(0.04, 0.095)), sign * float(rng.uniform(inner_y_lo, 0.19)))
        opp_xy = (float(rng.uniform(0.06, 0.13)), -sign * float(rng.uniform(0.22, 0.34)))
        if np.hypot(outer_xy[0] - inner_xy[0], outer_xy[1] - inner_xy[1]) < 0.11:
            inner_xy = (inner_xy[0], sign * inner_y_lo)
        positions = (outer_xy, inner_xy, opp_xy)
        objects = tuple(
            ObjectSpec(slot=slots[i], color=chosen_colors[i], xy=positions[i], is_target=(i == target_idx))
            for i in range(3)
        )

    spec = SceneSpec(
        id=0,
        name=f"random_{chosen_arm}",
        instruction="",
        preferred_arm=chosen_arm,
        objects=objects,
        basket_xy=(basket_x, basket_y),
    )
    goal = DexterousGoal(
        arm=chosen_arm,
        target=DexterousTarget(color=spec.target.color, shape=spec.target.shape),
    )
    return DexterousLayout(scene=spec, arm=chosen_arm, goal=goal)


class DexterousTable:
    def __init__(self, model: mujoco.MjModel | None = None):
        self.model = build_model() if model is None else model
        self.data = mujoco.MjData(self.model)
        self.teleop = DualArmTeleop(self.model)
        self.task = TabletopGrasp(self.model, SCENES[0])
        self.substeps = round(DT / self.model.opt.timestep)
        self.layout: DexterousLayout | None = None
        self.distractor_geoms: set[int] = set()

    def reset(self, layout: DexterousLayout) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        spec = layout.scene
        active = {obj.slot: obj for obj in spec.objects}
        self.distractor_geoms = set()
        for slot, (geom_name, joint_name, _, _) in enumerate(OBJECT_SLOTS):
            jnt_id = m.joint(joint_name).id
            qadr = m.jnt_qposadr[jnt_id]
            vadr = m.jnt_dofadr[jnt_id]
            geom_id = m.geom(geom_name).id
            if slot in active:
                obj = active[slot]
                d.qpos[qadr : qadr + 3] = (obj.xy[0], obj.xy[1], TOP + obj.half_height + 0.001)
                d.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
                m.geom_rgba[geom_id] = (*COLORS[obj.color], 1.0)
                m.geom_contype[geom_id] = 1
                m.geom_conaffinity[geom_id] = 3
                if not obj.is_target:
                    self.distractor_geoms.add(geom_id)
            else:
                d.qpos[qadr : qadr + 3] = (PARKED_POS[0] - slot * 0.25, PARKED_POS[1], PARKED_POS[2])
                d.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
                m.geom_contype[geom_id] = 0
                m.geom_conaffinity[geom_id] = 0
            d.qvel[vadr : vadr + 6] = 0.0

        basket_mocap = m.body("basket").mocapid[0]
        d.mocap_pos[basket_mocap] = (spec.basket_xy[0], spec.basket_xy[1], TOP)
        d.mocap_quat[basket_mocap] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(m, d)
        self.teleop.reset()
        self.task.configure(spec)
        self.layout = layout

    def renderer(self):
        return mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)

    def image(self, renderer, arm: str | None = None) -> np.ndarray:
        side = self.layout.arm if arm is None else arm
        return rgb_pair(renderer, self.data, side)

    def _holding_distractor(self) -> bool:
        if not self.distractor_geoms:
            return False
        d = self.data
        bodies = self.model.geom_bodyid
        side = self.layout.arm
        for gid in self.distractor_geoms:
            if d.geom(gid).xpos[2] < TOP + 0.06:
                continue
            contacts = set()
            for i in range(d.ncon):
                c = d.contact[i]
                if c.geom1 == gid:
                    contacts.add(int(bodies[c.geom2]))
                elif c.geom2 == gid:
                    contacts.add(int(bodies[c.geom1]))
            if contacts & self.task.hand_bodies[side]:
                return True
        return False

    def step(self, arm: str, action, frame=None) -> str | None:
        """Hold one 100 ms S0 command over five 20 ms IK + physics steps."""
        m, d = self.model, self.data
        for _ in range(round(PERIOD / DT)):
            servo_tick(self.teleop, d, arm, action)
            for _ in range(self.substeps):
                mujoco.mj_step(m, d)
                if d.ncon and self.task.collision(d):
                    mujoco.mj_forward(m, d)
                    return "collision"
            mujoco.mj_forward(m, d)
            self.task.update(d)
            if frame is not None:
                frame(d)
            if self.task.success:
                return "success"
            if self.task.dropped:
                return "dropped"
            if self._holding_distractor():
                return "wrong_object"
        return None


class DexterousTeacher:
    """Privileged MuJoCo demonstrator for full tabletop pick-and-place into the blue basket."""

    def __init__(self, table: DexterousTable):
        self.table = table
        self.arm = table.layout.arm
        self.phase = "reach"  # reach -> descend -> close -> lift -> carry -> release
        self.close_steps = 0

    def action(self) -> np.ndarray:
        t = self.table
        d = t.data
        side = self.arm
        ee = d.site(f"{side}_grasp").xpos
        cmd_ee = t.teleop.commanded_ee(d, side)
        obj_pos = d.geom(t.task.target).xpos
        basket = t.task.basket_floor_pos

        grasp_goal = np.array([obj_pos[0], obj_pos[1], TOP + 0.024], dtype=np.float64)
        hover_z = 0.89
        carry_z = 0.895
        release_goal = np.array([basket[0], basket[1], 0.89], dtype=np.float64)

        if self.phase == "reach":
            xy_err = grasp_goal[:2] - ee[:2]
            if np.max(np.abs(xy_err)) < 0.014:
                self.phase = "descend"
            else:
                goal = np.array([grasp_goal[0], grasp_goal[1], hover_z])
                v = np.clip((goal - cmd_ee) / 0.032, -1.0, 1.0)
                return np.r_[v, 0.0]

        if self.phase == "descend":
            err = grasp_goal - ee
            if np.max(np.abs(err[:2])) < 0.012 and abs(err[2]) < 0.012:
                self.phase = "close"
                self.close_steps = 0
            else:
                v = np.clip((grasp_goal - cmd_ee) / 0.028, -1.0, 1.0)
                return np.r_[v, 0.0]

        if self.phase == "close":
            self.close_steps += 1
            if t.teleop.closure[side] >= 0.96 and (t.task.held or self.close_steps >= 8):
                self.phase = "lift"
            else:
                v = np.clip((grasp_goal - cmd_ee) / 0.04, -0.3, 0.3)
                return np.r_[v, 1.0]

        if self.phase == "lift":
            # If the cube slipped out before lifting, re-open and recover.
            if not t.task.held and obj_pos[2] < TOP + 0.045:
                self.phase = "reach"
                return np.array([0.0, 0.0, 0.6, 0.0])
            if ee[2] >= carry_z - 0.012 and t.task.lifted:
                self.phase = "carry"
            else:
                goal = np.array([cmd_ee[0], cmd_ee[1], carry_z])
                v = np.clip((goal - cmd_ee) / 0.025, -1.0, 1.0)
                return np.r_[v, 1.0]

        if self.phase == "carry":
            if not t.task.held and not t.task.inside_basket:
                self.phase = "reach"
                return np.array([0.0, 0.0, 0.4, 0.0])
            dx = release_goal[0] - obj_pos[0]
            dy = release_goal[1] - obj_pos[1]
            # Basket inner half-width is 7.5 cm; cube half-width is 2.4 cm -> safe margin is 5.1 cm.
            # Release cleanly once the cube is well inside the basket footprint.
            if abs(dx) < 0.044 and abs(dy) < 0.044 and ee[2] >= 0.865:
                self.phase = "release"
            else:
                # Track basket center using object offset so the cube lands inside basket.
                target_xy = ee[:2] + np.array([dx, dy])
                goal = np.array([target_xy[0], target_xy[1], carry_z])
                v = np.clip((goal - cmd_ee) / 0.035, -1.0, 1.0)
                return np.r_[v, 1.0]

        # release: open hand cleanly and lift slightly so fingertips never touch resting cube.
        vz = float(np.clip((0.925 - cmd_ee[2]) / 0.03, 0.0, 0.6))
        return np.array([0.0, 0.0, vz, 0.0])


def rollout(table: DexterousTable, renderer, goal: DexterousGoal, act, *, decisions: int = 120):
    """Run closed-loop S0 rollout at 10 Hz inference / 50 Hz physics."""
    for tick in range(decisions):
        rgb = table.image(renderer, goal.arm)
        action = act(rgb, goal)
        if tick == 0 and resting(action):
            return "abstain"
        status = table.step(goal.arm, action)
        if status is not None:
            return status
    return "timeout"
