"""Atomic dual-arm 6D end-effector (translation + 3-axis rotation) and Wuji Hand 2 control session."""

from collections import deque
from math import ceil, radians
from uuid import uuid4

import mujoco
import numpy as np

from dexterous.controls import DualArmTeleop
from dexterous.model import SIDES
from dexterous.scene import OBJECT_SLOTS, get_scene, set_layout
from dexterous.task import LIFT_THRESHOLD, TabletopGrasp
from rl.dexterous.skill import DexterousGoal, DexterousTarget

DT = 0.02  # 50 Hz control loop

# World-frame atomic EE displacement directions (+X forward, +Y left, +Z up).
EE_DIRECTIONS = {
    "forward": np.array([1.0, 0.0, 0.0]),
    "back": np.array([-1.0, 0.0, 0.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "right": np.array([0.0, -1.0, 0.0]),
    "up": np.array([0.0, 0.0, 1.0]),
    "down": np.array([0.0, 0.0, -1.0]),
}
EE_STEP = {False: 0.03, True: 0.01}  # 3 cm standard, 1 cm fine

# World-frame atomic 3-axis EE rotations (Roll around X, Pitch around Y, Yaw around Z).
EE_ROTATIONS = {
    "roll_right": np.array([1.0, 0.0, 0.0]),
    "roll_left": np.array([-1.0, 0.0, 0.0]),
    "pitch_down": np.array([0.0, 1.0, 0.0]),
    "pitch_up": np.array([0.0, -1.0, 0.0]),
    "yaw_left": np.array([0.0, 0.0, 1.0]),
    "yaw_right": np.array([0.0, 0.0, -1.0]),
}
EE_ROT_STEP = {False: radians(10.0), True: radians(3.0)}  # 10 deg standard, 3 deg fine

# Atomic Wuji Hand 2 closure commands (0.0 = fully open, 1.0 = fully closed).
HAND_ACTIONS = ("open", "close", "widen", "narrow")
HAND_STEP = {False: 0.20, True: 0.05}  # 20% standard, 5% fine

ATOMIC_ACTIONS = set(EE_DIRECTIONS) | set(EE_ROTATIONS) | set(HAND_ACTIONS)


class Session:
    """Single-clock tabletop dexterous manipulation session (atomic actions + optional S0)."""

    def __init__(self, model: mujoco.MjModel, *, scene_id: int = 1, servo=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.teleop = DualArmTeleop(model)
        self.servo = servo
        self.scene_id = scene_id
        self.scene = get_scene(scene_id)
        self.task = TabletopGrasp(model, self.scene)
        self.pending: deque = deque()
        self.reset()

    def reset(self):
        if self.servo is not None:
            self.servo.cancel()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.scene = set_layout(self.model, self.data, self.scene_id)
        mujoco.mj_forward(self.model, self.data)
        self.teleop.reset()
        self.task.configure(self.scene)
        self.pending.clear()
        self.mode = "manual"
        self.message = "S0 抓取已就绪" if self.servo else "等待操作"
        self.fault = None
        self.in_contact = False
        self.count = 0
        self.active_arm = self.scene.preferred_arm if self.scene.preferred_arm in SIDES else "right"
        self.command_id = uuid4().hex
        self.agent_action = None
        self.agent_preview = None
        self.quiet_ticks = 0
        self.release_until = 0.0

    def stop(self, message: str = "已停止"):
        if self.servo is not None:
            self.servo.cancel()
        self.pending.clear()
        self.mode = "manual"
        for side in SIDES:
            acts = self.teleop.arms[side]["act"]
            qadr = self.teleop.arms[side]["qadr"]
            self.data.ctrl[acts] = np.clip(
                self.data.qpos[qadr], self.teleop.arms[side]["lo"], self.teleop.arms[side]["hi"]
            )
        self.message = message

    @property
    def ready(self) -> bool:
        return (
            self.mode == "manual"
            and not self.pending
            and self.quiet_ticks >= 5
            and (self.data.time >= self.release_until or self.task.success or bool(self.fault))
        )

    @property
    def s0_ready(self) -> bool:
        return bool(
            self.servo
            and self.ready
            and not self.task.held
            and not self.task.lifted
            and not self.task.success
            and not self.fault
        )

    def _check_agent(self, expected_id: str | None):
        if expected_id != self.command_id:
            raise ValueError("控制已被接管，丢弃过期决策")
        if not self.ready or self.task.success or self.fault:
            raise ValueError("当前状态不允许执行模型动作")

    def _validate_arm(self, arm: str | None) -> str:
        chosen = self.active_arm if arm is None else arm
        if chosen not in SIDES:
            raise ValueError("手臂必须为 left 或 right")
        return chosen

    def _parse_s0_goal(self, arm: str | None, target, expected_id: str | None) -> DexterousGoal:
        if not self.s0_ready:
            raise ValueError("灵巧手 S0 当前未就绪，请先重置场景或停止当前动作")
        chosen_arm = self._validate_arm(arm)
        if target is None and expected_id is None:
            t = self.scene.target
            return DexterousGoal(arm=chosen_arm, target=DexterousTarget(color=t.color, shape=t.shape))
        return DexterousGoal.parse(chosen_arm, target)

    def preview(self, action: str, fine: bool = False, arm: str | None = None, *,
                expected_id: str, agent_model: str | None = None, target=None) -> str:
        """Publish a display-only click animation sequence without moving the robot."""
        self._check_agent(expected_id)
        if action == "grasp":
            if fine:
                raise ValueError("S0 抓取指令必须使用 fine=false")
            goal = self._parse_s0_goal(arm, target, expected_id)
            self.agent_preview = {
                "id": uuid4().hex,
                "action": "grasp",
                "arm": goal.arm,
                "fine": False,
                "target": {"color": goal.target.color, "shape": goal.target.shape},
                "model": agent_model,
            }
            return self.agent_preview["id"]
        if target is not None:
            raise ValueError("仅 S0 抓取接受语义目标")
        if action not in ATOMIC_ACTIONS:
            raise ValueError("没有对应的原子动作按钮")
        chosen_arm = self._validate_arm(arm)
        if action in ("open", "close") and fine:
            raise ValueError("完全张开或合拢必须使用 fine=false")
        self.agent_preview = {
            "id": uuid4().hex,
            "action": action,
            "arm": chosen_arm,
            "fine": fine,
            "model": agent_model,
        }
        return self.agent_preview["id"]

    def command(self, action: str, fine: bool = False, arm: str | None = None,
                scene_id: int | None = None, expected_id: str | None = None,
                agent_model: str | None = None, preview_id: str | None = None,
                target=None) -> str:
        if expected_id is not None or preview_id is not None:
            self._check_agent(expected_id)
        s0_goal = None
        if action == "grasp":
            if fine:
                raise ValueError("S0 抓取指令必须使用 fine=false")
            s0_goal = self._parse_s0_goal(arm, target, expected_id)
            chosen_arm = s0_goal.arm
            norm_target = {"color": s0_goal.target.color, "shape": s0_goal.target.shape}
        else:
            if target is not None:
                raise ValueError("仅 S0 抓取接受语义目标")
            chosen_arm = self._validate_arm(arm) if action in ATOMIC_ACTIONS else None
            norm_target = None
        if preview_id is not None:
            preview = self.agent_preview
            if not preview or preview["id"] != preview_id:
                raise ValueError("点击预览已失效，丢弃过期决策")
            if (action, fine, chosen_arm, norm_target) != (
                preview["action"], preview["fine"], preview["arm"], preview.get("target")
            ):
                raise ValueError("指令与点击预览不一致")
        if s0_goal is not None:
            self.fault = None
            self.pending.clear()
            self.active_arm = s0_goal.arm
            self.servo.start(s0_goal)
            self.mode = "servo"
            self.message = f"S0 · {s0_goal.label}并放入蓝色篮子"
            self.count += 1
        else:
            self._command(action, fine, chosen_arm, scene_id)
        self.agent_preview = None
        self.command_id = uuid4().hex
        self.agent_action = (
            {"action": action, "arm": chosen_arm, "fine": fine}
            if expected_id is not None
            else None
        )
        if self.agent_action and norm_target is not None:
            self.agent_action["target"] = norm_target
        if self.agent_action and agent_model:
            self.agent_action["model"] = agent_model
        self.quiet_ticks = 0
        return self.command_id

    def _command(self, action: str, fine: bool, arm: str | None, scene_id: int | None):
        if action == "scene":
            get_scene(scene_id)
            self.scene_id = scene_id
            self.reset()
            return
        if action == "reset":
            self.reset()
            return
        if action == "stop":
            self.stop("已停止")
            return
        if action in ATOMIC_ACTIONS:
            self.fault = None
            self.active_arm = arm
            if len(self.pending) >= 150:
                raise ValueError("请等待当前动作完成")
            if action in EE_DIRECTIONS:
                dist = EE_STEP[fine]
                duration = dist / self.teleop.EE_SPEED
                ticks = max(1, ceil(duration / DT))
                vel = EE_DIRECTIONS[action] * (dist / (ticks * DT))
                self.pending.extend([("ee", arm, vel, None)] * ticks)
            elif action in EE_ROTATIONS:
                angle = EE_ROT_STEP[fine]
                duration = angle / self.teleop.EE_ROT_SPEED
                ticks = max(1, ceil(duration / DT))
                rot = EE_ROTATIONS[action] * (angle / (ticks * DT))
                self.pending.extend([("ee", arm, np.zeros(3), rot)] * ticks)
            else:
                self.pending.append(("hand", arm, action, fine))
            self.message = f"{'左臂' if arm == 'left' else '右臂'}执行动作"
            self.count += 1
            return
        raise ValueError("未知指令")

    def _execute_pending(self):
        item = self.pending[0]
        if item[0] == "hand":
            _, arm, action, fine = item
            cur = self.teleop.closure[arm]
            if action == "open":
                goal = 0.0
            elif action == "close":
                goal = 1.0
            elif action == "widen":
                goal = float(np.clip(cur - HAND_STEP[fine], 0.0, 1.0))
            else:  # narrow
                goal = float(np.clip(cur + HAND_STEP[fine], 0.0, 1.0))
            ticks = max(1, ceil(abs(goal - cur) / (self.teleop.HAND_SPEED * DT)))
            self.pending.popleft()
            self.pending.extendleft(
                ("hand_step", arm, float(c))
                for c in np.linspace(goal, cur, ticks, endpoint=False)
            )
            item = self.pending[0]

        self.pending.popleft()
        if item[0] == "ee":
            _, arm, vel, rot = item
            self.teleop.move_ee(self.data, arm, vel, DT, rot)
        elif item[0] == "hand_step":
            _, arm, closure = item
            self.teleop.set_hand_closure(self.data, arm, closure)

    def _fail(self, message: str, fault: str = "Failed"):
        self.stop(message)
        self.fault = fault

    def tick(self):
        if self.mode == "servo" and self.servo is not None:
            try:
                self.servo.control(self.teleop, self.data)
            except ValueError as exc:
                self._fail(str(exc), "Failed")
        elif self.pending:
            self._execute_pending()
        m, d = self.model, self.data
        substeps = round(DT / m.opt.timestep)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
            contact = bool(d.ncon and self.task.collision(d))
            if contact and not self.in_contact:
                self._fail("机械臂发生碰撞，已停止", "Collision")
            self.in_contact = contact
        mujoco.mj_forward(m, d)
        was_held = self.task.held
        self.task.update(d)
        if self.mode == "servo" and self.servo is not None:
            try:
                if self.servo.complete(self.task):
                    self.stop(f"S0 已完成 · {self.scene.target.label}已放入蓝色篮子")
            except ValueError as exc:
                self._fail(str(exc), "Failed")
        if was_held and self.task.lifted and not self.task.held and self.mode != "servo":
            self.release_until = float(d.time) + 1.2
        if self.task.dropped and not self.fault:
            self._fail("目标物体掉落桌面，请重置场景", "Failed")
        arm_and_hand_vel = float(np.max(np.abs(d.qvel[:54])))
        if self.mode == "manual" and not self.pending and arm_and_hand_vel < 0.05:
            self.quiet_ticks += 1
        else:
            self.quiet_ticks = 0

    def _task_status(self) -> str:
        if self.task.success:
            return "Success"
        if self.fault:
            return self.fault
        if self.task.lifted:
            return "Place"
        if self.task.held:
            return "Lift"
        return "Grasp"

    def state(self) -> dict:
        d = self.data
        objects = []
        for obj in self.scene.objects:
            gname = OBJECT_SLOTS[obj.slot][0]
            pos = d.geom(gname).xpos.tolist()
            objects.append(
                {
                    "slot": obj.slot,
                    "name": gname,
                    "shape": obj.shape,
                    "color": obj.color,
                    "label": obj.label,
                    "is_target": obj.is_target,
                    "pos": [round(v, 4) for v in pos],
                }
            )
        target_geom = d.geom(self.task.target)
        lift_cm = round(max(0.0, float(target_geom.xpos[2] - self.task.start_z)) * 100.0, 1)
        return {
            "command_id": self.command_id,
            "agent_action": self.agent_action,
            "agent_preview": self.agent_preview,
            "ready": self.ready,
            "scene_id": self.scene_id,
            "scene_name": self.scene.name,
            "instruction": self.scene.instruction,
            "target_label": self.scene.target.label,
            "task_status": self._task_status(),
            "phase": self.task.phase,
            "active_arm": self.active_arm,
            "ee": {
                side: [round(float(v), 4) for v in d.site(f"{side}_grasp").xpos]
                for side in SIDES
            },
            "ee_rpy_deg": {
                side: self.teleop.ee_rpy_deg(d, side)
                for side in SIDES
            },
            "hand": {
                side: {
                    "closure": round(self.teleop.closure[side], 3),
                    "open_pct": round((1.0 - self.teleop.closure[side]) * 100.0, 1),
                    "contact_fingers": self.task.contact_fingers[side],
                }
                for side in SIDES
            },
            "tactile": {
                side: self.teleop.tactile(d, side)
                for side in SIDES
            },
            "objects": objects,
            "target_pos": [round(float(v), 4) for v in target_geom.xpos],
            "basket_pos": [round(float(v), 4) for v in self.task.basket_floor_pos],
            "lift_cm": lift_cm,
            "lift_goal_cm": round(LIFT_THRESHOLD * 100.0, 1),
            "held": self.task.held,
            "held_by": self.task.held_by,
            "lifted": self.task.lifted,
            "in_basket": self.task.inside_basket,
            "success": self.task.success,
            "mode": self.mode,
            "grasp_mode": "s0" if self.servo else "direct",
            "s0_ready": self.s0_ready,
            "s0_target": (
                {
                    "arm": self.servo.goal.arm,
                    "color": self.servo.goal.target.color,
                    "shape": self.servo.goal.target.shape,
                    "label": self.servo.goal.label,
                }
                if self.servo and self.servo.goal is not None
                else None
            ),
            "message": self.message,
            "count": self.count,
            "time": float(d.time),
            "busy": bool(self.pending) or self.mode == "servo",
        }
