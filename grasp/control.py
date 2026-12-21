"""Discrete operator commands and Nav handover on a single 50 Hz control clock."""

from collections import deque
from math import atan2, ceil, dist, radians
from uuid import uuid4

import glfw
import mujoco
import numpy as np

from controls import Teleop
from grasp.astar import AStar, clearance, heading, turn_delta, valid_goal
from grasp.scene import BASKET, CLEARANCE, DOCKS, INNER, TABLES, layout_boxes, set_layout
from grasp.task import PickPlace
from rl.grasp.skill import COLORS, SHAPES, Target

DT = 0.02
POST_GRASP_RETREAT = 0.25
# Each entry is the key and the time at keyboard speed for one standard delta.
MOTIONS = {
    "forward": (glfw.KEY_UP, 0.10 / 0.45),
    "back": (glfw.KEY_DOWN, 0.10 / 0.45),
    "left": (glfw.KEY_LEFT, radians(10)),
    "right": (glfw.KEY_RIGHT, radians(10)),
    **{key: (ord(key), 0.02 / 0.12) for key in "ECADQZ"},
    **{key: (ord(key), radians(5) / 0.6) for key in "TYUIOP"},
}
GRIP = {"open": 0.055, "close": 0, "widen": 0.005, "narrow": -0.005}


class Session:
    def __init__(self, model, nav=None, *, scene_id=1, servo=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.teleop = Teleop(model)
        self.task = PickPlace(model)
        self.nav = nav
        self.servo = servo
        self.pending = deque()
        self.scene_id = scene_id
        self.reset()

    def reset(self):
        if self.servo:
            self.servo.cancel()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.boxes = set_layout(self.data, self.scene_id)
        self.obstacles = self.boxes + TABLES
        mujoco.mj_forward(self.model, self.data)
        self.pending.clear()
        self.mode = "manual"
        self.message = "等待操作"
        self.in_contact = False
        self.count = 0
        self.goal = None
        self.station = "pick"
        self.planner = None
        self.requested = "astar"
        self.fault = None
        self.fallback_reason = None
        self.astar = None
        self.carrying = False
        self.task.reset()
        self.command_id = uuid4().hex
        self.agent_action = None
        self.agent_preview = None
        self.quiet_ticks = 0
        self.release_until = 0
        self.place_yaw = None
        self.retreat_goal = None
        self.retreat_yaw = None
        self.selected_target = None
        self.arm_recovery_pending = False
        self.arm_recovering = False
        self.arm_recovery_from = None
        self.arm_recovery_started = None
        self.arm_recovery_duration = 2.4

    def stop(self, message):
        if self.mode == "s0":
            self.servo.cancel()
        self.pending.clear()
        self.retreat_goal = None
        self.mode = "manual"
        # Hold the arm and chassis without releasing any existing pad preload.
        self.data.ctrl[:9] = self.data.qpos[:9]
        self.message = message

    def _cancel_arm_recovery(self):
        self.arm_recovery_pending = False
        self.arm_recovering = False
        self.arm_recovery_from = None
        self.arm_recovery_started = None

    def _start_arm_recovery(self):
        if not self.arm_recovery_pending:
            return
        self.arm_recovery_from = self.data.qpos[3:9].copy()
        self.arm_recovery_started = self.data.time
        self.arm_recovery_pending = False
        self.arm_recovering = True

    def _step_arm_recovery(self):
        if not self.arm_recovering:
            return
        elapsed = max(0.0, self.data.time - self.arm_recovery_started)
        fraction = min(1.0, elapsed / self.arm_recovery_duration)
        smooth = fraction * fraction * (3 - 2 * fraction)
        home = self.model.key("home").ctrl[3:9]
        self.data.ctrl[3:9] = self.arm_recovery_from + smooth * (home - self.arm_recovery_from)
        if fraction >= 1.0:
            self.data.ctrl[3:9] = home
            self.arm_recovering = False
            self.arm_recovery_from = None
            self.arm_recovery_started = None

    @property
    def ready(self):
        """A stable decision boundary, including the task's post-release scoring window."""
        return (
            self.mode == "manual"
            and not self.pending
            and self.quiet_ticks >= 5
            and (self.data.time >= self.release_until or self.task.success or bool(self.fault))
        )

    def _check_agent(self, expected_id):
        if expected_id != self.command_id:
            raise ValueError("控制已被接管，丢弃过期决策")
        if not self.ready or self.task.success or self.fault:
            raise ValueError("当前状态不允许执行模型动作")

    @property
    def grasp_ready(self):
        return bool(self.servo and self.ready and not self.task.held and not self.task.lifted
                    and not self.fault and self.servo.docked(self.data))

    @property
    def release_aligned(self):
        if not (self.servo and self.task.held and self.task.lifted):
            return False
        obj = self.data.geom(self.task.target)
        rotation = obj.xmat.reshape(3, 3)
        if self.task.box:
            extent = abs(rotation) @ self.task.size
        else:
            axis = rotation[:, 2]
            extent = (
                self.task.size[1] * abs(axis)
                + self.task.size[0] * np.sqrt(np.maximum(0, 1 - axis**2))
            )
        margin = np.array(INNER) / 2 - 0.01
        return bool(np.all(abs(obj.xpos[:2] - BASKET[:2]) + extent[:2] <= margin))

    def _place_goal(self):
        # Keep the base at the safe dock line. When arm recovery will return the
        # joints to home (centered on y=0), dock directly at the basket centre;
        # otherwise offset laterally for the held object's offset.
        if self.arm_recovery_pending or self.arm_recovering:
            return DOCKS["place"]
        object_offset = self.data.geom(self.task.target).xpos[:2] - self.data.qpos[:2]
        return (DOCKS["place"][0], BASKET[1] + float(object_offset[1]))

    def _start_post_grasp_retreat(self):
        self.servo.cancel()
        self.carrying = True
        yaw = self.data.qpos[2]
        direction = np.array([np.cos(yaw), np.sin(yaw)])
        start = self.data.qpos[:2].copy()
        distance = POST_GRASP_RETREAT
        goal = None
        while distance >= 0.05:
            candidate = start - distance * direction
            samples = np.linspace(start, candidate, max(2, int(distance / 0.025) + 1))
            if all(valid_goal(*point, self.obstacles) for point in samples[1:]):
                goal = candidate
                break
            distance -= 0.025
        if goal is None:
            self._schedule_arm_recovery_after_grasp()
            return
        self.retreat_goal = goal
        self.retreat_yaw = float(self.data.ctrl[2])
        self.mode = "retreat"
        self.message = "S0 已夹稳，正在稍微后退以避开桌面物体"

    def _schedule_arm_recovery_after_grasp(self):
        self.servo.cancel()
        self.mode = "manual"
        self.carrying = True
        self.arm_recovery_pending = True
        self.message = "S0 已夹稳并稍微后退，夹爪保持闭合；放置导航开始时将平滑收回机械臂"

    def _check_grasp(self, action, target, fine, station, expected_id):
        if action == "grasp":
            if not self.grasp_ready:
                raise ValueError("S0 未就绪，请先导航至抓取停靠点并张开夹爪")
            if fine or station is not None:
                raise ValueError("S0 抓取指令格式无效")
            if target is None and expected_id is None:
                return
            Target.parse(target)
        elif target is not None:
            raise ValueError("仅 S0 抓取接受语义目标")
        elif (
            self.servo
            and expected_id is not None
            and not self.task.lifted
            and (action != "nav" or station != "pick" or self.grasp_ready)
        ):
            raise ValueError("抓取前智能体只能导航到抓取停靠点或调用 S0")

    def preview(self, action, fine=False, station=None, *, expected_id, agent_model=None, target=None):
        """Publish a display-only click sequence without accepting a motion."""
        self._check_agent(expected_id)
        self._check_grasp(action, target, fine, station, expected_id)
        if action not in MOTIONS and action not in GRIP and action not in ("nav", "grasp"):
            raise ValueError("没有对应的动作按钮")
        if action == "nav" and station not in DOCKS:
            raise ValueError("未知停靠点")
        self.agent_preview = {
            "id": uuid4().hex, "action": action, "fine": fine,
            "station": station, "model": agent_model,
            "target": target,
        }
        return self.agent_preview["id"]

    def command(self, action, fine=False, point=None, station=None, planner="astar", scene_id=None,
                expected_id=None, agent_model=None, preview_id=None, target=None):
        # Check and accept on the simulation thread. A human command, even stop/reset,
        # invalidates an outstanding decision. Internal navigation transitions do not.
        if expected_id is not None or preview_id is not None:
            self._check_agent(expected_id)
        self._check_grasp(action, target, fine, station, expected_id)
        if preview_id is not None:
            preview = self.agent_preview
            if not preview or preview["id"] != preview_id:
                raise ValueError("点击预览已失效，丢弃过期决策")
            if (action, fine, station, target) != (
                preview["action"], preview["fine"], preview["station"], preview["target"]
            ):
                raise ValueError("指令与点击预览不一致")
        if action == "grasp":
            chosen = self.servo.target if target is None and expected_id is None else Target.parse(target)
            self.selected_target = chosen
            self.servo.start(chosen)
            self.mode = "s0"
            self.message = f"S0 抓取{chosen.label}"
            self.place_yaw = turn_delta(self.data.qpos[2] + np.pi, self.data.qpos[2])
            self.count += 1
        else:
            self._command(action, fine, point, station, planner, scene_id)
        self.agent_preview = None
        self.command_id = uuid4().hex
        self.agent_action = {"action": action, "fine": fine} if expected_id is not None else None
        if self.agent_action and target is not None:
            self.agent_action["target"] = target
        if self.agent_action and agent_model:
            self.agent_action["model"] = agent_model
        self.quiet_ticks = 0
        return self.command_id

    def _command(self, action, fine, point, station, planner, scene_id):
        if action == "scene":
            layout_boxes(scene_id)
            self.scene_id = scene_id
            self.reset()
            return
        if action == "reset":
            self.reset()
            return
        if action == "stop":
            self._cancel_arm_recovery()
            self.stop("已停止")
            return
        if action == "nav":
            if planner not in ("auto", "nav", "astar"):
                raise ValueError("导航方式应为 auto、nav 或 astar")
            if planner == "nav" and self.nav is None:
                raise ValueError("未加载 Nav 权重，请选择 A*")
            if station is None:
                station = (
                    "place"
                    if self.task.held or (point is not None and tuple(point) == DOCKS["place"])
                    else "pick"
                )
            if station not in DOCKS:
                raise ValueError("未知停靠点")
            use_place_dock = point is None and station == "place"
            if point is None:
                point = (
                    self._place_goal()
                    if use_place_dock and self.servo and self.task.held
                    else DOCKS[station]
                )
            if len(point) != 2 or not valid_goal(*point, self.obstacles):
                raise ValueError("请在远离障碍物和桌面的空地选点")
            if self.task.held and not self.task.lifted:
                raise ValueError("请先抬起物体再导航")
            self.requested = planner
            self.fault = None
            self.stop("正在导航")
            self.station = station
            self.carrying = self.task.held
            self.goal = point
            self.fallback_reason = None
            self.astar = None
            if planner == "astar" or self.nav is None:
                self._start_astar(None if planner == "astar" else "无模型权重")
                if self.mode == "manual":
                    raise ValueError(self.message)
                self.count += 1
                return
            self.planner = "nav"
            dx, dy = np.subtract(point, self.data.qpos[:2])
            if self.carrying and np.hypot(dx, dy) > 0.1:
                # Stow the arm before turning around at the pick dock.
                self.mode = "turn"
                self.message = "保持夹持，原地转向"
                self.bearing = self.place_yaw if self.place_yaw is not None else atan2(dy, dx)
                self.turn_end = self.data.time + 5
            else:
                self._start_nav()
        elif action in MOTIONS or action in GRIP:
            self._cancel_arm_recovery()
            self.fault = None
            if self.mode != "manual":
                self.stop("已切换到手动")
            if len(self.pending) >= 150:
                raise ValueError("请等待当前动作完成")
            if action in MOTIONS:
                key, duration = MOTIONS[action]
                if fine:
                    duration *= 0.25 if action in "ECADQZ" else 0.2
                ticks = ceil(duration / DT)
                self.pending.extend([(key, duration / ticks)] * ticks)
            else:
                self.pending.append((action, fine))
            self.message = "手动控制"
        else:
            raise ValueError("未知指令")
        self.count += 1

    def _manual(self):
        key, value = self.pending[0]
        if key in GRIP:
            gap = self.data.ctrl[9]
            if key in ("open", "close"):
                goal = GRIP[key]
            else:
                goal = np.clip(gap + GRIP[key] * (0.2 if value else 1), 0, 0.055)
            # Expand once at execution so queued clicks accumulate correctly.
            ticks = max(1, ceil(abs(goal - gap) / (0.12 * DT)))
            self.pending.popleft()
            self.pending.extendleft(
                (None, g) for g in np.linspace(goal, gap, ticks, endpoint=False)
            )
            key, value = self.pending[0]
        self.pending.popleft()
        if key is None:
            self.data.ctrl[9:11] = value
        else:
            self.teleop.update(self.data, {key}, None, value)

    def _fail(self, message, fault="Failed"):
        self._cancel_arm_recovery()
        self.stop(message)
        self.fault = fault

    def _start_astar(self, reason):
        if self.requested == "nav":
            self._fail(reason)
            return
        self.stop("正在规划")
        self.fallback_reason = reason
        self.planner = "astar"
        final_yaw = (
            self.place_yaw
            if self.servo and self.carrying and self.station == "place" and self.place_yaw is not None
            else None
        )
        self.astar = AStar(
            self.data, self.goal, self.station, self.boxes, DT, final_yaw=final_yaw
        )
        if not self.astar.path:
            self._fail("A* 未找到安全路线，请调整位置或目标")
            return
        self.mode = "astar"
        self.message = f"{reason}，A* 接管" if reason else "A* 导航中"

    def _start_nav(self):
        self.best_error = float("inf")
        self.last_progress = self.data.time
        self.nav.start(self.data, *self.goal, station=self.station, carry=self.carrying)
        self.mode = "nav"
        self.message = "正在导航"

    def _policy_step(self):
        d = self.data
        status = self.nav.step(d)
        if status == "arrived":
            return status
        if status == "timeout":
            self._start_astar("Nav 超时")
            return
        if self.requested == "nav":
            return
        # Include heading so turning at the destination counts as progress.
        yaw = heading(self.goal, self.station)
        error = dist(d.qpos[:2], self.goal) + 0.2 * abs(turn_delta(yaw, d.qpos[2]))
        if error < self.best_error - 0.025:
            self.best_error = error
            self.last_progress = d.time
        elif d.time - self.last_progress > 3:
            self._start_astar("Nav 停滞")
            return
        # Intervene before the footprint reaches an obstacle, while there is room
        # to replan. Moving away from a table after grasping must remain possible.
        gap = clearance(*d.qpos[:2], self.obstacles)
        future = clearance(*(d.qpos[:2] + 0.12 * d.qvel[:2]), self.obstacles)
        if future < CLEARANCE and future < gap - 0.005:
            self._start_astar("前方空间不足")

    def _navigate(self):
        if self.carrying and not self.task.held:
            self._fail("物体滑落，导航已停止")
            return
        if self.mode == "retreat":
            d = self.data
            delta = self.retreat_goal - d.ctrl[:2]
            distance = np.linalg.norm(delta)
            d.ctrl[2] = self.retreat_yaw
            if distance <= 0.005 and dist(d.qpos[:2], self.retreat_goal) <= 0.015:
                d.ctrl[:2] = self.retreat_goal
                self.retreat_goal = None
                self._schedule_arm_recovery_after_grasp()
            elif distance > 1e-8:
                d.ctrl[:2] += delta / distance * min(0.25 * DT, distance)
            return
        if self.arm_recovery_pending and self.carrying and self.station == "place":
            self._start_arm_recovery()
        if self.mode == "turn":
            d = self.data
            delta = turn_delta(self.bearing, d.ctrl[2])
            d.ctrl[2] += np.clip(delta, -DT, DT)
            if abs(delta) < 0.01 and abs(d.ctrl[2] - d.qpos[2]) < 0.01:
                self._start_nav()
            elif d.time > self.turn_end:
                self._start_astar("转向超时")
            return
        if self.mode in ("nav", "astar"):
            result = self._policy_step() if self.mode == "nav" else self.astar.step(self.data, DT)
            if result == "timeout":
                self._fail("A* 导航超时，请手动调整或重新选点")
            elif result == "arrived":
                if self.carrying:
                    self.stop("已到达，保持夹持")
                    return
                self.stop("正在调整末端初姿")
                self.mode = "settle"
                self.settle_end = self.data.time + 4
        if self.mode == "settle":
            # Slew to the same arm pose used for the terminal FK, relative to the actual base.
            home = self.model.key("home").ctrl[3:9]
            arm = self.data.ctrl[3:9]
            arm += np.clip(home - arm, -DT, DT)
            align = self.servo and self.station == "pick" and tuple(self.goal) == DOCKS["pick"]
            if align:
                self.servo.align(self.data)
            if align and self.servo.docked(self.data):
                self.mode = "manual"
                self.message = "已到达，S0 抓取已就绪"
            elif not align and np.max(np.abs(self.data.qpos[3:9] - home)) < 0.004:
                self.mode = "manual"
                self.message = "已到达，手动控制已就绪"
            elif self.data.time >= self.settle_end:
                self._fail("初姿调整超时，请手动调整")

    def tick(self):
        if self.mode == "s0":
            try:
                self.servo.control(self.teleop, self.data)
            except (ValueError, RuntimeError) as exc:
                self._fail(str(exc))
        elif self.mode != "manual":
            self._navigate()
        elif self.pending:
            self._manual()
        self._step_arm_recovery()
        d, m = self.data, self.model
        for _ in range(round(DT / m.opt.timestep)):
            mujoco.mj_step(m, d)
            # The payload still touches the tabletop while the fingers close.
            carrying = self.mode not in ("manual", "s0")
            contact = bool(d.ncon and self.task.collision(d, carrying=carrying))
            # Allow a manual step away from an existing contact.
            if contact and (not self.in_contact or self.mode != "manual"):
                self._fail("检测到碰撞，已停止", "Collision")
            self.in_contact = contact
        mujoco.mj_forward(m, d)
        previously_missed = self.task.missed
        was_held = self.task.held
        self.task.update(d)
        if self.mode == "s0":
            try:
                if self.servo.complete(d, self.task):
                    self._start_post_grasp_retreat()
            except ValueError as exc:
                self._fail(str(exc))
        if was_held and self.task.lifted and not self.task.held:
            self.release_until = d.time + 2.0
        if self.task.missed and not previously_missed and not self.fault:
            self._fail("物体落在篮外，请重新抓取或重置")
        # Queue exhaustion only means the last servo target has been sent.
        if self.mode == "manual" and not self.pending and np.max(np.abs(d.qvel[:11])) < 0.015:
            self.quiet_ticks += 1
        else:
            self.quiet_ticks = 0

    def state(self):
        d = self.data
        return {
            "command_id": self.command_id,
            "agent_action": self.agent_action,
            "agent_preview": self.agent_preview,
            "grasp_mode": "s0" if self.servo else "direct",
            "grasp_ready": self.grasp_ready,
            "release_aligned": self.release_aligned,
            "arm_recovery_pending": self.arm_recovery_pending,
            "arm_recovering": self.arm_recovering,
            "target": vars(self.selected_target).copy() if self.selected_target else None,
            "target_label": (
                self.selected_target.label
                if self.selected_target
                else ("颜色不同的物体" if self.servo else "橙色圆柱")
            ),
            "s0_colors": list(COLORS) if self.servo else None,
            "s0_shapes": list(SHAPES) if self.servo else None,
            "ready": self.ready,
            "scene_id": self.scene_id,
            "task_status": "Success"
            if self.task.success
            else self.fault or ("Place" if self.task.lifted and not self.task.missed else "Pick"),
            "base": d.qpos[:3].tolist(),
            "tip": d.body("gripper").xpos.tolist(),
            "object": d.geom(self.task.target).xpos.tolist(),
            "gap": float(d.qpos[9:11].sum()),
            "goal": self.goal,
            "station": self.station,
            "planner": self.planner,
            "fallback_reason": self.fallback_reason,
            "path": self.astar.path[self.astar.index :] if self.mode == "astar" else [],
            "phase": self.task.phase,
            "held": self.task.held,
            "lifted": self.task.lifted,
            "in_basket": self.task.inside,
            "success": self.task.success,
            "mode": self.mode,
            "message": self.message,
            "count": self.count,
            "time": d.time,
            "busy": bool(self.pending),
            "nav": self.nav.update if self.nav else None,
        }
