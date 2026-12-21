"""Keyboard driving and Cartesian control for the Z1 Tracer."""

import glfw
import mujoco
import numpy as np

GUIDE = """GeoPT 键盘控制 | 先点击仿真窗口，短按微调，长按连续移动，松开保持目标
  底盘    ↑ / ↓ 前进、后退    ← / → 左转、右转（可同时前进和转弯）
  末端    E / C 前、后        A / D 左、右        Q / Z 上、下
  姿态    T / Y 滚转 ±        U / I 俯仰 ±        O / P 偏航 ±
  末端平移与旋转均以底盘为参考，X 向前、Y 向左、Z 向上。
  空格 停在当前姿态    Home 恢复初始姿态    F8 显示或隐藏按键提示
  F / G 张开、合拢夹爪    关闭窗口退出。"""

OVERLAY = (
    mujoco.mjtFont.mjFONT_NORMAL,
    mujoco.mjtGridPos.mjGRID_TOPLEFT,
    (
        "Drive / Turn\nTool forward / back\nTool left / right\nTool up / down\n"
        "Roll / Pitch / Yaw\nOpen / Close\nHold / Reset\nKey guide"
    ),
    "Up Down / Left Right\nE / C\nA / D\nQ / Z\nT Y / U I / O P\nF / G\nSpace / Home\nF8",
)

DRIVE = ((glfw.KEY_UP, glfw.KEY_DOWN), (glfw.KEY_LEFT, glfw.KEY_RIGHT))
TOOL = [(ord(a), ord(b)) for a, b in ("EC", "AD", "QZ", "TY", "UI", "OP")]
MODIFIERS = (
    glfw.KEY_LEFT_CONTROL,
    glfw.KEY_RIGHT_CONTROL,
    glfw.KEY_LEFT_ALT,
    glfw.KEY_RIGHT_ALT,
    glfw.KEY_LEFT_SHIFT,
    glfw.KEY_RIGHT_SHIFT,
    glfw.KEY_LEFT_SUPER,
    glfw.KEY_RIGHT_SUPER,
)
MOTION_KEYS = {key for pair in (*DRIVE, *TOOL) for key in pair} | {ord("F"), ord("G")}
# The passive viewer applies visualization shortcuts before calling key_callback.
VIS_KEYS = {ord(key): i for i, (_, _, key) in enumerate(mujoco.mjVISSTRING) if key}


class Keyboard:
    """Read only the viewer window. Poll held keys and retain taps between frames."""

    def __init__(self):
        self.viewer = None
        self.window = None
        self.taps = set()
        self.pressed = set()
        self.show_guide = True
        self.action = None
        self.blocked = set()

    def on_key(self, key):
        # Called on the GLFW render thread with the viewer lock held.
        window = glfw.get_current_context()
        if not window or self.viewer is None:
            return
        self.window = window
        if any(glfw.get_key(window, k) for k in MODIFIERS):
            return
        if key == glfw.KEY_F8:
            self.show_guide = not self.show_guide
        elif key in (glfw.KEY_SPACE, glfw.KEY_HOME):
            self.action = key
        elif key in MOTION_KEYS:
            # MuJoCo has already toggled the corresponding visualization.
            if key in VIS_KEYS:
                self.viewer.opt.flags[VIS_KEYS[key]] ^= 1
            self.taps.add(key)
            self.pressed.add(key)

    def read(self):
        """Call under viewer.lock(), which also serializes event handling and close."""
        held = {k for k in self.pressed if glfw.get_key(self.window, k)}
        self.pressed = held
        self.blocked.intersection_update(held)
        active = (held | self.taps) - self.blocked
        self.taps.clear()
        action, self.action = self.action, None
        if action is not None or (self.window and glfw.get_key(self.window, glfw.KEY_SPACE)):
            self.blocked.update(held)
            active.clear()
        return active, action


def axes(keys, pairs):
    return np.array([int(plus in keys) - int(minus in keys) for plus, minus in pairs])


class Teleop:
    """Integrate keyboard targets without overwriting idle MuJoCo control sliders."""

    def __init__(self, model):
        self.model = model
        self.target = mujoco.MjData(model)
        self.qadr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.base = [model.actuator(f"base_{axis}").id for axis in "xyz"]
        self.fingers = [model.actuator(f"finger_{side}").id for side in ("left", "right")]
        self.arm = [model.actuator(f"joint{i}").id for i in range(1, 7)]
        self.dofs = model.jnt_dofadr[model.actuator_trnid[self.arm, 0]]
        self.tip = model.body("gripper").id
        self.jac = np.zeros((6, model.nv))

    def update(self, data, keys, action, dt):
        model = self.model
        if action == glfw.KEY_HOME:
            # Reset the pose without rewinding the LiDAR timestamps.
            now = data.time
            mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
            data.time = now
            mujoco.mj_forward(model, data)
            return
        if action == glfw.KEY_SPACE:
            np.clip(data.qpos[self.qadr], *model.actuator_ctrlrange.T, out=data.ctrl)
            return
        if not keys:
            return

        forward, turn = axes(keys, DRIVE)
        if forward or turn:
            yaw = data.joint("base_z").qpos[0]
            velocity = np.array([0.45 * forward * np.cos(yaw), 0.45 * forward * np.sin(yaw), turn])
            data.ctrl[self.base] += velocity * dt

        grip = int(ord("F") in keys) - int(ord("G") in keys)
        data.ctrl[self.fingers] += grip * 0.12 * dt
        twist = axes(keys, TOOL)
        if twist.any():
            self.move_tip(data, twist, dt)
        np.clip(data.ctrl, *model.actuator_ctrlrange.T, out=data.ctrl)

    def commanded_tip(self, data):
        """Forward kinematics of the servo targets, before actuator lag."""
        self.target.qpos[self.qadr] = data.ctrl
        mujoco.mj_kinematics(self.model, self.target)
        return self.target.body(self.tip).xpos

    def move_tip(self, data, twist, dt):
        """Integrate a normalized translation and rotation in the base frame."""
        model, target = self.model, self.target
        self.commanded_tip(data)
        mujoco.mj_comPos(model, target)
        mujoco.mj_jacBody(model, target, self.jac[:3], self.jac[3:], self.tip)
        rotation = target.body("base_link_z").xmat.reshape(3, 3)
        velocity = np.r_[rotation @ twist[:3] * 0.12, rotation @ twist[3:] * 0.6]
        jac = self.jac[:, self.dofs]
        # Damped least squares bounds the response near a singularity.
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.025**2 * np.eye(6), velocity)
        dq /= max(1.0, np.max(np.abs(dq)) / 1.5)
        # Stop at the first joint limit to avoid changing the requested direction.
        low, high = model.actuator_ctrlrange[self.arm].T
        distance = np.where(dq > 0, high - data.ctrl[self.arm], data.ctrl[self.arm] - low)
        time_to_limit = np.full_like(dq, np.inf)
        np.divide(distance, np.abs(dq), out=time_to_limit, where=np.abs(dq) > 1e-8)
        data.ctrl[self.arm] += dq * min(dt, max(0, time_to_limit.min()))
