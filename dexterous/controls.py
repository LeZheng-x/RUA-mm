"""Dual-arm 6-DoF Cartesian IK and Wuji Hand 2 synergy controls for Marvin M6."""

import glfw
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from dexterous.model import FINGER_NAMES, SIDE_PREFIX, SIDES, hand_joint_names, hand_synergy, palm_body_name

GUIDE = """RUA 双臂灵巧手键盘控制 | 点击仿真窗口，Tab 切换左/右臂，短按微调，长按连续移动
  切换手臂  Tab 左臂 / 右臂
  末端位移  E / C 前、后 (+X/-X)   A / D 左、右 (+Y/-Y)   Q / Z 上、下 (+Z/-Z)
  末端旋转  T / Y 滚转 ±X          U / I 俯仰 ±Y          O / P 偏航 ±Z
  灵巧手    F 张开 / G 合拢
  控制      空格 保持当前姿态   Home 恢复初始姿态   F8 显示/隐藏提示"""

OVERLAY = (
    mujoco.mjtFont.mjFONT_NORMAL,
    mujoco.mjtGridPos.mjGRID_TOPLEFT,
    (
        "Switch arm\nEE forward / back\nEE left / right\nEE up / down\n"
        "Roll / Pitch / Yaw\nHand open / close\nHold / Reset\nKey guide"
    ),
    "Tab\nE / C\nA / D\nQ / Z\nT Y / U I / O P\nF / G\nSpace / Home\nF8",
)

TRANSLATE = [(ord(a), ord(b)) for a, b in ("EC", "AD", "QZ")]
ROTATE = [(ord(a), ord(b)) for a, b in ("TY", "UI", "OP")]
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
MOTION_KEYS = {key for pair in (*TRANSLATE, *ROTATE) for key in pair} | {ord("F"), ord("G")}
VIS_KEYS = {ord(key): i for i, (_, _, key) in enumerate(mujoco.mjVISSTRING) if key}


class Keyboard:
    """Read only the MuJoCo viewer window for dual-arm tabletop teleoperation."""

    def __init__(self):
        self.viewer = None
        self.window = None
        self.taps = set()
        self.pressed = set()
        self.show_guide = True
        self.action = None
        self.blocked = set()
        self.active_arm = "right"

    def on_key(self, key):
        window = glfw.get_current_context()
        if not window or self.viewer is None:
            return
        self.window = window
        if any(glfw.get_key(window, k) for k in MODIFIERS):
            return
        if key == glfw.KEY_F8:
            self.show_guide = not self.show_guide
        elif key == glfw.KEY_TAB:
            self.active_arm = "left" if self.active_arm == "right" else "right"
            print(f"当前控制手臂 · {'左臂 (L)' if self.active_arm == 'left' else '右臂 (R)'}", flush=True)
        elif key in (glfw.KEY_SPACE, glfw.KEY_HOME):
            self.action = key
        elif key in MOTION_KEYS:
            if key in VIS_KEYS:
                self.viewer.opt.flags[VIS_KEYS[key]] ^= 1
            self.taps.add(key)
            self.pressed.add(key)

    def read(self):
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
    return np.array([int(plus in keys) - int(minus in keys) for plus, minus in pairs], dtype=np.float64)


class DualArmTeleop:
    """7-DoF damped-least-squares 6D EE IK + 20-DoF Wuji Hand 2 synergy controller."""

    EE_SPEED = 0.14  # m/s
    EE_ROT_SPEED = 0.85  # rad/s
    HAND_SPEED = 1.4  # closure units/s (0 -> 1 in ~0.71s)

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.target = mujoco.MjData(model)
        self.qadr = model.jnt_qposadr[model.actuator_trnid[:, 0]]

        self.arms: dict[str, dict] = {}
        self.hands: dict[str, dict] = {}
        self.sensors: dict[str, dict[str, int]] = {}
        self.closure = {"left": 0.0, "right": 0.0}

        home_data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, home_data, model.key("home").id)
        mujoco.mj_forward(model, home_data)

        for side in SIDES:
            tag = "L" if side == "left" else "R"
            arm_acts = np.array([model.actuator(f"Joint{i}_{tag}").id for i in range(1, 8)])
            arm_jids = model.actuator_trnid[arm_acts, 0]
            arm_dofs = model.jnt_dofadr[arm_jids]
            arm_qadr = model.jnt_qposadr[arm_jids]
            site_id = model.site(f"{side}_grasp").id
            palm_id = model.body(palm_body_name(side)).id

            self.arms[side] = {
                "act": arm_acts,
                "dofs": arm_dofs,
                "qadr": arm_qadr,
                "site": site_id,
                "palm": palm_id,
                "home_q": home_data.ctrl[arm_acts].copy(),
                "home_rot": home_data.body(palm_id).xmat.reshape(3, 3).copy(),
                "lo": model.actuator_ctrlrange[arm_acts, 0].copy(),
                "hi": model.actuator_ctrlrange[arm_acts, 1].copy(),
            }

            hand_acts = np.array([model.actuator(name).id for name in hand_joint_names(side)])
            self.hands[side] = {
                "act": hand_acts,
                "lo": model.actuator_ctrlrange[hand_acts, 0].copy(),
                "hi": model.actuator_ctrlrange[hand_acts, 1].copy(),
            }

            side_sensors = {}
            for fname in (*FINGER_NAMES, "palm"):
                sid = model.sensor(f"{side}_{fname}_touch").id
                side_sensors[fname] = int(model.sensor_adr[sid])
            self.sensors[side] = side_sensors

        # Map each official Wuji Hand 2 body ID -> (side, channel) for accurate full-finger contact force readout.
        self._body_tactile: dict[int, tuple[str, str]] = {}
        finger_tokens = (
            ("thumb", "thumb"),
            ("index", "index_finger"),
            ("middle", "middle_finger"),
            ("ring", "ring_finger"),
            ("pinky", "pinky"),
        )
        palm_tokens = (
            "wrist", "mount", "palm_cover", "midpalm_cover",
            "thenar_cover", "hypothenar_cover", "adductor_pollicis_cover",
        )
        for b_id in range(1, model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            for side in SIDES:
                p = SIDE_PREFIX[side] + "_"
                if not name.startswith(p):
                    continue
                suffix = name[len(p):]
                if any(tok in suffix for tok in palm_tokens):
                    self._body_tactile[b_id] = (side, "palm")
                else:
                    for ch, tok in finger_tokens:
                        if suffix.startswith(tok):
                            self._body_tactile[b_id] = (side, ch)
                            break

        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self._cforce = np.zeros(6, dtype=np.float64)

    def reset(self):
        self.closure = {"left": 0.0, "right": 0.0}

    def sync_from_data(self, data: mujoco.MjData):
        """Estimate current hand closure from actuator targets after a manual hold."""
        span = np.maximum(np.abs(hand_synergy(1.0) - hand_synergy(0.0)), 1e-6)
        open_q = hand_synergy(0.0)
        for side in SIDES:
            acts = self.hands[side]["act"]
            q = data.ctrl[acts]
            flex_idx = [4, 6, 8, 10, 12, 14, 16, 18]
            ratio = np.mean((q[flex_idx] - open_q[flex_idx]) / span[flex_idx])
            self.closure[side] = float(np.clip(ratio, 0.0, 1.0))

    def commanded_ee(self, data: mujoco.MjData, side: str) -> np.ndarray:
        """Forward kinematics of the commanded grasp pocket position."""
        self.target.qpos[self.qadr] = data.ctrl
        mujoco.mj_kinematics(self.model, self.target)
        return self.target.site(self.arms[side]["site"]).xpos.copy()

    def ee_rpy_deg(self, data: mujoco.MjData, side: str) -> list[float]:
        """Current palm orientation delta relative to home grasp posture, in world RPY degrees."""
        info = self.arms[side]
        R_cur = data.body(info["palm"]).xmat.reshape(3, 3)
        R_rel = R_cur @ info["home_rot"].T
        rpy = Rotation.from_matrix(R_rel).as_euler("xyz", degrees=True)
        return [round(float(v), 1) for v in rpy]

    def move_ee(
        self,
        data: mujoco.MjData,
        side: str,
        velocity_xyz: np.ndarray,
        dt: float,
        angular_rpy: np.ndarray | None = None,
    ) -> None:
        """Integrate world-frame 6D EE twist (translation + 3-axis rotation) via 7-DoF DLS IK."""
        info = self.arms[side]
        model, target = self.model, self.target
        target.qpos[self.qadr] = data.ctrl
        mujoco.mj_kinematics(model, target)
        mujoco.mj_comPos(model, target)

        vel = np.asarray(velocity_xyz, dtype=np.float64)
        rot = np.zeros(3, dtype=np.float64) if angular_rpy is None else np.asarray(angular_rpy, dtype=np.float64)
        twist = np.r_[vel, rot]

        mujoco.mj_jacSite(model, target, self.jacp, self.jacr, info["site"])
        J = np.vstack([self.jacp[:, info["dofs"]], self.jacr[:, info["dofs"]]])
        Jpinv = J.T @ np.linalg.solve(J @ J.T + 0.03**2 * np.eye(6), np.eye(6))
        null = (np.eye(7) - Jpinv @ J) @ (0.4 * (info["home_q"] - data.ctrl[info["act"]]))
        dq = Jpinv @ twist + null
        dq /= max(1.0, float(np.max(np.abs(dq))) / 1.8)

        cur = data.ctrl[info["act"]]
        margin = 0.02
        lo, hi = info["lo"] + margin, info["hi"] - margin
        dist = np.where(dq > 0, hi - cur, cur - lo)
        time_to_limit = np.full_like(dq, np.inf)
        np.divide(dist, np.abs(dq), out=time_to_limit, where=np.abs(dq) > 1e-8)
        step = min(dt, max(0.0, float(time_to_limit.min())))
        new_q = np.clip(cur + dq * step, info["lo"], info["hi"])

        # Enforce Marvin M6 wrist cone constraint: |j7| <= min(90, 110.5 - 1.025 * |j6|) deg.
        j6_deg = abs(np.rad2deg(new_q[5]))
        max_j7 = np.deg2rad(max(0.0, min(90.0, 110.5 - 1.025 * j6_deg)))
        new_q[6] = np.clip(new_q[6], -max_j7, max_j7)
        data.ctrl[info["act"]] = new_q

    def set_hand_closure(self, data: mujoco.MjData, side: str, closure: float) -> None:
        """Apply scalar closure in [0.0 (open), 1.0 (closed)] to all 20 Wuji Hand 2 actuators."""
        c = float(np.clip(closure, 0.0, 1.0))
        self.closure[side] = c
        info = self.hands[side]
        data.ctrl[info["act"]] = np.clip(hand_synergy(c), info["lo"], info["hi"])

    def tactile(self, data: mujoco.MjData, side: str) -> dict[str, float]:
        """Read live contact normal force (Newtons) for all 5 Wuji Hand 2 fingers and palm."""
        forces = {name: float(data.sensordata[adr]) for name, adr in self.sensors[side].items()}
        bodies = self.model.geom_bodyid
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = int(bodies[c.geom1]), int(bodies[c.geom2])
            m1 = self._body_tactile.get(b1)
            m2 = self._body_tactile.get(b2)
            # Ignore internal self-contacts within the same hand.
            if (m1 and m1[0] == side) and (m2 and m2[0] == side):
                continue
            target = m1 if (m1 and m1[0] == side) else (m2 if (m2 and m2[0] == side) else None)
            if target is not None:
                mujoco.mj_contactForce(self.model, data, i, self._cforce)
                forces[target[1]] += max(0.0, float(self._cforce[0]))
        return {name: round(val, 2) for name, val in forces.items()}

    def update(self, data: mujoco.MjData, keys, action, dt: float, arm: str = "right") -> None:
        if action == glfw.KEY_HOME:
            now = data.time
            mujoco.mj_resetDataKeyframe(self.model, data, self.model.key("home").id)
            data.time = now
            self.reset()
            mujoco.mj_forward(self.model, data)
            return
        if action == glfw.KEY_SPACE:
            np.clip(data.qpos[self.qadr], *self.model.actuator_ctrlrange.T, out=data.ctrl)
            self.sync_from_data(data)
            return
        if not keys:
            return

        direction = axes(keys, TRANSLATE)
        rotation = axes(keys, ROTATE)
        if direction.any() or rotation.any():
            self.move_ee(data, arm, direction * self.EE_SPEED, dt, rotation * self.EE_ROT_SPEED)
        grip = int(ord("G") in keys) - int(ord("F") in keys)
        if grip:
            self.set_hand_closure(data, arm, self.closure[arm] + grip * self.HAND_SPEED * dt)


Teleop = DualArmTeleop
