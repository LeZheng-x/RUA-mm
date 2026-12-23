"""Contact-based tabletop dexterous grasping evaluation for Marvin M6 + Wuji Hand 2."""

import mujoco
import numpy as np

from grasp.scene import (
    OBJECT_SLOTS,
    TABLE,
    TOP,
    TRAY_DEPTH,
    TRAY_INNER,
    SceneSpec,
)
from model import SIDES

LIFT_THRESHOLD = 0.08  # 8 cm above tabletop start height
STABLE_DURATION = 0.5  # seconds of steady hold / tray rest required


class TabletopGrasp:
    """Evaluate multi-finger grasp, lift, optional tray placement, and arm collisions."""

    def __init__(self, model: mujoco.MjModel, scene: SceneSpec):
        self.model = model
        self.bodies = model.geom_bodyid
        self.table_geoms = {
            model.geom(name).id
            for name in ("floor", "table_top", "table_leg0", "table_leg1", "table_leg2", "table_leg3")
        }

        # Separate non-hand arm links (for hard collision checks) from hand contact bodies.
        self.arm_bodies = set()
        self.hand_bodies = {side: set() for side in SIDES}
        self.thumb_bodies = {side: set() for side in SIDES}
        self.other_finger_bodies = {side: set() for side in SIDES}
        self.palm_bodies = {}

        for b_id in range(1, model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            if name.startswith("left_"):
                self.hand_bodies["left"].add(b_id)
                if name == "left_palm_link":
                    self.palm_bodies["left"] = b_id
                elif name.startswith("left_finger1_"):
                    self.thumb_bodies["left"].add(b_id)
                elif name.startswith("left_finger"):
                    self.other_finger_bodies["left"].add(b_id)
            elif name.startswith("right_"):
                self.hand_bodies["right"].add(b_id)
                if name == "right_palm_link":
                    self.palm_bodies["right"] = b_id
                elif name.startswith("right_finger1_"):
                    self.thumb_bodies["right"].add(b_id)
                elif name.startswith("right_finger"):
                    self.other_finger_bodies["right"].add(b_id)
            elif name.startswith(("Link1_", "Link2_", "Link3_", "Link4_", "Link5_", "Link6_", "Link7_")):
                self.arm_bodies.add(b_id)

        self.tray_floor = model.geom("tray_floor").id
        self.configure(scene)

    def configure(self, scene: SceneSpec):
        self.scene = scene
        target = scene.target
        geom_name, joint_name, shape, size = OBJECT_SLOTS[target.slot]
        self.target = self.model.geom(geom_name).id
        self.target_joint = self.model.joint(joint_name).id
        self.box = shape == "box"
        self.size = np.array(size, dtype=np.float64)
        self.start_z = TOP + target.half_height
        self.reset()

    def reset(self):
        self.held = False
        self.held_by: str | None = None
        self.lifted = False
        self.inside_tray = False
        self.success = False
        self.dropped = False
        self.stable_since: float | None = None
        self.contact_fingers = {"left": 0, "right": 0}

    def collision(self, data: mujoco.MjData) -> bool:
        """Detect hard arm-link collisions with the table/floor (hand-table grazes are allowed)."""
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = c.geom1, c.geom2
            ba, bb = int(self.bodies[a]), int(self.bodies[b])
            if (ba in self.arm_bodies and b in self.table_geoms) or (
                bb in self.arm_bodies and a in self.table_geoms
            ):
                return True
        return False

    def _finger_index(self, body_id: int, side: str) -> int | None:
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        prefix = f"{side}_finger"
        if name.startswith(prefix):
            return int(name[len(prefix)])
        return None

    def update(self, data: mujoco.MjData) -> None:
        contacts = set()
        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 == self.target:
                contacts.add(c.geom2)
            elif c.geom2 == self.target:
                contacts.add(c.geom1)

        contact_bodies = {int(self.bodies[g]) for g in contacts}
        self.held = False
        self.held_by = None
        self.contact_fingers = {"left": 0, "right": 0}

        for side in SIDES:
            fingers = {
                idx
                for b in contact_bodies
                if (idx := self._finger_index(b, side)) is not None
            }
            self.contact_fingers[side] = len(fingers)
            has_thumb = bool(contact_bodies & self.thumb_bodies[side])
            has_other = bool(contact_bodies & self.other_finger_bodies[side])
            has_palm = self.palm_bodies[side] in contact_bodies
            # Opposing dexterous grasp: thumb + finger, OR palm + >=2 fingers, OR >=3 fingers.
            if (has_thumb and has_other) or (has_palm and len(fingers) >= 2) or len(fingers) >= 3:
                self.held = True
                self.held_by = side

        obj = data.geom(self.target)
        vadr = self.model.jnt_dofadr[self.target_joint]
        speed = data.qvel[vadr : vadr + 6]
        lin_speed = float(np.linalg.norm(speed[:3]))
        ang_speed = float(np.linalg.norm(speed[3:]))

        lift_height = float(obj.xpos[2] - self.start_z)
        if self.held and lift_height >= LIFT_THRESHOLD:
            self.lifted = True

        # Check if object fell off the table.
        tx, ty, tw, td = TABLE
        off_table = (
            obj.xpos[2] < TOP - 0.12
            or abs(obj.xpos[0] - tx) > tw / 2 + 0.12
            or abs(obj.xpos[1] - ty) > td / 2 + 0.12
        )
        if off_table and not self.success:
            self.dropped = True

        # Check tabletop tray placement for "place" tasks.
        self.inside_tray = False
        if self.scene.tray_xy is not None:
            tray_pos = np.array([self.scene.tray_xy[0], self.scene.tray_xy[1], TOP + 0.008])
            delta = obj.xpos - tray_pos
            margin = np.array(TRAY_INNER) / 2 - 0.01
            self.inside_tray = bool(
                abs(delta[0]) <= margin[0]
                and abs(delta[1]) <= margin[1]
                and -0.01 <= delta[2] <= TRAY_DEPTH + 0.12
            )

        if self.scene.task_type == "lift":
            goal_met = (
                self.held
                and lift_height >= LIFT_THRESHOLD
                and lin_speed < 0.04
            )
        else:
            # Place task: object lifted, placed inside tray, released, and resting on tray floor.
            goal_met = (
                self.lifted
                and self.inside_tray
                and not self.held
                and self.tray_floor in contacts
                and lin_speed < 0.03
                and ang_speed < 0.4
            )

        if goal_met:
            if self.stable_since is None:
                self.stable_since = float(data.time)
            if data.time - self.stable_since >= STABLE_DURATION:
                self.success = True
        else:
            self.stable_since = None

    @property
    def phase(self) -> str:
        if self.success:
            return "success"
        if self.scene.task_type == "place":
            if self.lifted and self.inside_tray and not self.held:
                return "settling"
            if self.lifted and self.held:
                return "place"
        if self.held:
            return "lift"
        return "reach"
