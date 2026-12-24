"""Contact-based tabletop pick-and-place-into-basket scoring for Marvin M6 + Wuji Hand 2."""

import mujoco
import numpy as np

from dexterous.scene import (
    BASKET_DEPTH,
    BASKET_FLOOR_THICKNESS,
    BASKET_INNER,
    OBJECT_SLOTS,
    TABLE,
    TOP,
    SceneSpec,
)
from dexterous.model import SIDE_PREFIX, SIDES

LIFT_THRESHOLD = 0.06  # 6 cm lift above start height (clears 5.5 cm basket wall)
STABLE_DURATION = 0.5  # seconds of steady rest inside basket required for Success

_FINGER_TOKENS = (
    (1, "thumb"),
    (2, "index_finger"),
    (3, "middle_finger"),
    (4, "ring_finger"),
    (5, "pinky"),
)
_PALM_TOKENS = (
    "wrist",
    "mount",
    "palm_cover",
    "midpalm_cover",
    "thenar_cover",
    "hypothenar_cover",
    "adductor_pollicis_cover",
)


class TabletopGrasp:
    """Evaluate multi-finger grasp, lift, placement into the blue basket, and arm collisions."""

    def __init__(self, model: mujoco.MjModel, scene: SceneSpec):
        self.model = model
        self.bodies = model.geom_bodyid
        self.table_geoms = {
            model.geom(name).id
            for name in ("floor", "table_top", "table_leg0", "table_leg1", "table_leg2", "table_leg3")
        }

        self.arm_bodies = set()
        self.hand_bodies = {side: set() for side in SIDES}
        self.all_robot_bodies = set()
        self.thumb_bodies = {side: set() for side in SIDES}
        self.other_finger_bodies = {side: set() for side in SIDES}
        self.palm_bodies = {side: set() for side in SIDES}
        self.body_finger: dict[int, tuple[str, int]] = {}

        for b_id in range(1, model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            if name.startswith(("Link1_", "Link2_", "Link3_", "Link4_", "Link5_", "Link6_", "Link7_")):
                self.arm_bodies.add(b_id)
                self.all_robot_bodies.add(b_id)
                continue
            for side in SIDES:
                p = SIDE_PREFIX[side] + "_"
                if not name.startswith(p):
                    continue
                suffix = name[len(p):]
                self.hand_bodies[side].add(b_id)
                self.all_robot_bodies.add(b_id)
                if any(tok in suffix for tok in _PALM_TOKENS):
                    self.palm_bodies[side].add(b_id)
                for f_idx, f_tok in _FINGER_TOKENS:
                    if suffix.startswith(f_tok):
                        self.body_finger[b_id] = (side, f_idx)
                        if f_idx == 1:
                            self.thumb_bodies[side].add(b_id)
                        else:
                            self.other_finger_bodies[side].add(b_id)
                        break

        self.basket_floor = model.geom("basket_floor").id
        self.configure(scene)

    def configure(self, scene: SceneSpec):
        self.scene = scene
        target = scene.target
        geom_name, joint_name, _, size = OBJECT_SLOTS[target.slot]
        self.target = self.model.geom(geom_name).id
        self.target_joint = self.model.joint(joint_name).id
        self.size = np.array(size, dtype=np.float64)
        self.start_z = TOP + target.half_height
        self.basket_floor_pos = np.array(
            [scene.basket_xy[0], scene.basket_xy[1], TOP + BASKET_FLOOR_THICKNESS],
            dtype=np.float64,
        )
        self.reset()

    def reset(self):
        self.held = False
        self.held_by: str | None = None
        self.lifted = False
        self.inside_basket = False
        self.success = False
        self.dropped = False
        self.stable_since: float | None = None
        self.contact_fingers = {"left": 0, "right": 0}

    def collision(self, data: mujoco.MjData) -> bool:
        """Detect hard arm-link collisions with the table/floor (hand-table/basket grazes allowed)."""
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = c.geom1, c.geom2
            ba, bb = int(self.bodies[a]), int(self.bodies[b])
            if (ba in self.arm_bodies and b in self.table_geoms) or (
                bb in self.arm_bodies and a in self.table_geoms
            ):
                return True
        return False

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
                f_idx
                for b in contact_bodies
                if (entry := self.body_finger.get(b)) is not None and entry[0] == side
                for f_idx in (entry[1],)
            }
            self.contact_fingers[side] = len(fingers)
            has_thumb = bool(contact_bodies & self.thumb_bodies[side])
            has_other = bool(contact_bodies & self.other_finger_bodies[side])
            has_palm = bool(contact_bodies & self.palm_bodies[side])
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

        # Exact axis-aligned cube extents inside the open-top blue basket.
        rotation = obj.xmat.reshape(3, 3)
        extent = np.abs(rotation) @ self.size
        delta = obj.xpos - self.basket_floor_pos
        half_inner = np.array(BASKET_INNER) / 2.0 + 0.002
        self.inside_basket = bool(
            abs(delta[0]) + extent[0] <= half_inner[0]
            and abs(delta[1]) + extent[1] <= half_inner[1]
            and delta[2] - extent[2] >= -0.003
            and delta[2] - extent[2] <= BASKET_DEPTH
        )

        # Success: cube was grasped & lifted, placed fully inside basket, released, and resting steadily.
        touching_robot = bool(contact_bodies & self.all_robot_bodies)
        goal_met = (
            self.lifted
            and self.inside_basket
            and not touching_robot
            and self.basket_floor in contacts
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
        if self.lifted and self.inside_basket and not self.held:
            return "settling"
        if self.held:
            return "place" if self.lifted else "lift"
        return "reach"
