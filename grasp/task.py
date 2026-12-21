"""Contact-based pick and place scoring, shared by the keyboard and web simulators."""

import mujoco
import numpy as np

from grasp.scene import BASKET, DEPTH, INNER, OBJECT


class PickPlace:
    def __init__(self, model):
        self.target = model.geom("target").id
        self.floor = model.geom("basket_floor").id
        self.pads = {model.body(name).id for name in ("left_pad", "right_pad")}
        self.bodies = model.geom_bodyid
        self.robot = model.geom_contype == 2
        self.box = model.geom_type[self.target] == mujoco.mjtGeom.mjGEOM_BOX
        self.size = model.geom_size[self.target]
        self.reset()

    def reset(self):
        self.held = self.lifted = self.success = self.inside = False
        self.stable_since = self.outside_since = None
        self.missed = False

    def collision(self, data, carrying=True):
        # Finger contacts with the payload are expected. Still detect impacts with
        # the table, walls, and the carried object hitting the environment.
        for a, b in data.contact.geom:
            if self.target in (a, b):
                other = b if a == self.target else a
                if self.bodies[other] in self.pads:
                    continue
                if (carrying and self.held) or self.robot[other]:
                    return True
            elif self.robot[a] or self.robot[b]:
                return True
        return False

    def update(self, data):
        contacts = set()
        for a, b in data.contact.geom:
            if a == self.target:
                contacts.add(b)
            elif b == self.target:
                contacts.add(a)
        self.held = self.pads.issubset(self.bodies[g] for g in contacts)
        obj = data.geom(self.target)
        self.lifted |= bool(self.held and obj.xpos[2] > OBJECT[2] + 0.02)

        # Exact axis-aligned half extents, including tilt.
        rotation = obj.xmat.reshape(3, 3)
        if self.box:
            extent = abs(rotation) @ self.size
        else:
            axis = rotation[:, 2]
            extent = self.size[1] * abs(axis) + self.size[0] * np.sqrt(np.maximum(0, 1 - axis**2))
        delta = obj.xpos - BASKET
        self.inside = bool(
            np.all(abs(delta[:2]) + extent[:2] <= np.array(INNER) / 2 + 0.001)
            and delta[2] - extent[2] >= -0.002
            and delta[2] + extent[2] <= DEPTH
        )
        speed = data.joint("object_pose").qvel
        if self.held:
            self.missed = False
        if (
            self.lifted
            and not self.held
            and not self.inside
            and contacts
            and np.linalg.norm(speed[:3]) < 0.03
            and not self.success
        ):
            if self.outside_since is None:
                self.outside_since = data.time
            self.missed = data.time - self.outside_since >= 0.5
        else:
            self.outside_since = None
        if (
            self.lifted
            and self.inside
            and self.floor in contacts
            and not any(self.robot[g] for g in contacts)
            and np.linalg.norm(speed[:3]) < 0.03
            and np.linalg.norm(speed[3:]) < 0.4
        ):
            if self.stable_since is None:
                self.stable_since = data.time
            if data.time - self.stable_since >= 0.5:
                self.success = True
        else:
            self.stable_since = None

    @property
    def phase(self):
        if self.success:
            return "success"
        if self.held:
            return "carry" if self.lifted else "lift"
        if self.lifted and self.inside:
            return "settling"
        return "pick"
