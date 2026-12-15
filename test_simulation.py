"""Integration tests using the real robot and MID-360 scan data."""

import unittest

import glfw
import mujoco
import numpy as np

from controls import Teleop
from model import SITE, build_model
from simulate import Mid360


class SimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)

    def test_mount_follows_base(self):
        site = self.data.site(SITE)
        np.testing.assert_allclose(site.xpos, [0.21, 0, 0.17])
        self.assertLess(site.xmat[8], -0.999)
        self.data.joint("base_x").qpos[0] = 0.4
        self.data.joint("base_y").qpos[0] = -0.3
        self.data.joint("base_z").qpos[0] = np.pi / 2
        mujoco.mj_forward(self.model, self.data)
        np.testing.assert_allclose(site.xpos, [0.4, -0.09, 0.17], atol=1e-7)
        np.testing.assert_allclose(site.xmat.reshape(3, 3)[:, 1], [-1, 0, 0], atol=1e-7)

    def test_returns_on_known_surfaces(self):
        sensor = Mid360(self.model)
        first = sensor.scan(self.data)
        self.assertEqual(len(first.valid), 24000)
        self.assertTrue(np.isnan(first.ranges[~first.valid]).all())
        distances = np.linalg.norm(first.xyz_lidar, axis=1)
        np.testing.assert_allclose(distances, first.ranges[first.valid], rtol=1e-6)
        self.assertTrue(((0.1 <= distances) & (distances <= 200)).all())
        x, y, z = first.xyz_world.T
        self.assertGreater(np.count_nonzero(np.abs(z) < 1e-5), 1000)
        front = (np.abs(x - 1.2) < 1e-5) & (np.abs(y) < 0.35) & (z > 0.01)
        self.assertGreater(np.count_nonzero(front), 100)
        second = sensor.scan(self.data)
        self.assertFalse(np.array_equal(first.valid, second.valid))

    def test_controls_hold_pose_and_move_base(self):
        initial = self.data.qpos.copy()
        mujoco.mj_step(self.model, self.data, nstep=500)
        np.testing.assert_allclose(self.data.qpos, initial, atol=1e-5)
        self.data.actuator("base_x").ctrl[0] = 0.3
        mujoco.mj_step(self.model, self.data, nstep=1000)
        mujoco.mj_forward(self.model, self.data)
        np.testing.assert_allclose(self.data.site(SITE).xpos, [0.51, 0, 0.17], atol=0.002)

    def test_drive_in_chassis_frame_and_hold(self):
        control = Teleop(self.model)
        data = self.data
        data.joint("base_z").qpos[0] = data.actuator("base_z").ctrl[0] = np.pi / 2
        mujoco.mj_forward(self.model, data)
        control.update(data, {glfw.KEY_UP, glfw.KEY_LEFT}, None, 0.1)
        self.assertAlmostEqual(data.ctrl[0], 0)
        self.assertGreater(data.ctrl[1], 0)
        self.assertGreater(data.ctrl[2], np.pi / 2)
        command = data.ctrl.copy()
        control.update(data, set(), None, 0.1)
        np.testing.assert_array_equal(data.ctrl, command)
        control.update(data, set(), glfw.KEY_SPACE, 0.1)
        np.testing.assert_allclose(data.ctrl, data.qpos)
        data.time = 3
        control.update(data, set(), glfw.KEY_HOME, 0.1)
        np.testing.assert_allclose(data.qpos, self.model.key("home").qpos)
        self.assertEqual(data.time, 3)

    def test_gripper_moves_in_base_frame_after_turn(self):
        control = Teleop(self.model)
        data = self.data
        data.joint("base_z").qpos[0] = data.actuator("base_z").ctrl[0] = np.pi / 2
        mujoco.mj_forward(self.model, data)
        tip = data.body("gripper")
        start = tip.xpos.copy()
        for _ in range(20):
            control.update(data, {ord("E")}, None, 0.02)
            mujoco.mj_step(self.model, data, nstep=10)
        mujoco.mj_step(self.model, data, nstep=500)
        mujoco.mj_forward(self.model, data)
        np.testing.assert_allclose(tip.xpos - start, [0, 0.048, 0], atol=0.01)
        np.testing.assert_allclose(data.ctrl[:3], [0, 0, np.pi / 2])

    def test_gripper_roll_and_joint_limits(self):
        control = Teleop(self.model)
        data = self.data
        tip = data.body("gripper")
        start = tip.xpos.copy()
        for _ in range(20):
            control.update(data, {ord("T")}, None, 0.02)
            mujoco.mj_step(self.model, data, nstep=10)
        mujoco.mj_step(self.model, data, nstep=500)
        mujoco.mj_forward(self.model, data)
        self.assertGreater(tip.xmat.reshape(3, 3)[2, 1], 0.2)
        np.testing.assert_allclose(tip.xpos, start, atol=0.01)
        for _ in range(300):
            control.update(data, {glfw.KEY_UP, ord("T")}, None, 0.1)
        low, high = self.model.actuator_ctrlrange.T
        self.assertTrue(np.all((data.ctrl >= low) & (data.ctrl <= high)))
        self.assertAlmostEqual(data.actuator("base_x").ctrl[0], 5)
