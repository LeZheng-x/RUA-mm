"""Integration tests using the real robot and MID-360 scan data."""

import unittest

import mujoco
import numpy as np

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
