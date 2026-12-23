"""Simulation tests for Marvin M6 dual-arm + Dual Wuji Hand 2 + sensors."""

import unittest

import mujoco
import numpy as np

from controls import DualArmTeleop
from grasp.scene import SCENES, set_layout
from model import CAMERAS, FINGER_NAMES, MARVIN_DIR, SIDES, build_model


class SimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        set_layout(self.model, self.data, 1)
        mujoco.mj_forward(self.model, self.data)
        self.teleop = DualArmTeleop(self.model)

    def test_robot_assets_are_local_copies_not_symlinks(self):
        self.assertTrue(MARVIN_DIR.is_dir())
        self.assertFalse(MARVIN_DIR.is_symlink())
        for path in MARVIN_DIR.rglob("*"):
            self.assertFalse(path.is_symlink(), f"Unexpected symlink: {path}")

    def test_dual_arm_and_wuji_hand2_structure(self):
        # 14 Marvin arm actuators + 40 Wuji Hand 2 finger actuators = 54.
        self.assertEqual(self.model.nu, 54)
        # 3 RGB cameras: head + left wrist + right wrist.
        for cam in CAMERAS:
            self.assertGreaterEqual(self.model.camera(cam).id, 0)
        # 12 tactile touch sensors: 5 fingertips + palm per hand.
        for side in SIDES:
            for fname in (*FINGER_NAMES, "palm"):
                self.assertGreaterEqual(self.model.sensor(f"{side}_{fname}_touch").id, 0)

    def test_symmetric_home_pose_over_tabletop(self):
        left_ee = self.data.site("left_grasp").xpos
        right_ee = self.data.site("right_grasp").xpos
        self.assertAlmostEqual(left_ee[0], right_ee[0], places=3)
        self.assertAlmostEqual(left_ee[1], -right_ee[1], places=3)
        self.assertAlmostEqual(left_ee[2], right_ee[2], places=3)
        self.assertGreater(left_ee[1], 0.20)
        self.assertGreater(left_ee[2], 0.80)

    def test_ee_displacement_and_orientation_hold(self):
        start_r = self.data.site("right_grasp").xpos.copy()
        start_rot = self.data.body("right_palm_link").xmat.reshape(3, 3).copy()
        for _ in range(25):
            self.teleop.move_ee(self.data, "right", np.array([0.12, 0.0, 0.0]), 0.02)
            mujoco.mj_step(self.model, self.data, nstep=10)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data, nstep=10)
        mujoco.mj_forward(self.model, self.data)
        end_r = self.data.site("right_grasp").xpos
        end_rot = self.data.body("right_palm_link").xmat.reshape(3, 3)
        self.assertGreater(end_r[0] - start_r[0], 0.04)
        self.assertLess(abs(end_r[1] - start_r[1]), 0.015)
        # Palm orientation remains closely aligned with natural horizontal grasp orientation.
        cos_sim = np.trace(start_rot.T @ end_rot) / 3.0
        self.assertGreater(cos_sim, 0.96)

    def test_wuji_hand2_open_close_synergy(self):
        self.teleop.set_hand_closure(self.data, "left", 1.0)
        self.teleop.set_hand_closure(self.data, "right", 0.5)
        self.assertAlmostEqual(self.teleop.closure["left"], 1.0)
        self.assertAlmostEqual(self.teleop.closure["right"], 0.5)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data, nstep=10)
        mujoco.mj_forward(self.model, self.data)
        # Closed hand thumb-to-index distance is much smaller than open hand.
        lt = self.data.body("left_finger1_link4").xpos
        li = self.data.body("left_finger2_link4").xpos
        self.assertLess(np.linalg.norm(lt - li), 0.05)

    def test_all_benchmark_scenes_load_cleanly(self):
        for spec in SCENES:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
            set_layout(self.model, self.data, spec.id)
            mujoco.mj_forward(self.model, self.data)
            self.assertEqual(self.data.ncon, 0, f"Initial contact in scene {spec.id}")


if __name__ == "__main__":
    unittest.main()
