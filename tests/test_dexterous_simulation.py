"""Simulation tests for Marvin M6 dual-arm + Dual Wuji Hand 2 + sensors."""

import unittest

import mujoco
import numpy as np

from dexterous.controls import DualArmTeleop
from dexterous.model import (
    CAMERAS,
    FINGER_NAMES,
    MARVIN_DIR,
    SIDES,
    WUJI_HAND2_DIR,
    build_model,
    palm_body_name,
)
from dexterous.scene import SCENES, set_layout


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
        for root in (MARVIN_DIR, WUJI_HAND2_DIR):
            self.assertTrue(root.is_dir())
            self.assertFalse(root.is_symlink())
            for path in root.rglob("*"):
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
        self.assertGreater(left_ee[1], 0.18)
        self.assertGreater(left_ee[2], 0.80)
        # Both hands default to palm facing straight down (-Z world) toward the tabletop.
        R_left = self.data.body(palm_body_name("left")).xmat.reshape(3, 3)
        R_right = self.data.body(palm_body_name("right")).xmat.reshape(3, 3)
        np.testing.assert_allclose(-R_left[:, 1], [0.0, 0.0, -1.0], atol=0.05)
        np.testing.assert_allclose(R_right[:, 1], [0.0, 0.0, -1.0], atol=0.05)
        # Wrist cameras have image-up (+Y cam) pointing upward (+Z world, toward palm above)
        # and view forward-downward toward tabletop below.
        for cam_name in ("left_wrist_rgb", "right_wrist_rgb"):
            cmat = self.data.cam(cam_name).xmat.reshape(3, 3)
            cam_up = cmat[:, 1]
            cam_fwd = -cmat[:, 2]
            self.assertGreater(cam_up[2], 0.85)
            self.assertGreater(cam_fwd[0], 0.85)
            self.assertLess(cam_fwd[2], 0.0)

    def test_ee_displacement_and_orientation_hold(self):
        start_r = self.data.site("right_grasp").xpos.copy()
        start_rot = self.data.body(palm_body_name("right")).xmat.reshape(3, 3).copy()
        for _ in range(25):
            self.teleop.move_ee(self.data, "right", np.array([0.12, 0.0, 0.0]), 0.02)
            mujoco.mj_step(self.model, self.data, nstep=10)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data, nstep=10)
        mujoco.mj_forward(self.model, self.data)
        end_r = self.data.site("right_grasp").xpos
        end_rot = self.data.body(palm_body_name("right")).xmat.reshape(3, 3)
        self.assertGreater(end_r[0] - start_r[0], 0.04)
        self.assertLess(abs(end_r[1] - start_r[1]), 0.015)
        cos_sim = np.trace(start_rot.T @ end_rot) / 3.0
        self.assertGreater(cos_sim, 0.96)

    def test_ee_three_axis_rotation(self):
        start_pos = self.data.site("right_grasp").xpos.copy()
        for axis_idx, vec in enumerate((np.array([0.8, 0, 0]), np.array([0, 0.8, 0]), np.array([0, 0, 0.8]))):
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
            mujoco.mj_forward(self.model, self.data)
            for _ in range(20):
                self.teleop.move_ee(self.data, "right", np.zeros(3), 0.02, vec)
                mujoco.mj_step(self.model, self.data, nstep=10)
            for _ in range(10):
                mujoco.mj_step(self.model, self.data, nstep=10)
            mujoco.mj_forward(self.model, self.data)
            rpy = self.teleop.ee_rpy_deg(self.data, "right")
            self.assertGreater(rpy[axis_idx], 8.0)
            self.assertLess(np.linalg.norm(self.data.site("right_grasp").xpos - start_pos), 0.02)

    def test_wuji_hand2_open_close_synergy(self):
        self.teleop.set_hand_closure(self.data, "left", 1.0)
        self.teleop.set_hand_closure(self.data, "right", 0.5)
        self.assertAlmostEqual(self.teleop.closure["left"], 1.0)
        self.assertAlmostEqual(self.teleop.closure["right"], 0.5)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data, nstep=10)
        mujoco.mj_forward(self.model, self.data)
        lt = self.data.site("l_thumb_tip").xpos
        li = self.data.site("l_index_finger_tip").xpos
        self.assertLess(np.linalg.norm(lt - li), 0.05)

    def test_all_benchmark_scenes_load_cleanly(self):
        for spec in SCENES:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
            set_layout(self.model, self.data, spec.id)
            mujoco.mj_forward(self.model, self.data)
            self.assertEqual(self.data.ncon, 0, f"Initial contact in scene {spec.id}")


if __name__ == "__main__":
    unittest.main()
