"""Tabletop dexterous grasping session, atomic command, and physics grasp tests."""

import unittest

import numpy as np

from dexterous.control import Session
from dexterous.model import build_model
from dexterous.scene import SCENES, scene_info


class TabletopGraspSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    def _run_until_ready(self, session: Session, max_ticks: int = 80):
        for _ in range(max_ticks):
            session.tick()
            if session.ready or session.task.success or session.fault:
                break

    def test_scene_info_and_switching(self):
        session = Session(self.model, scene_id=1)
        info = scene_info(1)
        self.assertEqual(len(info["scenes"]), len(SCENES))
        self.assertEqual(info["scene_id"], 1)
        session.command("scene", scene_id=4)
        st = session.state()
        self.assertEqual(st["scene_id"], 4)
        self.assertEqual(len(st["objects"]), 3)
        self.assertEqual(st["count"], 0)
        with self.assertRaises(ValueError):
            session.command("scene", scene_id=99)

    def test_preview_and_command_receipts(self):
        session = Session(self.model, scene_id=1)
        self._run_until_ready(session)
        cid = session.command_id
        pid = session.preview("forward", fine=False, arm="right", expected_id=cid, agent_model="qwen4-max")
        self.assertEqual(session.agent_preview["id"], pid)
        # Mismatched action is rejected.
        with self.assertRaisesRegex(ValueError, "不一致"):
            session.command("back", fine=False, arm="right", expected_id=cid, preview_id=pid)
        # Valid preview + command succeeds and advances command_id.
        new_cid = session.command(
            "forward", fine=False, arm="right", expected_id=cid, preview_id=pid, agent_model="qwen4-max"
        )
        self.assertNotEqual(new_cid, cid)
        self.assertIsNone(session.agent_preview)
        self.assertEqual(session.state()["count"], 1)
        # open/close with fine=True is rejected.
        self._run_until_ready(session)
        with self.assertRaisesRegex(ValueError, "fine=false"):
            session.preview("close", fine=True, arm="right", expected_id=session.command_id)
        # 3-axis EE rotation executes cleanly and updates ee_rpy_deg.
        session.command("yaw_left", fine=False, arm="right")
        self._run_until_ready(session)
        self.assertGreater(session.state()["ee_rpy_deg"]["right"][2], 5.0)

    def test_atomic_physics_grasp_and_place_into_basket_right_and_left(self):
        for scene_id, arm in ((1, "right"), (3, "left")):
            session = Session(self.model, scene_id=scene_id)
            self._run_until_ready(session)
            # 1) Align over cube and descend directly onto cube center.
            for _ in range(25):
                st = session.state()
                diff = np.array(st["target_pos"]) - np.array(st["ee"][arm])
                if abs(diff[0]) > 0.012:
                    action, fine = ("forward" if diff[0] > 0 else "back"), abs(diff[0]) < 0.025
                elif abs(diff[1]) > 0.012:
                    action, fine = ("left" if diff[1] > 0 else "right"), abs(diff[1]) < 0.025
                elif abs(diff[2]) > 0.012:
                    action, fine = ("up" if diff[2] > 0 else "down"), abs(diff[2]) < 0.025
                else:
                    break
                session.command(action, fine=fine, arm=arm)
                self._run_until_ready(session)

            # 2) Close Wuji Hand 2 to grasp cube.
            session.command("close", fine=False, arm=arm)
            self._run_until_ready(session)
            st = session.state()
            self.assertTrue(st["held"], f"Failed to hold in scene {scene_id} ({arm})")
            self.assertEqual(st["held_by"], arm)
            self.assertGreater(sum(st["tactile"][arm].values()), 1.0)

            # 3) Lift cube above basket rim — lifting alone must NOT count as Success yet.
            for _ in range(4):
                session.command("up", fine=False, arm=arm)
                self._run_until_ready(session)
            st = session.state()
            self.assertTrue(st["lifted"])
            self.assertFalse(st["success"], "Lifting alone should not succeed before placing in basket")
            self.assertEqual(st["task_status"], "Place")

            # 4) Carry held cube over the center of the blue basket.
            for _ in range(25):
                st = session.state()
                basket = np.array(st["basket_pos"])
                obj_pos = np.array(st["target_pos"])
                dx, dy = basket[0] - obj_pos[0], basket[1] - obj_pos[1]
                if abs(dx) > 0.015:
                    action, fine = ("forward" if dx > 0 else "back"), abs(dx) < 0.025
                elif abs(dy) > 0.015:
                    action, fine = ("left" if dy > 0 else "right"), abs(dy) < 0.025
                else:
                    break
                session.command(action, fine=fine, arm=arm)
                self._run_until_ready(session)

            # 5) Open hand to drop cube into the blue basket and wait to settle.
            session.command("open", fine=False, arm=arm)
            for _ in range(120):
                session.tick()
                if session.task.success or session.fault:
                    break
            st = session.state()
            self.assertTrue(st["in_basket"], f"Cube not in basket in scene {scene_id}: {st}")
            self.assertTrue(st["success"], f"Place into basket did not succeed in scene {scene_id}: {st}")
            self.assertEqual(st["task_status"], "Success")


if __name__ == "__main__":
    unittest.main()
