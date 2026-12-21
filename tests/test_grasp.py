"""Check the interactive model in CPU MuJoCo without a display or weights."""

import queue
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from grasp.astar import clearance, plan, valid_goal
from grasp.control import DT, POST_GRASP_RETREAT, Session
from grasp.recording import Recording
from grasp.scene import (
    BASKET,
    BOXES,
    CLEARANCE,
    DOCK,
    LAYOUTS,
    OBJECT,
    PLACE_DOCK,
    PLACE_TABLE,
    START,
    TABLE,
)
from grasp.trajectory import trajectory
from model import build_model


class GraspTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(grasp=True)

    def setUp(self):
        self.session = Session(self.model)
        self.data = self.session.data

    def perform(self, *actions, fine=False):
        for action in actions:
            self.session.command(action, fine)
        for _ in range(200):
            self.session.tick()
            if not self.session.pending:
                break
        self.assertFalse(self.session.pending)
        for _ in range(50):
            self.session.tick()

    def test_cameras_follow_independent_mounts(self):
        front = self.data.cam("front_rgb")
        wrist = self.data.cam("wrist_rgb")
        initial_front = front.xpos.copy()
        initial_wrist = wrist.xpos.copy()
        self.assertAlmostEqual(
            front.xpos[0] - self.data.body("cube_link").xpos[0], 0.0, places=6
        )
        self.perform("E", "E")
        np.testing.assert_allclose(front.xpos, initial_front, atol=0.001)
        self.assertGreater(wrist.xpos[0] - initial_wrist[0], 0.03)
        self.perform("forward")
        np.testing.assert_allclose(front.xpos - initial_front, [0.1, 0, 0], atol=0.002)
        self.perform("back", fine=True)
        self.assertAlmostEqual(self.data.qpos[0] - START[0], 0.08, places=3)

    def test_front_camera_is_high_and_looks_down(self):
        camera = self.data.cam("front_rgb")
        forward = -camera.xmat.reshape(3, 3)[:, 2]
        self.assertGreater(camera.xpos[2], 0.9)
        self.assertGreater(forward[0], 0.9)
        self.assertAlmostEqual(forward[1], 0.0, places=6)
        self.assertLess(forward[2], -0.3)

    def lift_object(self):
        self.data.ctrl[:2] = self.data.qpos[:2] = DOCK
        mujoco.mj_forward(self.model, self.data)
        self.perform("forward")
        self.perform(*("Z" * 7))
        self.perform("E", "E", "E")
        self.perform("close")
        # A real object limits both fingers before they can meet.
        np.testing.assert_allclose(self.data.qpos[9:11], 0.03, atol=0.002)
        self.assertTrue(self.session.task.held)
        self.assertFalse(self.session.task.lifted)
        self.perform(*("Q" * 6))
        obj = self.data.body("cylinder")
        self.assertGreater(obj.xpos[2], OBJECT[2] + 0.035)
        self.assertTrue(self.session.task.lifted)
        self.assertFalse(self.session.task.collision(self.data))

    def test_contact_lift_release_and_reset(self):
        self.lift_object()
        obj = self.data.body("cylinder")
        self.session.command("open")
        self.wait_ready()
        self.assertFalse(self.session.task.success)
        self.assertEqual(self.session.state()["task_status"], "Failed")
        self.assertAlmostEqual(obj.xpos[2], OBJECT[2], places=3)
        self.session.command("forward")
        self.session.command("reset")
        self.assertFalse(self.session.pending)
        np.testing.assert_allclose(obj.xpos, OBJECT)
        np.testing.assert_allclose(self.data.qpos[:2], START)

    def wait_ready(self, ticks=200):
        for _ in range(ticks):
            self.session.tick()
            if self.session.ready:
                return
        self.fail("未收到动作完成信号")

    def test_navigation_waits_for_preview_and_commits_once(self):
        s = self.session
        self.wait_ready()
        cmd = dict(action="nav", station="pick", expected_id=s.command_id)
        preview = s.preview(**cmd)
        for _ in range(60):
            s.tick()
        self.assertEqual(s.state()["agent_preview"]["id"], preview)
        self.assertEqual(s.command_id, cmd["expected_id"])
        self.assertEqual((s.mode, s.count), ("manual", 0))
        self.assertIsNone(s.goal)
        with self.assertRaisesRegex(ValueError, "不一致"):
            s.command(**dict(cmd, station="place"), preview_id=preview)
        s.command(**cmd, preview_id=preview)
        self.assertIsNone(s.state()["agent_preview"])
        self.assertEqual((s.mode, s.count), ("astar", 1))
        with self.assertRaises(ValueError):
            s.command(**cmd, preview_id=preview)
        self.assertEqual(s.count, 1)

    def test_stop_during_click_cancels_motion(self):
        s = self.session
        self.wait_ready()
        cmd = dict(action="E", fine=True, expected_id=s.command_id)
        preview = s.preview(**cmd)
        s.command("stop")
        self.wait_ready()
        with self.assertRaisesRegex(ValueError, "接管"):
            s.command(**cmd, preview_id=preview)
        self.assertIsNone(s.agent_preview)
        self.assertFalse(s.pending)
        self.assertEqual(s.count, 0)

    def test_s0_grasp_preview_commits_once_and_stop_cancels_it(self):
        from rl.grasp.skill import Target

        s = self.session
        self.wait_ready()
        s.servo = Mock()
        s.servo.target = Target("orange", "cylinder")
        s.servo.docked.return_value = True
        s.servo.complete.return_value = False
        self.assertIsNone(s.state()["target"])
        self.assertEqual(s.state()["target_label"], "颜色不同的物体")
        # Any valid S0 (color, shape) chosen by the VLM is accepted and forwarded.
        goal = {"color": "blue", "shape": "box"}
        cmd = dict(action="grasp", target=goal, expected_id=s.command_id)
        preview = s.preview(**cmd)
        self.assertEqual(s.count, 0)
        accepted = s.command(**cmd, preview_id=preview)
        self.assertEqual((s.mode, s.count), ("s0", 1))
        self.assertNotEqual(accepted, cmd["expected_id"])
        s.servo.start.assert_called_once_with(Target("blue", "box"))
        self.assertEqual(s.state()["agent_action"]["target"], goal)
        self.assertEqual(s.state()["target"], goal)
        s.tick()
        s.servo.control.assert_called_once_with(s.teleop, s.data)
        s.command("stop")
        s.servo.cancel.assert_called_once_with()
        self.assertEqual(s.mode, "manual")
        with self.assertRaisesRegex(ValueError, "接管"):
            s.command(**cmd, preview_id=preview)
        with self.assertRaises(ValueError):
            s.preview(action="grasp", target={"color": "red", "shape": "box"}, expected_id=s.command_id)

    def test_s0_inference_scene_has_matching_target_and_hard_negatives(self):
        import mujoco

        from rl.grasp.skill import COLORS, SHAPES, TARGETS

        for target in TARGETS:
            with self.subTest(target=target):
                model = build_model(grasp=True, grasp_target=target, grasp_seed=18)
                geom_types = {
                    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
                    "box": mujoco.mjtGeom.mjGEOM_BOX,
                }
                target_geom = model.geom("target")
                self.assertEqual(target_geom.type, geom_types[target.shape])
                np.testing.assert_allclose(
                    model.geom_rgba[target_geom.id, :3], COLORS[target.color]
                )
                other_shape = next(shape for shape in SHAPES if shape != target.shape)
                distractor_shapes = [
                    "box" if model.geom(f"item{i}").type == mujoco.mjtGeom.mjGEOM_BOX else "cylinder"
                    for i in range(2)
                ]
                # Distractors share one other color and span both shapes, matching S0's
                # training layout {(a, repeated), (a, other), (b, repeated)} with target
                # as the unique-color object.
                self.assertEqual(distractor_shapes, [target.shape, other_shape])
                item0_rgb = model.geom_rgba[model.geom("item0").id, :3]
                item1_rgb = model.geom_rgba[model.geom("item1").id, :3]
                np.testing.assert_allclose(item0_rgb, item1_rgb)
                self.assertFalse(np.allclose(item0_rgb, COLORS[target.color]))
                self.assertTrue(
                    any(np.allclose(item0_rgb, rgb) for name, rgb in COLORS.items() if name != target.color)
                )
                target_body = int(model.geom_bodyid[target_geom.id])
                target_position = model.body(target_body).pos
                distractor_positions = [model.body(f"payload{i}").pos for i in range(2)]
                positions = [target_position, *distractor_positions]
                self.assertEqual(len({tuple(np.round(pos, 4)) for pos in positions}), 3)
                self.assertGreaterEqual(target_position[1], -0.18)
                self.assertLessEqual(target_position[1], 0.18)

    def test_s0_release_alignment_uses_basket_footprint(self):
        s = self.session
        s.servo = Mock()
        s.task.held = s.task.lifted = True
        qpos = s.data.joint("object_pose").qpos
        qpos[:3] = [BASKET[0] + 0.15, BASKET[1], BASKET[2] + 0.3]
        mujoco.mj_forward(self.model, s.data)
        self.assertTrue(s.release_aligned)
        qpos[1] = BASKET[1] + 0.18
        mujoco.mj_forward(self.model, s.data)
        self.assertFalse(s.release_aligned)

    def test_s0_place_route_starts_at_dock_without_retreat(self):
        from rl.grasp.skill import Target

        model = build_model(grasp=True, grasp_target=Target("orange", "cylinder"))
        s = Session(model, scene_id=18, servo=Mock())
        s.servo.target = Target("orange", "cylinder")
        s.task.held = s.task.lifted = True
        s.data.qpos[:2] = s.data.ctrl[:2] = DOCK
        s.data.joint("object_pose").qpos[:3] = [2.72, 0.15, 0.72]
        mujoco.mj_forward(model, s.data)

        s.command("nav", station="place", planner="astar")

        self.assertEqual(s.mode, "astar")
        np.testing.assert_allclose(s.data.qpos[:2], DOCK)
        self.assertAlmostEqual(s.goal[0], -2.10, places=3)
        self.assertAlmostEqual(s.goal[1], 0.15, places=3)

    def test_s0_arm_recovery_blends_with_early_place_navigation(self):
        from rl.grasp.skill import Target

        target = Target("orange", "cylinder")
        s = Session(build_model(grasp=True, grasp_target=target), servo=Mock())
        s.servo.target = target
        s.servo.cancel.reset_mock()
        home = s.model.key("home").ctrl[3:9]
        s.data.qpos[3:9] = s.data.ctrl[3:9] = home + 0.2
        s.data.joint("object_pose").qpos[:3] = [0, 0, 2]
        s.data.ctrl[9:11] = [0.012, 0.012]
        s.task.held = s.task.lifted = True
        s.task.update = Mock()
        mujoco.mj_forward(s.model, s.data)

        s._schedule_arm_recovery_after_grasp()
        self.assertEqual(s.mode, "manual")
        self.assertTrue(s.arm_recovery_pending)
        np.testing.assert_allclose(s.data.ctrl[3:9], home + 0.2, atol=1e-9)
        np.testing.assert_allclose(s.data.ctrl[9:11], [0.012, 0.012], atol=1e-9)
        s.servo.cancel.assert_called_once_with()

        s.mode = "astar"
        s.station = "place"
        s.carrying = True
        s.astar = Mock()
        s.astar.step.return_value = None
        s._navigate()
        self.assertTrue(s.arm_recovering)
        self.assertFalse(s.arm_recovery_pending)
        np.testing.assert_allclose(s.data.ctrl[3:9], home + 0.2, atol=1e-9)

        s.data.time = s.arm_recovery_started + s.arm_recovery_duration / 2
        s._step_arm_recovery()
        np.testing.assert_allclose(s.data.ctrl[3:9], home + 0.1, atol=1e-9)
        np.testing.assert_allclose(s.data.ctrl[9:11], [0.012, 0.012], atol=1e-9)

        s.data.time = s.arm_recovery_started + s.arm_recovery_duration
        s._step_arm_recovery()
        self.assertFalse(s.arm_recovering)
        np.testing.assert_allclose(s.data.ctrl[3:9], home, atol=1e-9)
        np.testing.assert_allclose(s.data.ctrl[9:11], [0.012, 0.012], atol=1e-9)

    def test_s0_post_grasp_retreat_backs_up_safely_in_every_scene(self):
        from rl.grasp.skill import Target

        target = Target("orange", "cylinder")
        model = build_model(grasp=True, grasp_target=target)
        for scene_id in range(1, len(LAYOUTS) + 1):
            with self.subTest(scene_id=scene_id):
                s = Session(model, scene_id=scene_id, servo=Mock())
                s.servo.target = target
                s.task.held = s.task.lifted = True
                s.data.qpos[:2] = s.data.ctrl[:2] = DOCK
                s.data.qpos[2] = s.data.ctrl[2] = 0.0
                mujoco.mj_forward(model, s.data)
                s._start_post_grasp_retreat()
                self.assertEqual(s.mode, "retreat")
                self.assertAlmostEqual(DOCK[0] - s.retreat_goal[0], POST_GRASP_RETREAT, places=3)
                self.assertAlmostEqual(s.retreat_goal[1], DOCK[1], places=3)
                self.assertTrue(valid_goal(*s.retreat_goal, s.obstacles))

        # Complete the retreat and confirm arm recovery schedules and place dock centers.
        s = Session(model, scene_id=18, servo=Mock())
        s.servo.target = target
        s.task.held = s.task.lifted = True
        s.task.update = Mock()
        s.task.collision = Mock(return_value=False)
        s.data.qpos[:2] = s.data.ctrl[:2] = DOCK
        s.data.qpos[2] = s.data.ctrl[2] = 0.0
        mujoco.mj_forward(model, s.data)
        s._start_post_grasp_retreat()
        for _ in range(120):
            s.tick()
            if s.mode == "manual":
                break
        self.assertEqual(s.mode, "manual")
        self.assertTrue(s.arm_recovery_pending)
        self.assertAlmostEqual(s.data.qpos[0], DOCK[0] - POST_GRASP_RETREAT, delta=0.015)
        self.assertAlmostEqual(s.data.qpos[2], 0.0, places=3)
        self.assertEqual(s._place_goal(), PLACE_DOCK)

    def test_recording_holds_initial_pose_during_preview(self):
        rec = Recording(self.model)
        rec.frames = queue.SimpleQueue()
        rec.start_time = rec.error = None
        rec.last_index = -1
        initial = self.data.qpos.copy()
        with patch("grasp.recording.time.monotonic", return_value=21.0):
            rec.begin_action(self.data, preview_start=20.0)
        self.data.qpos[0] += 0.01
        with patch("grasp.recording.time.monotonic", return_value=21.05):
            rec.sample(self.data)
        index, pose, _ = rec.frames.get_nowait()
        self.assertEqual(index, 25)
        np.testing.assert_array_equal(pose, initial)
        self.assertEqual(rec.frames.get_nowait()[0], 26)

    def test_receipt_and_external_takeover(self):
        s = self.session
        self.wait_ready()
        first = s.command_id
        moving = s.command("forward", expected_id=first)
        self.assertNotEqual(first, moving)
        while s.pending:
            s.tick()
        self.assertFalse(s.ready)
        with self.assertRaises(ValueError):
            s.command("Z", expected_id=moving)
        self.wait_ready()
        self.assertEqual(s.command_id, moving)
        for action in ("stop", "reset", "forward"):
            previous = s.command_id
            s.command(action)
            self.wait_ready()
            with self.assertRaisesRegex(ValueError, "接管"):
                s.command("Z", expected_id=previous)

    def test_nav_fallback_is_one_decision(self):
        s = self.session
        s.nav = Mock()
        s.nav.step.return_value = "timeout"
        self.wait_ready()
        receipt = s.command("nav", station="pick", planner="auto", expected_id=s.command_id)
        self.assertFalse(s.state()["busy"])
        self.assertFalse(s.ready)
        self.wait_ready(2450)
        self.assertEqual(s.command_id, receipt)
        self.assertEqual(s.mode, "manual")
        self.assertEqual(s.planner, "astar")
        self.assertIn("已到达", s.message)
        np.testing.assert_allclose(self.data.qpos[:2], DOCK, atol=0.015)

    def test_carry_and_release_into_basket(self):
        self.lift_object()
        self.session.command("nav", station="place")
        self.assertEqual(self.session.mode, "astar")
        self.finish_nav(PLACE_DOCK)
        self.perform("forward")
        self.perform(*("E" * 5))
        self.assertTrue(self.session.task.held)
        self.assertFalse(self.session.task.success)
        self.session.command("open")
        for _ in range(25):
            self.session.tick()
        self.assertFalse(self.session.task.success)
        for _ in range(100):
            self.session.tick()
        self.assertTrue(self.session.state()["success"])
        self.assertTrue(self.session.task.inside)
        self.session.command("reset")
        self.assertFalse(self.session.task.lifted or self.session.task.success)
        self.assertEqual(self.session.task.phase, "pick")

    def test_ungrasped_cylinder_cannot_score(self):
        self.data.joint("object_pose").qpos[:3] = np.add(BASKET, [0, 0, 0.10])
        self.perform()
        self.assertTrue(self.session.task.inside)
        self.assertFalse(self.session.task.success)

    def test_discrete_grip_and_hold(self):
        self.perform("narrow", "narrow", "widen")
        self.assertAlmostEqual(self.session.state()["gap"], 0.10, places=3)
        self.perform("narrow", fine=True)
        self.assertAlmostEqual(self.session.state()["gap"], 0.098, places=3)
        self.session.command("forward")
        self.session.command("stop")
        self.assertFalse(self.session.pending)
        self.session.tick()
        np.testing.assert_allclose(self.data.ctrl[:2], START, atol=0.001)

    def test_map_rejects_occupied_and_invalid_points(self):
        self.assertTrue(valid_goal(*DOCK))
        self.assertTrue(valid_goal(*PLACE_DOCK))
        for xy in (TABLE[:2], PLACE_TABLE[:2], BOXES[0][:2], [np.nan, 0], [100, 0]):
            self.assertFalse(valid_goal(*xy))
        with self.assertRaises(ValueError):
            self.session.command("nav", point=PLACE_TABLE[:2])

    def finish_nav(self, goal):
        poses = [self.data.qpos[:3].copy()]
        for _ in range(2450):
            self.session.tick()
            poses.append(self.data.qpos[:3].copy())
            if self.session.mode == "manual":
                break
        self.assertIn("已到达", self.session.message)
        np.testing.assert_allclose(self.data.qpos[:2], goal, atol=0.015)
        return np.array(poses)

    def test_astar_detour_and_stop(self):
        goal = (1.6, 1.7)
        self.session.command("nav", point=goal, planner="astar")
        path = np.array(self.session.state()["path"])
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        self.assertGreater(length, np.linalg.norm(np.subtract(goal, START)) + 0.1)
        np.testing.assert_allclose(path[-1], goal)
        self.finish_nav(goal)
        self.session.command("nav", station="pick", planner="astar")
        for _ in range(200):
            self.session.tick()
            if np.linalg.norm(self.data.qvel[:2]) > 0.2:
                break
        self.assertGreater(np.linalg.norm(self.data.qvel[:2]), 0.2)
        stop_at = self.data.qpos[:2].copy()
        self.session.command("stop")
        for _ in range(50):
            self.session.tick()
        np.testing.assert_allclose(self.data.qpos[:2], stop_at, atol=0.02)
        self.assertEqual(self.session.state()["path"], [])
        self.assertEqual(self.session.mode, "manual")

    def test_astar_continuous_cornering_and_docking(self):
        self.session.command("scene", scene_id=13)
        self.session.command("nav", station="pick")
        poses = self.finish_nav(DOCK)
        # Measure physical motion, excluding the initial and final turns in place.
        velocity = np.diff(poses, axis=0) / DT
        moving = np.flatnonzero(np.linalg.norm(velocity[:, :2], axis=1) > 0.04)
        self.assertLessEqual(np.diff(moving).max(), 5)
        self.assertLess(np.abs(np.diff(velocity[:, 2])).max() / DT, 5)
        gap = min(clearance(x, y, self.session.obstacles) for x, y, _ in poses)
        self.assertGreaterEqual(gap, CLEARANCE)
        self.assertLess(np.linalg.norm(poses[-1, :2] - DOCK), 0.008)
        self.assertLess(abs(poses[-1, 2]), 0.012)

    def test_astar_rejects_curve_cutting_through_obstacle(self):
        self.session.command("scene", scene_id=5)
        # This layout has a pillar between the docks. Force a bad shortcut.
        shortcut = np.array([(*START, 0), (0, 0, 0), (*DOCK, 0)])
        with patch("grasp.astar.trajectory", return_value=shortcut):
            self.session.command("nav", station="pick")
        poses = self.finish_nav(DOCK)
        self.assertGreater(np.abs(poses[:, 1]).max(), CLEARANCE)

    def test_in_place_turn_across_angle_wrap(self):
        start = (*START, np.pi - 0.02)
        for goal in (START, (START[0] + 1e-7, START[1])):
            poses = trajectory(start, [goal], -np.pi + 0.02, (), DT)
            self.assertAlmostEqual(poses[-1, 2], np.pi + 0.02)
            self.assertAlmostEqual(np.abs(np.diff(poses[:, 2])).sum(), 0.04)
            self.assertLess(np.linalg.norm(poses[:, :2] - START, axis=1).max(), 1e-5)

    def test_scene_switch_resets_and_routes(self):
        self.assertEqual(len(LAYOUTS), 20)
        seen = set()
        for scene_id in range(1, 21):
            self.session.command("forward")
            self.session.command("scene", scene_id=scene_id)
            self.assertFalse(self.session.pending)
            self.assertEqual(self.session.state()["task_status"], "Pick")
            seen.add(self.session.boxes)
            for i, box in enumerate(self.session.boxes):
                np.testing.assert_allclose(self.data.geom(f"block{i}").xpos[:2], box[:2])
            self.assertTrue(plan(START, DOCK, self.session.obstacles))
        self.assertEqual(len(seen), 20)
        with self.assertRaises(ValueError):
            self.session.command("scene", scene_id=21)
        self.assertEqual(self.session.scene_id, 20)

    def test_contact_and_recovery(self):
        self.session.command("scene", scene_id=5)
        self.data.qpos[0] = self.data.ctrl[0] = -0.68
        self.perform("forward")
        self.assertEqual(self.session.state()["task_status"], "Collision")
        self.perform("back")
        self.assertEqual(self.session.state()["task_status"], "Pick")
        self.assertFalse(self.session.task.collision(self.data))

    def test_nav_only_timeout_does_not_switch_planners(self):
        self.session.nav = Mock()
        self.session.nav.step.return_value = "timeout"
        self.session.command("nav", station="pick", planner="nav")
        self.session.tick()
        self.assertEqual(self.session.state()["task_status"], "Failed")
        self.assertEqual(self.session.planner, "nav")
        self.assertEqual(self.session.mode, "manual")

    def test_policy_timeout_and_stall(self):
        for result in ("timeout", None):
            self.session.reset()
            self.session.nav = Mock()
            self.session.nav.step.return_value = result
            self.session.command("nav", station="pick", planner="auto")
            self.finish_nav(DOCK)
            self.assertEqual(self.session.planner, "astar")
            self.assertTrue(self.session.fallback_reason)
            self.session.command("reset")
            self.assertIsNone(self.session.fallback_reason)
