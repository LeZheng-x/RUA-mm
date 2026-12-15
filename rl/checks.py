"""Run from GeoPT with rl/.venv/bin/python -m unittest rl.checks -v."""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from model import build_model
from rl.drive import DifferentialDrive, body_xy
from rl.environment import Config, WholeBody
from rl.lidar import range_image
from rl.ppo import advantages, likelihood
from rl.reference import demo, load_poses
from rl.scenes import LAYOUTS
from rl.settings import Run, arguments


class Contracts(unittest.TestCase):
    def test_zero_lateral_command_and_wheel_slew(self):
        drive = DifferentialDrive(2, "cpu")
        pose = torch.zeros(2, 3)
        goal = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        for _ in range(100):
            before = drive.command.clone()
            wheels = drive.wheels.clone()
            pose = drive.step(before, goal)
            move = body_xy(pose[:, :2] - before[:, :2], 0.5 * (pose[:, 2] + before[:, 2]))
            self.assertLess(move[:, 1].abs().max(), 1e-6)
            self.assertLessEqual((wheels - drive.wheels).abs().max(), 0.40001)
        self.assertGreater(pose[0, 1], 0.4)
        self.assertGreater(pose[1, 0], 0.85)

    def test_yaml_launch(self):
        cfg = arguments(["--", "configs/navigation.yaml"])
        self.assertTrue(cfg.video and cfg.tensorboard)
        self.assertEqual(cfg.environment().task, "navigation")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.yaml"
            path.write_text(cfg.yaml())
            self.assertEqual(arguments([str(path)]), cfg)
        with self.assertRaises(ValueError):
            Run("navigation", eval_envs=2, video=True, video_env=2)
        with self.assertRaises(ValueError):
            Run("tracking", evaluate="checkpoint.pt", resume="checkpoint.pt")

    def test_nearest_return(self):
        points = torch.tensor(
            [[[1.0, 0.0, 0.12], [0.5, 0.0, 0.12], [0.0, 1.0, 0.0], [0.0, -0.2, 0.12]]]
        )
        image = range_image(points, torch.tensor([[True, True, True, False]]))
        self.assertEqual(int((image < 1).sum()), 1)
        self.assertAlmostEqual(image[0, 0, 0].item(), 0.1)

    def test_ppo_prefix_and_terminal(self):
        a = torch.zeros(2, 5, 9)
        d = torch.distributions.Normal(a.clone(), torch.ones_like(a))
        used = torch.tensor([1, 5])
        before = likelihood(d, a, used)[0]
        a[:, 1:] = 1
        after = likelihood(d, a, used)[0]
        self.assertEqual(before[0], after[0])
        self.assertGreater(before[1], after[1])
        adv = advantages(
            torch.tensor([[1.0], [10.0]]),
            torch.tensor([[0.0], [0.9]]),
            torch.zeros(2, 1),
            torch.ones(1),
        )
        torch.testing.assert_close(adv, torch.tensor([[1.0], [10.9]]))

    def test_reference_and_collision(self):
        m = build_model(training=True)
        d = mujoco.MjData(m)
        for name, boxes in LAYOUTS.items():
            rows = demo(m, name, 100)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            d.mocap_pos[:, :2] = boxes
            for i, row in enumerate(rows):
                d.qpos[:3] = row[:3]
                u = i / 100
                d.qpos[3:] = m.key("home").qpos[3:] + np.array(
                    [0.18, 0.12, -0.15, 0.12, 0.15, 0.2]
                ) * u * u * (3 - 2 * u)
                mujoco.mj_forward(m, d)
                self.assertEqual(d.ncon, 0, name)
                np.testing.assert_allclose(d.body("gripper").xpos, row[3:6], atol=1e-5)
        d.mocap_pos[0, :2] = d.qpos[:2]
        mujoco.mj_forward(m, d)
        self.assertGreater(d.ncon, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "track.npz"
            np.savez(path, base=rows[:, :3], eef=rows[:, 3:])
            np.testing.assert_allclose(load_poses(path, "tracking"), rows, atol=1e-6)
            with self.assertRaises(ValueError):
                load_poses(path, "navigation")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class Vectorized(unittest.TestCase):
    def test_navigation_and_reset(self):
        env = WholeBody(Config("navigation", execute=5))
        self.assertEqual(env.refs.shape[1], 1)
        self.assertFalse(env.contacts().any())
        # One immediate collision, one exact goal and two ongoing episodes.
        env.d.mocap_pos[0, 0, :2] = torch.tensor([0.48, 0.0], device=env.cfg.device)
        env.sim.forward()
        self.assertEqual(env.contacts().tolist(), [True, False, False, False])
        env.refs[1, 0, :3] = env.d.qpos[1, :3]
        env.refs[1, 0, 3:6] = env.d.xpos[1, env.tip]
        env.refs[1, 0, 6:] = env.d.xquat[1, env.tip]
        action = torch.zeros((4, 50, 9), device=env.cfg.device)
        frames = []

        def capture(world, success, collision, done):
            if not frames:
                frames.append(
                    (world.ticks.clone(), world.d.mocap_pos[0, 0, 0].item(), done.clone())
                )

        start = env.lidar.pattern.start
        reward, discount, used, info = env.step(action, on_tick=capture)
        self.assertEqual(frames[0][0].tolist(), [1, 1, 1, 1])
        self.assertAlmostEqual(frames[0][1], 0.48, places=4)
        self.assertEqual(frames[0][2].tolist(), [True, True, False, False])
        self.assertEqual(env.lidar.pattern.start, start + env.lidar.pattern.samples)
        torch.testing.assert_close(info["components"].sum(1), reward)
        self.assertEqual(info["collision"].tolist(), [True, False, False, False])
        self.assertEqual(info["success"].tolist(), [False, True, False, False])
        self.assertEqual(used.tolist(), [1, 1, 5, 5])
        self.assertEqual(env.ticks.tolist(), [0, 0, 5, 5])
        self.assertTrue((discount[:2] == 0).all())
        self.assertTrue(reward[0] < -7 and reward[1] > 7)
        self.assertFalse(env.contacts().any())
        self.assertTrue((env.image < 1).any())
