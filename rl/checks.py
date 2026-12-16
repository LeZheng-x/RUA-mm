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
from rl.sampling import EpisodeSampler, Sampling
from rl.scenes import FIELD_BOXES, LAYOUTS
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
        self.assertEqual([cfg.video_index(i) for i in (50, 200, 250, 400, 800, 1000)],
                         [None, 0, None, 1, 3, 4])
        self.assertIsNone(cfg.ckpt_path)
        with self.assertRaises(ValueError):
            Run("navigation", ckpt_path="a.pt", resume="b.pt")
        self.assertEqual(cfg.environment().task, "navigation")
        self.assertNotEqual(cfg.environment().seed, cfg.environment(evaluation=True).seed)
        self.assertIsNone(
            arguments(["--target", "goal.npz", "configs/navigation.yaml"]).environment().sampling
        )
        with self.assertRaises(ValueError):
            Run("tracking", sampling={"max_distance": 2.0})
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

    def test_random_references(self):
        model = build_model(training=True)
        sampling = Sampling(paths_per_scene=4, obstacle_yaw=0.65)
        layouts = torch.arange(32) % len(LAYOUTS)

        def draw(task, seed):
            config = Config(task, device="cpu", seed=seed, sampling=sampling)
            sampler = EpisodeSampler(model, config)
            return sampler.sample(layouts, torch.Generator().manual_seed(seed))

        start, ref, walls, quat = draw("tracking", 42)
        self.assertFalse(torch.equal(quat[:, 0], quat[:, 1]))
        # Same scenarios, but navigation exposes only the final pose.
        nav_start, goal, nav_walls, nav_quat = draw("navigation", 42)
        torch.testing.assert_close(
            (nav_start, goal, nav_walls, nav_quat), (start, ref[:, -1:], walls, quat)
        )
        self.assertFalse(torch.equal(draw("navigation", 43)[0], start))
        torch.testing.assert_close(start[:, :3], ref[:, 0, :3])
        distance = (start[:, :2] - goal[:, 0, :2]).norm(dim=1)
        self.assertTrue(
            ((distance >= sampling.min_distance) & (distance <= sampling.max_distance)).all()
        )
        for i in range(len(LAYOUTS)):
            mask = layouts == i
            self.assertTrue((start[mask].std(dim=0) > 0).all())
            self.assertTrue((goal[mask, 0].std(dim=0) > 0).all())
            self.assertGreater(distance[mask].std(), 0)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for i in range(len(start)):
            data.qpos[:] = start[i].numpy()
            data.mocap_pos[:, :2] = walls[i].numpy()
            data.mocap_quat[:] = quat[i].numpy()
            mujoco.mj_forward(model, data)
            self.assertEqual(data.ncon, 0)
            tip = data.body("gripper")
            np.testing.assert_allclose(tip.xpos, ref[i, 0, 3:6].numpy(), atol=2e-6)
            self.assertAlmostEqual(abs(np.dot(tip.xquat, ref[i, 0, 6:].numpy())), 1.0, places=5)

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
    def test_field_crossings(self):
        cfg = arguments(["--smoke", "configs/navigation.yaml"]).environment()
        env = WholeBody(cfg)
        self.assertEqual(env.model.nmocap, len(FIELD_BOXES))
        half = cfg.sampling.field_size / 2
        axes = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]], device=cfg.device)
        for point in (-env.d.qpos[:, :2], env.refs[:, 0, :2]):
            margin = half - (point * axes).sum(1)
            self.assertTrue(((margin >= 0.1199) & (margin <= 0.421)).all())
        boxes = env.d.mocap_pos[:].cpu().numpy().copy()
        np.testing.assert_allclose(boxes[0, :, 2], FIELD_BOXES[:, 2] / 2)
        radii = np.linalg.norm(FIELD_BOXES[:, :2], axis=1) / 2
        xy = boxes[:, :, :2]
        self.assertTrue((np.abs(xy) + radii[None, :, None] <= half).all())
        distances = np.linalg.norm(xy[:, :, None] - xy[:, None], axis=-1)
        self.assertTrue((distances + np.eye(len(radii)) * 2 > radii[:, None] + radii).all())
        self.assertFalse(env.contacts().any())
        self.assertTrue((env.image < 1).flatten(1).any(1).all())
        env.reset(env.ids, initial=True)
        np.testing.assert_allclose(env.d.mocap_pos[:].cpu().numpy(), boxes)

    def test_partial_reset_and_replay(self):
        env = WholeBody(Config("tracking", sampling=Sampling(paths_per_scene=3)))

        def snapshot():
            return tuple(
                x.clone()
                for x in (
                    env.layout,
                    env.refs,
                    env.d.qpos[:],
                    env.d.ctrl[:],
                    env.d.mocap_pos[:],
                    env.d.mocap_quat[:],
                )
            )

        before = snapshot()
        env.reset(env.ids[1:3])
        after = snapshot()
        for old, new in zip(before, after, strict=True):
            torch.testing.assert_close(old[[0, 3]], new[[0, 3]])
        self.assertTrue((before[2][1:3, :2] != after[2][1:3, :2]).any(dim=1).all())
        self.assertFalse(env.contacts().any())
        torch.testing.assert_close(
            env.error(env.target()), torch.zeros((4, 9), device=env.cfg.device), atol=2e-5, rtol=0
        )
        env.reset(env.ids, initial=True)
        torch.testing.assert_close(snapshot(), before)

    def test_navigation_and_reset(self):
        env = WholeBody(Config("navigation", execute=5, eef_rot_tol=0.12))
        self.assertEqual(env.refs.shape[1], 1)
        self.assertFalse(env.contacts().any())
        # One immediate collision, one exact goal and two ongoing episodes.
        env.d.mocap_pos[0, 0, :2] = torch.tensor([0.48, 0.0], device=env.cfg.device)
        env.sim.forward()
        self.assertEqual(env.contacts().tolist(), [True, False, False, False])
        env.refs[1, 0, :3] = env.d.qpos[1, :3]
        env.refs[1, 0, 3:6] = env.d.xpos[1, env.tip]
        env.refs[1, 0, 6:] = env.d.xquat[1, env.tip]
        # Same pose except for a 0.20 rad rotation about the local z axis.
        env.refs[2] = env.refs[1]
        w, x, y, z = env.refs[2, 0, 6:].unbind()
        q = torch.stack((-z, y, -x, w))
        env.refs[2, 0, 6:] = np.cos(0.1) * env.refs[2, 0, 6:] + np.sin(0.1) * q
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
