"""No display or checkpoint required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from grasp.scene import DOCK, OBJECT
from rl.grasp.policy import GraspPolicy
from rl.grasp.simulation import Table, Teacher, rollout, sample_layout
from rl.grasp.skill import HEIGHT, PERIOD, SHAPES, TARGETS, VIEWS, WIDTH, Target


class GraspSkillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = Table("cylinder")

    def setUp(self):
        self.layout = sample_layout(np.random.default_rng(43), self.table.shape)
        self.table.reset(self.layout)

    def test_semantic_contract(self):
        self.assertEqual(VIEWS, ("front_rgb", "wrist_rgb"))
        with self.assertRaises(TypeError):
            Target(color="blue", shape="box", position="left")
        with self.assertRaises(ValueError):
            Target("blue", "unknown")
        rng = np.random.default_rng(23)
        seen = set()
        for shape in SHAPES:
            for _ in range(32):
                layout = sample_layout(rng, shape)
                a, b, c = layout.targets
                self.assertEqual(a.color, b.color)
                self.assertEqual(a.shape, c.shape)
                self.assertEqual(len(set(layout.targets)), 3)
                seen.update(layout.targets)
        self.assertEqual(set(TARGETS), seen)
        self.assertEqual(len({t.tokens for t in TARGETS}), len(TARGETS))

    def test_continuous_commands(self):
        table = self.table
        table.step([0.33, -0.17, 0.05, 0.86])
        np.testing.assert_allclose(table.data.ctrl[table.arm.fingers], 0.055 * 0.86)
        np.testing.assert_allclose(table.data.ctrl[:2], DOCK)
        self.assertAlmostEqual(table.data.time, PERIOD)
        table.step([0, 0, 0, 0.77])
        np.testing.assert_allclose(table.data.ctrl[table.arm.fingers], 0.055 * 0.77)
        with self.assertRaises(ValueError):
            table.step([np.nan, 0, 0, 1])

    def test_visual_feedback_only(self):
        goal = self.layout.targets[0]
        frames = []

        def act(rgb, target):
            self.assertEqual(goal, target)
            self.assertEqual(rgb.shape, (2, HEIGHT, WIDTH, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            frames.append(rgb)
            return [0.7, 0, 0, 0.74]

        class FakeRenderer:
            def update_scene(self, data, camera):
                self.data = data

            def render(self, out):
                out.fill(round(self.data.time * 10))

        rollout(self.table, FakeRenderer(), 0, goal, act, decisions=4)
        self.assertEqual([int(f[0, 0, 0, 0]) for f in frames], list(range(4)))

    def test_actual_lift_and_wrong_object(self):
        table = self.table
        table.image = lambda _: None
        self.addCleanup(delattr, table, "image")
        for i, goal in enumerate(self.layout.targets):
            table.reset(self.layout)
            teacher = Teacher(table, self.layout.xy[i])
            self.assertEqual(
                rollout(table, None, i, goal, lambda *_, t=teacher: t.action()), "success"
            )
            self.assertEqual(table.held(), [i])
            self.assertGreater(table.data.geom(table.items[i]).xpos[2], OBJECT[2] + 0.05)
            np.testing.assert_allclose(table.data.ctrl[:2], DOCK)
        table.reset(self.layout)
        wrong = Teacher(table, self.layout.xy[1])
        self.assertEqual(
            rollout(table, None, 0, self.layout.targets[0], lambda *_: wrong.action()),
            "wrong_object",
        )

    def test_checkpoint_and_stream_equivalence(self):
        policy = GraspPolicy().eval()
        goal = self.layout.targets[0]
        rgb = np.random.default_rng(43).integers(256, size=(4, 2, HEIGHT, WIDTH, 3), dtype=np.uint8)
        with torch.no_grad():
            batch, _ = policy(torch.from_numpy(rgb)[None], torch.tensor([goal.tokens]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "servo.pt"
            policy.save(path)
            loaded = GraspPolicy.load(path)
            act = loaded.start(goal)
            actions = np.stack([act(pair, goal) for pair in rgb])
            np.testing.assert_allclose(batch[0].numpy(), actions, atol=1e-6)
            self.assertEqual(actions.shape, (4, 4))
            self.assertTrue(np.all(np.abs(actions[:, :3]) <= 1))
            self.assertTrue(np.all((0 < actions[:, 3]) & (actions[:, 3] < 1)))
            np.testing.assert_allclose(loaded.start(goal)(rgb[0], goal), actions[0])
            with self.assertRaises(ValueError):
                act(rgb[0], self.layout.targets[1])
            torch.save({"targets": []}, path)
            with self.assertRaises(ValueError):
                GraspPolicy.load(path)


if __name__ == "__main__":
    unittest.main()
