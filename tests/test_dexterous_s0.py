"""Contract, policy, session, and VLM->S0 integration tests for Dexterous S0."""

import base64
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import config
from dexterous import relay as dex_relay
from dexterous.control import Session
from dexterous.model import build_model
from dexterous.servo import load_servo, resolve_checkpoint
from grasp_agent.camera_obs import DEXTEROUS_TILE_SIZE, stitch_rgb_arrays
from rl.dexterous.policy import DexterousGraspPolicy
from rl.dexterous.skill import (
    ARMS,
    COLOR_NAMES,
    CONTRACT,
    HEIGHT,
    SHAPES,
    VIEWS,
    WIDTH,
    DexterousGoal,
    DexterousTarget,
)
from tests.test_dexterous_agent import sample_frame


class DexterousS0Test(unittest.TestCase):
    def test_skill_vocabulary_and_goal_parsing(self):
        self.assertEqual(VIEWS, ("head_rgb", "wrist_rgb"))
        goal = DexterousGoal.parse("right", {"color": "orange", "shape": "cube"})
        self.assertEqual(goal.tokens, (ARMS.index("right"), COLOR_NAMES.index("orange"), SHAPES.index("cube")))
        self.assertIn("右灵巧手", goal.label)
        with self.assertRaises(ValueError):
            DexterousGoal.parse("center", {"color": "orange", "shape": "cube"})
        with self.assertRaises(ValueError):
            DexterousTarget.parse({"color": "purple", "shape": "cube"})
        with self.assertRaises(ValueError):
            DexterousTarget.parse({"color": "orange", "shape": "cube", "extra": 1})

    def test_policy_forward_save_load_and_stream_equivalence(self):
        policy = DexterousGraspPolicy().eval()
        goal = DexterousGoal.parse("left", {"color": "blue", "shape": "cube"})
        rng = np.random.default_rng(7)
        frames = rng.integers(0, 255, size=(3, len(VIEWS), HEIGHT, WIDTH, 3), dtype=np.uint8)

        act = policy.start(goal)
        streamed = np.stack([act(frame, goal) for frame in frames])
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "servo.pt"
            policy.save(ckpt)
            loaded = DexterousGraspPolicy.load(ckpt)
            act2 = loaded.start(goal)
            reloaded = np.stack([act2(frame, goal) for frame in frames])
        np.testing.assert_allclose(streamed, reloaded, atol=1e-6)
        self.assertTrue(np.all(streamed[:, :3] >= -1.0) and np.all(streamed[:, :3] <= 1.0))
        self.assertTrue(np.all(streamed[:, 3] >= 0.0) and np.all(streamed[:, 3] <= 1.0))
        self.assertEqual(CONTRACT["version"], "dexterous-rgb-servo-v1")

    def test_checkpoint_resolution_and_bundled_weights(self):
        with self.assertRaisesRegex(ValueError, "DEXTEROUS_S0_CHECKPOINT 未配置"):
            resolve_checkpoint(None)
        path = resolve_checkpoint(config.DEXTEROUS_S0_CHECKPOINT)
        self.assertTrue(path.is_file())
        loaded = DexterousGraspPolicy.load(path)
        self.assertIsInstance(loaded, DexterousGraspPolicy)

    @patch.dict(os.environ, RUA_PROFILE="vllm", clear=True)
    @patch.object(
        dex_relay,
        "local_config",
        SimpleNamespace(VLLM_BASE_URL="http://127.0.0.1:8000/v1", VLLM_MODEL="test-vlm"),
    )
    @patch("dexterous.relay.post")
    def test_vlm_relay_exposes_s0_grasp_and_auto_enables_thinking(self, post):
        png = stitch_rgb_arrays(
            [
                ("CAM 1: head_rgb", np.zeros((480, 640, 3), dtype=np.uint8)),
                ("CAM 2: left_wrist_rgb", np.zeros((480, 640, 3), dtype=np.uint8)),
                ("CAM 3: right_wrist_rgb", np.zeros((480, 640, 3), dtype=np.uint8)),
            ],
            DEXTEROUS_TILE_SIZE,
        )
        state = {**sample_frame(0), "grasp_mode": "s0", "s0_ready": True}
        actions = dex_relay.available(state)
        self.assertEqual(list(actions), ["grasp"])

        decision = {
            "action": "grasp",
            "arm": "right",
            "target": {"color": "orange", "shape": "cube"},
        }
        post.return_value = {"choices": [{"message": {"content": json.dumps(decision)}}]}
        obs = {
            "image": base64.b64encode(png).decode("ascii"),
            "obs_mode": "camera",
            "state": state,
            "history": [],
        }
        self.assertEqual(dex_relay.decide(obs), decision)
        body = post.call_args.args[1]
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIn("S0", body["messages"][0]["content"])
        self.assertEqual(
            dex_relay.command(decision, "cid-1"),
            {
                "action": "grasp",
                "arm": "right",
                "target": {"color": "orange", "shape": "cube"},
                "expected_id": "cid-1",
            },
        )

    def test_live_session_executes_bundled_dexterous_s0_to_success(self):
        model = build_model()
        with load_servo(model, config.DEXTEROUS_S0_CHECKPOINT, 12.0) as servo:
            for scene_id, arm, color in ((1, "right", "orange"), (3, "left", "green"), (4, "right", "red")):
                session = Session(model, scene_id=scene_id, servo=servo)
                for _ in range(20):
                    session.tick()
                    if session.s0_ready:
                        break
                self.assertTrue(session.s0_ready)
                cid = session.command_id
                target = {"color": color, "shape": "cube"}
                pid = session.preview(
                    "grasp", arm=arm, target=target, expected_id=cid, agent_model="test-vlm"
                )
                session.command(
                    "grasp",
                    arm=arm,
                    target=target,
                    expected_id=cid,
                    preview_id=pid,
                    agent_model="test-vlm",
                )
                self.assertEqual(session.mode, "servo")
                for _ in range(500):
                    session.tick()
                    if session.task.success or session.fault:
                        break
                st = session.state()
                self.assertTrue(st["success"], f"Scene {scene_id} did not succeed: {st['message']}")
                self.assertTrue(st["in_basket"])
                self.assertEqual(st["task_status"], "Success")


if __name__ == "__main__":
    unittest.main()
