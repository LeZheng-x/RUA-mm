"""Tests for pure multi-camera stitching and OBS_MODE prompt/size handling."""

import base64
import json
import os
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import config
from dexterous import relay as dex_relay
from grasp_agent import relay as mobile_relay
from grasp_agent.camera_obs import (
    DEXTEROUS_CAMERA_SIZE,
    DEXTEROUS_TILE_SIZE,
    MOBILE_CAMERA_SIZE,
    MOBILE_TILE_SIZE,
    stitch_rgb_arrays,
)
from tests.test_dexterous_agent import sample_frame as dex_frame
from tests.test_grasp_agent import frame as mobile_frame


class CameraObsTest(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    def test_obs_mode_config_and_env_override(self):
        with patch.object(config, "OBS_MODE", "camera"):
            self.assertEqual(config.active_obs_mode(), "camera")
            os.environ["RUA_OBS_MODE"] = "console"
            self.assertEqual(config.active_obs_mode(), "console")
            self.assertEqual(config.active_obs_mode("camera"), "camera")
        os.environ["RUA_OBS_MODE"] = "invalid"
        with self.assertRaises(ValueError):
            config.active_obs_mode()

    @patch.dict(os.environ, RUA_PROFILE="vllm", clear=True)
    @patch.object(
        mobile_relay,
        "local_config",
        SimpleNamespace(VLLM_BASE_URL="http://127.0.0.1:8000/v1", VLLM_MODEL="test-vlm"),
    )
    @patch("grasp_agent.relay.post")
    def test_mobile_relay_accepts_two_camera_stitch_and_uses_camera_prompt(self, post):
        png = stitch_rgb_arrays(
            [
                ("CAM 1: front_rgb", np.zeros((480, 640, 3), dtype=np.uint8)),
                ("CAM 2: wrist_rgb", np.full((480, 640, 3), 120, dtype=np.uint8)),
            ],
            MOBILE_TILE_SIZE,
        )
        self.assertEqual(struct.unpack(">II", png[16:24]), MOBILE_CAMERA_SIZE)
        state = {**mobile_frame(1), "grasp_mode": "s0", "grasp_ready": True}
        action = {"action": "grasp", "target": {"color": "orange", "shape": "cylinder"}}
        post.return_value = {"choices": [{"message": {"content": json.dumps(action)}}]}
        obs = {
            "image": base64.b64encode(png).decode("ascii"),
            "obs_mode": "camera",
            "state": state,
            "history": [],
        }
        self.assertEqual(mobile_relay.decide(obs), action)
        body = post.call_args.args[1]
        sys_msg = body["messages"][0]["content"]
        self.assertIn("两路原始相机水平拼接图", sys_msg)
        self.assertNotIn("俯视图", sys_msg.split("若 release_aligned 为 false")[1])
        # Default "auto" enables thinking on grasp_ready odd-color recognition step.
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})

        # Non-grasp step keeps thinking disabled for low latency under default "auto".
        nav_state = {**mobile_frame(0), "grasp_mode": "s0", "grasp_ready": False}
        nav_action = {"action": "nav_pick", "fine": False}
        post.return_value = {"choices": [{"message": {"content": json.dumps(nav_action)}}]}
        self.assertEqual(
            mobile_relay.decide({**obs, "state": nav_state}),
            nav_action,
        )
        self.assertEqual(
            post.call_args.args[1]["chat_template_kwargs"], {"enable_thinking": False}
        )

        # Explicit env overrides still take precedence on both grasp_ready and non-grasp steps.
        os.environ["VLLM_ENABLE_THINKING"] = "false"
        post.return_value = {"choices": [{"message": {"content": json.dumps(action)}}]}
        self.assertEqual(mobile_relay.decide(obs), action)
        self.assertEqual(
            post.call_args.args[1]["chat_template_kwargs"], {"enable_thinking": False}
        )

        os.environ["VLLM_ENABLE_THINKING"] = "true"
        post.return_value = {"choices": [{"message": {"content": json.dumps(nav_action)}}]}
        self.assertEqual(mobile_relay.decide({**obs, "state": nav_state}), nav_action)
        self.assertEqual(
            post.call_args.args[1]["chat_template_kwargs"], {"enable_thinking": True}
        )

    @patch.dict(os.environ, RUA_PROFILE="vllm", clear=True)
    @patch.object(
        dex_relay,
        "local_config",
        SimpleNamespace(VLLM_BASE_URL="http://127.0.0.1:8000/v1", VLLM_MODEL="test-vlm"),
    )
    @patch("dexterous.relay.post")
    def test_dexterous_relay_accepts_three_camera_stitch_and_uses_camera_prompt(self, post):
        png = stitch_rgb_arrays(
            [
                ("CAM 1: head_rgb", np.zeros((480, 640, 3), dtype=np.uint8)),
                ("CAM 2: left_wrist_rgb", np.full((480, 640, 3), 80, dtype=np.uint8)),
                ("CAM 3: right_wrist_rgb", np.full((480, 640, 3), 160, dtype=np.uint8)),
            ],
            DEXTEROUS_TILE_SIZE,
        )
        self.assertEqual(struct.unpack(">II", png[16:24]), DEXTEROUS_CAMERA_SIZE)
        action = {"arm": "right", "action": "forward", "fine": False}
        post.return_value = {"choices": [{"message": {"content": json.dumps(action)}}]}
        obs = {
            "image": base64.b64encode(png).decode("ascii"),
            "obs_mode": "camera",
            "state": dex_frame(0),
            "history": [],
        }
        self.assertEqual(dex_relay.decide(obs), action)
        body = post.call_args.args[1]
        sys_msg = body["messages"][0]["content"]
        self.assertIn("三路原始相机水平拼接图", sys_msg)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

        os.environ["VLLM_ENABLE_THINKING"] = "auto"
        self.assertEqual(dex_relay.decide(obs), action)
        self.assertEqual(
            post.call_args.args[1]["chat_template_kwargs"], {"enable_thinking": False}
        )


if __name__ == "__main__":
    unittest.main()
