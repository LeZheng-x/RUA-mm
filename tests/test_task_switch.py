"""Tests for config-driven task switching (mobile vs dexterous) and bundled S0 checkpoint."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import config
from grasp import __main__ as grasp_cli
from grasp.servo import resolve_checkpoint
from grasp_agent import __main__ as agent_cli
from grasp_agent import relay as mobile_relay
from rl.grasp.policy import GraspPolicy
import simulate


class TaskSwitchTest(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    def test_config_task_and_scene_selection(self):
        with patch.object(config, "TASK", "mobile"):
            self.assertEqual(config.active_task(), "mobile")
            self.assertEqual(config.active_scene_id(), config.MOBILE_SCENE_ID)
        with patch.object(config, "TASK", "dexterous"):
            self.assertEqual(config.active_task(), "dexterous")
            self.assertEqual(config.active_scene_id(), config.DEXTEROUS_SCENE_ID)
        os.environ["RUA_TASK"] = "dexterous"
        with patch.object(config, "TASK", "mobile"):
            self.assertEqual(config.active_task(), "dexterous")
            self.assertEqual(config.active_scene_id(), config.DEXTEROUS_SCENE_ID)
            self.assertEqual(config.active_task("mobile"), "mobile")
        os.environ["RUA_TASK"] = "invalid"
        with self.assertRaises(ValueError):
            config.active_task()

    @patch.dict(os.environ, clear=True)
    def test_cli_entrypoints_dispatch_to_dexterous(self):
        with (
            patch.object(config, "TASK", "dexterous"),
            patch("dexterous.console.main") as dex_console,
            patch("dexterous.agent.main") as dex_agent,
            patch("dexterous.simulate.main") as dex_sim,
        ):
            grasp_cli.main(["--scene", "2"])
            dex_console.assert_called_once_with(["--scene", "2"])

            agent_cli.main(["--max-steps", "10"])
            dex_agent.assert_called_once_with(["--max-steps", "10"])

            simulate.main(["--headless", "--steps", "3"])
            dex_sim.assert_called_once_with(["--headless", "--steps", "3"])

    @patch.dict(os.environ, clear=True)
    def test_cli_task_flag_overrides_config_task(self):
        with (
            patch.object(config, "TASK", "mobile"),
            patch("dexterous.console.main") as dex_console,
            patch("dexterous.agent.main") as dex_agent,
            patch("dexterous.simulate.main") as dex_sim,
        ):
            grasp_cli.main(["--task", "dexterous", "--port", "8777"])
            dex_console.assert_called_once_with(["--port", "8777"])

            agent_cli.main(["--task", "dexterous", "--port", "8777"])
            dex_agent.assert_called_once_with(["--port", "8777"])

            simulate.main(["--task", "dexterous", "--headless"])
            dex_sim.assert_called_once_with(["--headless"])

    @patch.dict(os.environ, RUA_PROFILE="vllm", clear=True)
    @patch.object(mobile_relay, "local_config", SimpleNamespace(
        VLLM_BASE_URL="http://10.1.64.95:8000/v1",
        VLLM_MODEL="Qwen/Qwen4-35B-A3B-FP8",
    ))
    def test_mobile_relay_supports_vllm_without_key(self):
        self.assertEqual(
            mobile_relay.settings(),
            ("http://10.1.64.95:8000/v1/chat/completions", "Qwen/Qwen4-35B-A3B-FP8", None),
        )

    def test_bundled_s0_checkpoint_loads_cleanly(self):
        path = resolve_checkpoint(config.S0_CHECKPOINT)
        self.assertTrue(path.is_file())
        policy = GraspPolicy.load(path)
        self.assertIsInstance(policy, GraspPolicy)


if __name__ == "__main__":
    unittest.main()
