"""Contract tests for the atomic dexterous model adapter (including Qwen4-Max) and loop."""

import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from grasp_agent import relay
from grasp_agent.__main__ import run
from grasp_agent.stats import RunStats, summarize


def make_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", relay.SIZE).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def sample_frame(n, status="Grasp"):
    return {
        "command_id": str(n),
        "scene_id": 1,
        "scene_name": "单物入篮 · 橙色方块",
        "instruction": "使用右灵巧手抓取桌上的橙色小方块，抬起并放入蓝色篮子中。",
        "target_label": "橙色方块",
        "task_status": status,
        "phase": "reach",
        "active_arm": "right",
        "ee": {"left": [0.08, 0.22, 0.89], "right": [0.08 + n * 0.02, -0.22, 0.89]},
        "ee_rpy_deg": {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]},
        "basket_pos": [0.17, 0.0, 0.768],
        "hand": {
            "left": {"closure": 0.0, "open_pct": 100.0, "contact_fingers": 0},
            "right": {"closure": 0.0, "open_pct": 100.0, "contact_fingers": 0},
        },
        "tactile": {
            "left": {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "palm": 0.0},
            "right": {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "palm": 0.0},
        },
        "lift_cm": 0.0,
        "lift_goal_cm": 6.0,
        "held": False,
        "held_by": None,
        "lifted": False,
        "in_basket": False,
        "message": "等待操作",
        "count": n,
        "hint": "抓取橙色方块放入蓝色篮子",
    }


class AgentTest(unittest.TestCase):
    @patch.dict(os.environ, RUA_PROFILE="qwen4", clear=True)
    @patch.object(relay, "local_config", SimpleNamespace())
    @patch("grasp_agent.relay.post")
    def test_qwen4_max_international_profile_non_thinking(self, post):
        with self.assertRaisesRegex(RuntimeError, "DASHSCOPE_API_KEY"):
            relay.settings()
        relay.local_config.DASHSCOPE_API_KEY = "sk-qwen4-test"
        obs = {"image": make_png_b64(), "state": sample_frame(0), "history": []}
        action = {"arm": "right", "action": "forward", "fine": False}
        post.return_value = {
            "choices": [{"message": {"content": json.dumps(action)}}],
            "usage": {"prompt_tokens": 520, "completion_tokens": 28},
        }
        calls = []
        self.assertEqual(relay.decide(obs, calls), action)
        url, body, key = post.call_args.args
        self.assertEqual(
            url,
            "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/chat/completions",
        )
        self.assertEqual(key, "sk-qwen4-test")
        self.assertEqual(body["model"], "qwen4-max")
        self.assertFalse(body["enable_thinking"])
        self.assertNotIn("stream", body)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(summarize(calls)["total_tokens"], 548)

    @patch.dict(os.environ, RUA_PROFILE="qwen4", DASHSCOPE_API_KEY="sk-qwen4-think", DASHSCOPE_ENABLE_THINKING="true", clear=True)
    @patch.object(relay, "local_config", SimpleNamespace())
    @patch("grasp_agent.relay.urlopen")
    def test_qwen4_max_thinking_sse_stream_aggregation(self, mock_urlopen):
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"need to move right arm forward"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"```json\\n{\\"arm\\":\\"right\\","}}]}\n',
            b'data: {"choices":[{"delta":{"content":"\\"action\\":\\"forward\\",\\"fine\\":false}\\n```"}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":600,"completion_tokens":90,"total_tokens":690}}\n',
            b"data: [DONE]\n",
        ]

        class FakeResp:
            headers = {"Content-Type": "text/event-stream"}
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(sse_lines)

        mock_urlopen.return_value = FakeResp()
        obs = {"image": make_png_b64(), "state": sample_frame(0), "history": []}
        calls = []
        decision = relay.decide(obs, calls)
        self.assertEqual(decision, {"arm": "right", "action": "forward", "fine": False})
        req = mock_urlopen.call_args.args[0]
        sent = json.loads(req.data.decode("utf-8"))
        self.assertTrue(sent["enable_thinking"])
        self.assertTrue(sent["stream"])
        self.assertEqual(sent["stream_options"], {"include_usage": True})
        self.assertNotIn("response_format", sent)
        self.assertEqual(summarize(calls)["total_tokens"], 690)

    @patch.dict(os.environ, RUA_PROFILE="deepseek", DEEPSEEK_API_KEY="sk-ds-test", clear=True)
    @patch.object(relay, "local_config", SimpleNamespace())
    @patch("grasp_agent.relay.post")
    def test_deepseek_defaults_thinking_disabled_for_low_latency(self, post):
        obs = {"image": make_png_b64(), "state": sample_frame(0), "history": []}
        action = {"arm": "right", "action": "roll_left", "fine": False}
        post.return_value = {"choices": [{"message": {"content": json.dumps(action)}}]}
        self.assertEqual(relay.decide(obs), action)
        body = post.call_args.args[1]
        self.assertEqual(body["thinking"], {"type": "disabled"})
        os.environ["DEEPSEEK_THINKING"] = "enabled"
        relay.decide(obs)
        self.assertEqual(post.call_args.args[1]["thinking"], {"type": "enabled"})

    @patch.dict(os.environ, RUA_PROFILE="kimi", MOONSHOT_API_KEY="sk-kimi-test", clear=True)
    @patch.object(relay, "local_config", SimpleNamespace())
    @patch("grasp_agent.relay.post")
    def test_kimi_defaults_reasoning_none_for_low_latency(self, post):
        obs = {"image": make_png_b64(), "state": sample_frame(0), "history": []}
        action = {"arm": "left", "action": "down", "fine": False}
        post.return_value = {"choices": [{"message": {"content": json.dumps(action)}}]}
        self.assertEqual(relay.decide(obs), action)
        self.assertEqual(post.call_args.args[1]["reasoning_effort"], "none")

    @patch.dict(os.environ, RUA_PROFILE="vllm", clear=True)
    @patch.object(relay, "local_config", SimpleNamespace())
    @patch("grasp_agent.relay.post")
    def test_vllm_local_profile_no_key_and_thinking_toggle(self, post):
        with self.assertRaisesRegex(RuntimeError, "VLLM_BASE_URL"):
            relay.settings()
        relay.local_config.VLLM_BASE_URL = "http://10.1.64.95:8000/v1/"
        relay.local_config.VLLM_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
        obs = {"image": make_png_b64(), "state": sample_frame(0), "history": []}
        action = {"arm": "right", "action": "forward", "fine": False}
        post.return_value = {
            "choices": [{"message": {"content": json.dumps(action)}}],
            "usage": {"prompt_tokens": 2400, "completion_tokens": 18, "total_tokens": 2418},
        }
        calls = []
        self.assertEqual(relay.decide(obs, calls), action)
        url, body, key = post.call_args.args
        self.assertEqual(url, "http://10.1.64.95:8000/v1/chat/completions")
        self.assertIsNone(key)
        self.assertEqual(body["model"], "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(summarize(calls)["total_tokens"], 2418)

        os.environ["VLLM_ENABLE_THINKING"] = "true"
        os.environ["VLLM_API_KEY"] = "sk-local-optional"
        self.assertEqual(relay.decide(obs), action)
        _, body_think, key_think = post.call_args.args
        self.assertEqual(key_think, "sk-local-optional")
        self.assertEqual(body_think["chat_template_kwargs"], {"enable_thinking": True})

    @patch.dict(os.environ, clear=True)
    def test_provider_switch_keeps_keys_separate(self):
        local = Mock(
            DASHSCOPE_BASE_URL="https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
            DASHSCOPE_MODEL="qwen4-max",
            DASHSCOPE_API_KEY="qwen4-local",
            OPENAI_BASE_URL="https://relay.example/v1",
            OPENAI_MODEL="visual",
            OPENAI_API_KEY="relay-test",
            DEEPSEEK_BASE_URL="https://api.deepseek.com",
            DEEPSEEK_API_KEY="",
            DEEPSEEK_MODEL="deepseek-flash",
            DEEPSEEK_RELAY_MODEL="custom-flash",
            MODELBEST_BASE_URL="https://api.modelbest.cn/v1/",
            MODELBEST_MODEL="MiniCPM-V-4.7-1B",
            MODELBEST_API_KEY="modelbest-test",
        )
        with patch.object(relay, "local_config", local), patch.object(relay.config, "ACTIVE_PROFILE", "qwen4"):
            self.assertEqual(
                relay.settings(),
                (
                    "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/chat/completions",
                    "qwen4-max",
                    "qwen4-local",
                ),
            )
            os.environ["RUA_PROFILE"] = "gpt"
            self.assertEqual(relay.settings()[1:], ("visual", "relay-test"))
            os.environ["RUA_PROFILE"] = "deepseek"
            with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                relay.settings()
            os.environ["DASHSCOPE_BASE_URL"] = "https://other.qwen.example/v1"
            os.environ["RUA_PROFILE"] = "qwen4"
            with self.assertRaisesRegex(RuntimeError, "DASHSCOPE_API_KEY"):
                relay.settings()

    def test_atomic_action_validation_and_bounds(self):
        st = sample_frame(0)
        actions = relay.available(st)
        # Hand starts 100% open (closure=0.0), so open/widen are filtered out.
        self.assertNotIn("open", actions["right"])
        self.assertNotIn("widen", actions["right"])
        self.assertIn("close", actions["right"])
        self.assertIn("forward", actions["right"])
        for rot in ("roll_left", "roll_right", "pitch_up", "pitch_down", "yaw_left", "yaw_right"):
            self.assertIn(rot, actions["right"])
        self.assertEqual(
            relay.validate({"arm": "right", "action": "yaw_left", "fine": True}, actions),
            {"arm": "right", "action": "yaw_left", "fine": True},
        )
        self.assertEqual(
            relay.validate({"arm": "right", "action": "close", "fine": False}, actions),
            {"arm": "right", "action": "close", "fine": False},
        )
        with self.assertRaises(ValueError):
            relay.validate({"arm": "right", "action": "close", "fine": True}, actions)
        with self.assertRaises(ValueError):
            relay.validate({"arm": "center", "action": "forward", "fine": False}, actions)
        with self.assertRaises(ValueError):
            relay.validate({"action": "grasp", "target": {"color": "orange", "shape": "cylinder"}}, actions)

    def test_decision_loop_stops_on_success(self):
        png = make_png_b64()
        console = Mock(agent_model="qwen4-max")
        console.complete.return_value = sample_frame(0)
        console.execute.side_effect = [
            sample_frame(1, "Grasp"),
            sample_frame(2, "Lift"),
            sample_frame(3, "Success"),
        ]
        console.observe.side_effect = lambda f, h: {
            "image": png,
            "state": f,
            "history": list(h),
        }
        with tempfile.TemporaryDirectory() as tmp:
            console.directory = Path(tmp)
            stats = RunStats()
            seq = iter([
                {"arm": "right", "action": "forward", "fine": False},
                {"arm": "right", "action": "close", "fine": False},
                {"arm": "right", "action": "up", "fine": False},
            ])
            result = run(console, lambda obs: next(seq), limit=10, stats=stats)
            self.assertIn("Success", result)
            self.assertEqual(stats.steps, 3)
            self.assertEqual(stats.status, "Success")
            self.assertTrue((Path(tmp) / "actions.jsonl").is_file())
            self.assertTrue((Path(tmp) / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
