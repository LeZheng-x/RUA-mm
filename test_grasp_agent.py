"""Contract tests for the browser-independent model adapter and decision loop."""

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from grasp_agent import relay
from grasp_agent.__main__ import run
from grasp_agent.stats import summarize


def frame(n, status="Pick"):
    return {
        "command_id": str(n),
        "scene_id": 1,
        "task_status": status,
        "mode": "manual",
        "phase": "pick",
        "held": False,
        "lifted": False,
        "in_basket": False,
        "message": "手动控制",
        "count": n,
        "station": "pick",
        "planner": None,
        "height": 0.73 - n * 0.02,
        "gap": 0.11,
        "hint": "抓取圆柱",
    }


class AgentTest(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    def test_provider_switch_keeps_keys_separate(self):
        config = Mock(
            ACTIVE_PROFILE="gpt", OPENAI_BASE_URL="https://relay.example/v1",
            OPENAI_MODEL="visual", OPENAI_API_KEY="relay-test",
            DEEPSEEK_BASE_URL="https://api.deepseek.com", DEEPSEEK_API_KEY="",
            DEEPSEEK_MODEL="deepseek-flash", DEEPSEEK_RELAY_MODEL="custom-flash",
        )
        with patch.object(relay, "config", config):
            self.assertEqual(relay.settings()[1:], ("visual", "relay-test"))
            config.ACTIVE_PROFILE = "deepseek"
            with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                relay.settings()
            os.environ.update(OPENAI_API_KEY="relay-env", DEEPSEEK_API_KEY="official-test")
            self.assertEqual(relay.settings(), (
                "https://api.deepseek.com/chat/completions", "deepseek-flash", "official-test"
            ))
            os.environ["GEOPT_PROFILE"] = "deepseek_relay"
            self.assertEqual(relay.settings(), (
                "https://relay.example/v1/chat/completions", "custom-flash", "relay-env"
            ))

    def test_loop_repeats_real_motion_and_stops_on_success(self):
        console = Mock()
        console.complete.return_value = frame(0)
        console.execute.side_effect = [
            (frame(i, "Success" if i == 7 else "Pick"), [f"{i:04}.png"])
            for i in range(1, 8)
        ]
        console.observe.side_effect = lambda s, h, _: {"state": s, "history": list(h)}
        model = Mock(return_value={"action": "lower", "fine": False})
        with tempfile.TemporaryDirectory() as tmp:
            result = run(console, model, "astar", 10, Path(tmp))
            records = [json.loads(line) for line in (Path(tmp) / "actions.jsonl").read_text().splitlines()]
            self.assertEqual(records[-1]["clicks"], ["0007.png"])
            self.assertEqual(records[-1]["clip"], "actions/0007.mp4")
        self.assertIn("Success", result)
        self.assertEqual(model.call_count, 7)
        self.assertEqual(console.execute.call_count, 7)
        last = model.call_args.args[0]["history"]
        self.assertEqual(
            [step["result"]["height_cm"] for step in last], [69, 67, 65, 63, 61]
        )
        for i, call in enumerate(console.execute.call_args_list):
            self.assertEqual(
                call.args[0], {"expected_id": str(i), "action": "Z", "fine": False}
            )

    def test_reject_non_actions(self):
        for invalid in ("check", "wait", "reset", "nav_place", "open", "finish"):
            with self.subTest(invalid), self.assertRaises(ValueError):
                relay.validate(
                    {"action": invalid, "fine": False},
                    relay.available(dict(frame(0), gap_cm=11)),
                )
        for bad in (
            {"action": "lower", "fine": "false"},
            {"action": "raise", "count": 5},
            [],
        ):
            with self.assertRaises(ValueError):
                relay.validate(bad, relay.ACTIONS)

    @patch.dict(os.environ, OPENAI_BASE_URL="http://localhost/v1", OPENAI_MODEL="mock")
    @patch("grasp_agent.relay.post")
    def test_bad_output_is_bounded_and_context_is_recent(self, post):
        from io import BytesIO

        from PIL import Image

        image = BytesIO()
        Image.new("RGB", relay.SIZE).save(image, "PNG")
        data = {
            "image": base64.b64encode(image.getvalue()).decode(),
            "state": frame(0),
            "history": list(range(8)),
        }
        post.return_value = {
            "usage": {"prompt_tokens": 42, "completion_tokens": 9},
            "choices": [{"message": {"content": '{"action":"check","fine":false}'}}],
        }
        calls = []
        with self.assertRaisesRegex(ValueError, "连续两次"):
            relay.decide(data, calls)
        self.assertEqual(summarize(calls)["total_tokens"], 102)
        self.assertEqual(post.call_count, 2)
        content = post.call_args.args[1]["messages"][1]["content"]
        context = json.loads(content[0]["text"])
        self.assertEqual(context["history"], [3, 4, 5, 6, 7])
        self.assertIn("nav_pick", context["actions"])
        self.assertNotIn("nav_place", context["actions"])
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

    @patch.dict(
        os.environ,
        GEOPT_INPUT_PER_MILLION="2",
        GEOPT_OUTPUT_PER_MILLION="10",
        GEOPT_CURRENCY="CNY",
    )
    def test_partial_usage_and_billing(self):
        calls = []
        relay.read_usage(
            {
                "X-GeoPT-Usage": json.dumps(
                    [
                        {
                            "input_tokens": 2000,
                            "output_tokens": 50,
                            "cost": 0.03,
                            "currency": "CNY",
                        },
                        {"input_tokens": 1000, "output_tokens": 100},
                        {},
                    ]
                )
            },
            calls,
        )
        data = summarize(calls)
        self.assertEqual(data["total_tokens"], 3150)
        self.assertEqual(data["requests"], 3)
        self.assertEqual(data["cost_requests"], 2)
        self.assertEqual(data["cost"], 0.033)
        self.assertIsNone(summarize([{}])["total_tokens"])
        self.assertIsNone(summarize([{}])["cost"])
        calls[0]["currency"] = "USD"
        self.assertIsNone(summarize(calls)["cost"])
