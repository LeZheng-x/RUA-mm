"""One screenshot and recent results in, one validated GeoPT action out."""

import argparse
import base64
import json
import os
import struct
from getpass import getpass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .stats import usage

try:
    config = import_module(".local_config", __package__)
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}.local_config":
        raise
    config = SimpleNamespace()

SIZE = (1280, 800)
_prompted_key = None
# Model name -> (existing /command action, meaning)
ACTIONS = {
    "nav_pick": ("nav", "导航至抓取停靠点"),
    "nav_place": ("nav", "导航至放置停靠点"),
    "forward": ("forward", "底盘前进"),
    "back": ("back", "底盘后退"),
    "left": ("left", "底盘左转"),
    "right": ("right", "底盘右转"),
    "extend": ("E", "前伸"),
    "retract": ("C", "后收"),
    "move_left": ("A", "末端左移"),
    "move_right": ("D", "末端右移"),
    "raise": ("Q", "抬高"),
    "lower": ("Z", "降低"),
    "yaw_left": ("O", "左摆"),
    "yaw_right": ("P", "右摆"),
    "pitch_up": ("I", "仰起"),
    "pitch_down": ("U", "俯下"),
    "roll_left": ("Y", "左翻腕"),
    "roll_right": ("T", "右翻腕"),
    "open": ("open", "完全张开"),
    "close": ("close", "合拢"),
    "widen": ("widen", "张开一点"),
    "narrow": ("narrow", "收紧一点"),
}

PROMPT = """你操控 GeoPT 仿真机器人，将抓取桌上的橙色圆柱放进蓝篮。
每次收到的都是动作已完成且机器人停稳后的控制台截图。历史按执行时间从早到晚排列。
只从本轮 actions 选择一个实际动作。返回 JSON，严格使用 {"action":"lower","fine":false} 这样的格式。
不要输出解释、坐标、等待、检查、计划或多步动作。导航、停稳和成功判定由程序负责。
导航一次直接到达，已到达就开始操作。根据腕部画面、俯视图和历史调整末端，打开夹爪，
让圆柱位于两指之间再合拢。held 表示已夹住。夹住后连续分步抬高，确保圆柱底部高过篮沿再导航。
搬运时保持夹持，确认圆柱在篮口中央后再张开。相同步骤可连续多次执行，直到达到所需位置。
抓取桌高 50 cm，圆柱高 16 cm，直径 6 cm。末端以车身为参考。
fine=false 时底盘每步 10 cm 或 10°，末端 2 cm 或 5°，夹爪增量 1 cm。
fine=true 时依次为 2 cm 或 2°、5 mm 或 1°、2 mm。导航、完全张开和合拢用 false。"""


def available(state):
    actions = {name: label for name, (_, label) in ACTIONS.items()}
    if state["held"] and state["lifted"]:
        del actions["nav_pick"]
    else:
        del actions["nav_place"]
        if state["held"]:
            del actions["nav_pick"]
    if state.get("gap_cm", 0) >= 11:
        actions.pop("open")
        actions.pop("widen")
    if state.get("gap_cm", 11) <= 0:
        actions.pop("close")
        actions.pop("narrow")
    if state.get("message", "").startswith("已到达"):
        actions.pop("nav_" + state["station"], None)
    return actions


def validate(decision, actions):
    if not isinstance(decision, dict) or set(decision) != {"action", "fine"}:
        raise ValueError("模型必须返回 action 和 fine 两个字段")
    name = decision["action"]
    if (
        not isinstance(name, str)
        or name not in actions
        or type(decision["fine"]) is not bool
    ):
        raise ValueError("动作不在当前动作列表中，或 fine 不是布尔值")
    if name in ("nav_pick", "nav_place", "open", "close") and decision["fine"]:
        raise ValueError("导航及全开合动作必须使用 fine=false")
    return decision


def command(decision, planner, expected_id):
    name = decision["action"]
    action = ACTIONS[name][0]
    cmd = {"action": action, "fine": decision["fine"], "expected_id": expected_id}
    if action == "nav":
        cmd.update(station=name.removeprefix("nav_"), planner=planner)
    return cmd


class ModelAuthError(RuntimeError):
    def __init__(self, sent):
        self.sent = sent
        detail = (
            "请求已带 Bearer 密钥，请核对当前服务地址和该服务签发的密钥"
            if sent
            else "模型请求没有携带密钥，请检查当前配置的 API Key 或使用 --ask-key"
        )
        super().__init__(f"模型认证失败 HTTP 401 · {detail}")


def post(url, body, key=None, timeout=90, *, via_relay=False, calls=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = Request(url, json.dumps(body, ensure_ascii=False).encode(), headers)
    try:
        with urlopen(req, timeout=timeout) as response:
            if via_relay and calls is not None:
                read_usage(response.headers, calls)
            return json.load(response)
    except HTTPError as exc:
        if via_relay and calls is not None:
            read_usage(exc.headers, calls)
        # Only propagate the local adapter's fixed diagnostic, never upstream text.
        if via_relay and exc.code == 502:
            status = exc.headers.get("X-GeoPT-Model-Auth")
            if status in ("missing", "rejected"):
                raise ModelAuthError(status == "rejected") from None
        if exc.code == 401:
            if via_relay:
                raise RuntimeError(
                    "决策接口 HTTP 401 · 请检查 --relay 是否指向 /decide。"
                    "OpenAI 兼容中转站地址应配置在 OPENAI_BASE_URL 中"
                ) from None
            raise ModelAuthError(bool(key)) from None
        raise RuntimeError(f"中转请求失败 HTTP {exc.code}") from exc


def read_usage(headers, calls):
    # Keep /decide's two-field action JSON compatible with existing clients.
    try:
        values = json.loads(headers.get("X-GeoPT-Usage", "[{}]"))
        if isinstance(values, list) and all(isinstance(v, dict) for v in values):
            calls.extend(usage({"usage": v}) for v in values)
            return
    except ValueError:
        pass
    calls.append({})


def prompt_key():
    global _prompted_key
    key = getpass("请输入模型中转站的 API Key（输入不回显） ").strip()
    if not key:
        raise ValueError("未输入 API Key")
    _prompted_key = key


def settings():
    profile = os.getenv("GEOPT_PROFILE", getattr(config, "ACTIVE_PROFILE", "gpt"))
    if profile not in ("gpt", "deepseek", "deepseek_relay"):
        raise ValueError("ACTIVE_PROFILE 请选择 gpt、deepseek 或 deepseek_relay")
    official = profile == "deepseek"
    provider = "DEEPSEEK" if official else "OPENAI"
    base = getattr(config, provider + "_BASE_URL", "https://api.deepseek.com" if official else "")
    url = os.getenv(provider + "_BASE_URL", base).strip().rstrip("/")
    name = {"gpt": "OPENAI_MODEL", "deepseek": "DEEPSEEK_MODEL",
            "deepseek_relay": "DEEPSEEK_RELAY_MODEL"}[profile]
    model = os.getenv(name, getattr(config, name, "" if profile == "gpt" else "deepseek-flash")).strip()
    if not url or not model:
        raise RuntimeError(f"请设置 {provider}_BASE_URL 和 {name}")
    # An override for another provider must not inherit the local provider's key.
    key_name = provider + "_API_KEY"
    local_key = getattr(config, key_name, "") if url == base.rstrip("/") else ""
    key = _prompted_key or os.getenv(key_name, local_key).strip()
    if official and not key:
        raise RuntimeError("请在 grasp_agent/local_config.py 填写 DEEPSEEK_API_KEY")
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError(f"{key_name} 格式无效，请只填写服务商的密钥")
    return url + "/chat/completions", model, key or None


def decide(observation, calls=None):
    url, model, key = settings()
    if not isinstance(observation, dict) or not isinstance(
        observation.get("history"), list
    ):
        raise TypeError("需要包含 history 数组的观测对象")
    image = observation["image"]
    raw = base64.b64decode(image, validate=True)
    if (
        not raw.startswith(b"\x89PNG\r\n\x1a\n")
        or len(raw) < 24
        or struct.unpack(">II", raw[16:24]) != SIZE
    ):
        raise ValueError("需要 1280×800 PNG 截图")
    state = observation["state"]
    if not isinstance(state, dict) or state.get("task_status") not in ("Pick", "Place"):
        raise ValueError("仅接受活动任务的观测")
    actions = available(state)
    context = {
        "state": state,
        "history": observation["history"][-5:],
        "actions": actions,
    }
    content = [
        {"type": "text", "text": json.dumps(context, ensure_ascii=False)},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
    ]
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": content},
    ]
    body = {"model": model, "messages": messages}
    if os.getenv("GEOPT_JSON_MODE", "1") != "0":
        body["response_format"] = {"type": "json_object"}
    # Repair invalid output once against the same observation, without executing anything.
    for attempt in range(2):
        if calls is not None:
            calls.append({})
        result = post(url, body, key)
        if calls is not None and isinstance(result, dict):
            calls[-1] = usage(result)
        try:
            reply = result["choices"][0]["message"]["content"]
            return validate(json.loads(reply), actions)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            if attempt:
                raise ValueError("模型连续两次未返回有效离散动作") from exc
            messages.append(
                {
                    "role": "user",
                    "content": "输出无效。只返回一个可执行动作的 JSON，含 action 和布尔 fine。",
                }
            )


class Relay(BaseHTTPRequestHandler):
    """Optional local HTTP adapter. The regular CLI can call decide directly."""

    def end_headers(self):
        self.send_header("X-GeoPT-Usage", json.dumps(self.calls, separators=(",", ":")))
        super().end_headers()

    calls = ()

    def do_POST(self):
        self.calls = []
        if self.path != "/decide":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 8 * 1024 * 1024:
                return self.send_error(413)
            result = decide(json.loads(self.rfile.read(size)), self.calls)
        except ModelAuthError as exc:
            self.send_response(502)
            self.send_header(
                "X-GeoPT-Model-Auth", "rejected" if exc.sent else "missing"
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        except (ValueError, TypeError, KeyError):
            return self.send_error(400, "Invalid observation or model output")
        except (OSError, RuntimeError):
            return self.send_error(502, "Model request failed")
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask-key", action="store_true", help="启动时隐藏输入模型密钥")
    args = parser.parse_args()
    try:
        if args.ask_key:
            prompt_key()
        print(f"决策模型 · {settings()[1]}", flush=True)
    except (RuntimeError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    with ThreadingHTTPServer(("127.0.0.1", 8766), Relay) as server:
        print("GeoPT · POST http://127.0.0.1:8766/decide", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
