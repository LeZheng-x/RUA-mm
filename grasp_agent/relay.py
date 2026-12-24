"""One screenshot and recent results in, one validated RUA action out."""

import argparse
import base64
import json
import os
import re
import struct
from getpass import getpass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import config
from rl.grasp.skill import COLORS, SHAPES, Target

from .stats import usage

try:
    local_config = import_module(".local_config", __package__)
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}.local_config":
        raise
    local_config = SimpleNamespace()

SIZE = (1280, 800)
CAMERA_SIZE = (1280, 480)
VALID_SIZES = (SIZE, CAMERA_SIZE)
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

PROMPT = """你操控 RUA 仿真机器人，将抓取桌上的橙色圆柱放进蓝篮。
每次收到的都是动作已完成且机器人停稳后的控制台截图。历史按执行时间从早到晚排列。
只从本轮 actions 选择一个实际动作。返回 JSON，严格使用 {"action":"lower","fine":false} 这样的格式。
不要输出解释、坐标、等待、检查、计划或多步动作。导航、停稳和成功判定由程序负责。
导航一次直接到达，已到达就开始操作。根据腕部画面、俯视图和历史调整末端，打开夹爪，
让圆柱位于两指之间再合拢。held 表示已夹住。夹住后连续分步抬高，确保圆柱底部高过篮沿再导航。
搬运时保持夹持，确认圆柱在篮口中央后再张开。相同步骤可连续多次执行，直到达到所需位置。
抓取桌高 50 cm，圆柱高 16 cm，直径 6 cm。末端以车身为参考。
fine=false 时底盘每步 10 cm 或 10°，末端 2 cm 或 5°，夹爪增量 1 cm。
fine=true 时依次为 2 cm 或 2°、5 mm 或 1°、2 mm。导航、完全张开和合拢用 false。"""


CAMERA_PROMPT = """你操控 RUA 仿真机器人，将抓取桌上的橙色圆柱放进蓝篮。
每次收到的图像是两路原始相机水平拼接图（不含网页按钮或俯视图）：左半幅为 CAM 1 底盘前视（front_rgb），右半幅为 CAM 2 腕部视角（wrist_rgb）。历史按执行时间从早到晚排列。
只从本轮 actions 选择一个实际动作。返回 JSON，严格使用 {"action":"lower","fine":false} 这样的格式。
不要输出解释、坐标、等待、检查、计划或多步动作。导航、停稳和成功判定由程序负责。
导航一次直接到达，已到达就开始操作。根据左图底盘前视、右图腕部画面、状态数值和历史调整末端，打开夹爪，
让圆柱位于两指之间再合拢。held 表示已夹住。夹住后连续分步抬高，确保圆柱底部高过篮沿再导航。
搬运时保持夹持，确认圆柱在篮口中央后再张开。相同步骤可连续多次执行，直到达到所需位置。
抓取桌高 50 cm，圆柱高 16 cm，直径 6 cm。末端以车身为参考。
fine=false 时底盘每步 10 cm 或 10°，末端 2 cm 或 5°，夹爪增量 1 cm。
fine=true 时依次为 2 cm 或 2°、5 mm 或 1°、2 mm。导航、完全张开和合拢用 false。"""


def system_prompt(state, obs_mode="console"):
    if state.get("grasp_mode") != "s0":
        return CAMERA_PROMPT if obs_mode == "camera" else PROMPT
    colors = "、".join(
        f"{k}（{v}）"
        for k, v in (("orange", "橙色"), ("blue", "蓝色"), ("green", "绿色"))
        if k in COLORS
    )
    shapes = "、".join(
        f"{k}（{v}）"
        for k, v in (("cylinder", "圆柱体"), ("box", "长方体"))
        if k in SHAPES
    )
    if obs_mode == "camera":
        obs_desc = (
            "每次收到的图像是两路原始相机水平拼接图（不含网页界面或俯视图）："
            "左半幅为 CAM 1 底盘前视（front_rgb），右半幅为 CAM 2 腕部视角（wrist_rgb）。\n"
        )
        align_desc = "若 release_aligned 为 false，根据左图底盘前视、右图腕部画面和状态数值用底盘或末端移动对准篮口，再张开夹爪。"
    else:
        obs_desc = ""
        align_desc = "若 release_aligned 为 false，根据腕部画面、俯视图和提示用底盘或末端移动对准篮口，再张开夹爪。"
    return f"""你操控 RUA 仿真机器人完成桌面分拣入篮任务。
{obs_desc}抓取桌上有三个物体，其中两个物体颜色相同，一个物体颜色不同。你的任务是分拣出颜色不同的那个物体，并放入蓝色篮子。
每轮根据停稳后的图像、状态和历史，只返回 actions 中的一个动作 JSON。不要解释或输出坐标。
先用 {{"action":"nav_pick","fine":false}} 到达抓取停靠点。
grasp_ready 为 true 时，仔细观察左图底盘前视（front_rgb）和右图腕部相机（wrist_rgb）画面，逐一辨认桌上的三个物体，找出颜色唯一不同的那个物体，判断其颜色与形状并调用 S0，
仅返回 {{"action":"grasp","target":{{"color":"<颜色>","shape":"<形状>"}}}}，target 只含 color 和 shape。
S0 仅支持训练词表内的组合：color 可选 {colors}；shape 可选 {shapes}。不要编造词表以外的颜色或形状。
S0 根据底盘前视和腕部实时画面完成对准、闭合和稳定抬起，随后底盘自动稍微后退避开桌面物体并保持夹爪。
随后立即用 {{"action":"nav_place","fine":false}} 前往放置停靠点。机械臂会在导航开始后的前 2.4 秒平滑收回默认角度，夹爪全程保持。
恢复期间只选择放置导航，不要发其他原子动作。底盘从后退后的安全位置直接转向并导航。
到达放置停靠点后，若 release_aligned 为 true，直接完全张开夹爪，不再移动。
{align_desc}
物体高 16 cm，宽 6 cm。
除 grasp 外动作均只含 action 和布尔 fine。fine=false 时底盘每步 10 cm 或 10°，末端 2 cm 或 5°，
夹爪增量 1 cm。fine=true 时依次为 2 cm 或 2°、5 mm 或 1°、2 mm。导航、完全张开和合拢用 false。"""


def available(state):
    if state.get("grasp_mode") == "s0" and not state["lifted"]:
        if state["grasp_ready"]:
            return {
                "grasp": {
                    "description": "根据画面识别颜色唯一不同的物体，自行组合 color 和 shape 调用 S0 抓取",
                    "colors": list(COLORS),
                    "shapes": list(SHAPES),
                }
            }
        return {"nav_pick": ACTIONS["nav_pick"][1]}
    if state.get("grasp_mode") == "s0" and (
        state.get("arm_recovery_pending") or state.get("arm_recovering")
    ):
        return {"nav_place": ACTIONS["nav_place"][1]}
    actions = {name: label for name, (_, label) in ACTIONS.items()}
    if state["held"] and state["lifted"]:
        del actions["nav_pick"]
    else:
        del actions["nav_place"]
        if state["held"]:
            del actions["nav_pick"]
    if state.get("gap_cm", 0) >= 11 or (
        state.get("grasp_mode") == "s0" and state["held"] and not state["release_aligned"]
    ):
        actions.pop("open")
        actions.pop("widen")
    if state.get("gap_cm", 11) <= 0:
        actions.pop("close")
        actions.pop("narrow")
    if state.get("message", "").startswith("已到达"):
        actions.pop("nav_" + state["station"], None)
    return actions


def validate(decision, actions):
    if isinstance(decision, dict) and decision.get("action") == "grasp":
        if "grasp" not in actions or set(decision) != {"action", "target"}:
            raise ValueError("S0 未就绪，或抓取指令包含多余字段")
        Target.parse(decision["target"])
        return decision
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
    if name == "grasp":
        return {"action": name, "target": decision["target"], "expected_id": expected_id}
    action = ACTIONS[name][0]
    cmd = {"action": action, "fine": decision["fine"], "expected_id": expected_id}
    if action == "nav":
        cmd.update(station=name.removeprefix("nav_"), planner=planner)
    return cmd


def _parse_json_reply(text):
    if not isinstance(text, str):
        raise ValueError("模型返回内容不是文本")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    return json.loads(cleaned)


def _read_sse_completion(response):
    """Aggregate an OpenAI-compatible SSE stream (e.g. Qwen4-Max enable_thinking=True)."""
    content_parts = []
    reasoning_parts = []
    final_usage = None
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        if isinstance(chunk.get("usage"), dict):
            final_usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if isinstance(delta.get("reasoning_content"), str):
            reasoning_parts.append(delta["reasoning_content"])
        if isinstance(delta.get("content"), str):
            content_parts.append(delta["content"])
    message = {"content": "".join(content_parts)}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    result = {"choices": [{"message": message}]}
    if final_usage is not None:
        result["usage"] = final_usage
    return result


def _parse_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"布尔配置值无效: {value!r}")


class ModelAuthError(RuntimeError):
    def __init__(self, sent):
        self.sent = sent
        detail = (
            "请求已带 Bearer 密钥，请核对当前服务地址和该服务签发的密钥"
            if sent
            else "模型请求没有携带密钥，请检查当前配置的 API Key 或使用 --ask-key"
        )
        super().__init__(f"模型认证失败 HTTP 401 · {detail}")


def post(url, body, key=None, timeout=90, *, via_relay=False, calls=None, on_model=None,
         on_prompt=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if via_relay and on_prompt:
        headers["X-RUA-Prompts"] = "1"
    req = Request(url, json.dumps(body, ensure_ascii=False).encode(), headers)

    def read_relay(response):
        if calls is not None:
            read_usage(response.headers, calls)
        if on_model and "X-RUA-Model" in response.headers:
            on_model(json.loads(response.headers["X-RUA-Model"]))
        if on_prompt and response.headers.get("X-RUA-Prompts") == "1":
            payload = json.load(response)
            for prompt in payload["prompts"]:
                on_prompt(prompt)
            return payload["decision"]
        if response.status == 200:
            return json.load(response)

    try:
        with urlopen(req, timeout=timeout) as response:
            if via_relay:
                return read_relay(response)
            ctype = (response.headers.get("Content-Type") or "").lower()
            if body.get("stream") or "text/event-stream" in ctype:
                return _read_sse_completion(response)
            return json.load(response)
    except HTTPError as exc:
        if via_relay:
            read_relay(exc)
        # Only propagate the local adapter's fixed diagnostic, never upstream text.
        if via_relay and exc.code == 502:
            status = exc.headers.get("X-RUA-Model-Auth")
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
        values = json.loads(headers.get("X-RUA-Usage", "[{}]"))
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


# The provider selects the endpoint and key together, even for a relayed model.
# profile -> (provider, model setting, default base URL, default model)
PROFILES = {
    "qwen4": (
        "DASHSCOPE",
        "DASHSCOPE_MODEL",
        "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
        "qwen4-max",
    ),
    "gpt": ("OPENAI", "OPENAI_MODEL", "", ""),
    "kimi": ("MOONSHOT", "MOONSHOT_MODEL", "https://api.moonshot.cn/v1", "kimi-k3.1-pro"),
    "deepseek": ("DEEPSEEK", "DEEPSEEK_MODEL", "https://api.deepseek.com", "deepseek-flash"),
    "deepseek_relay": ("OPENAI", "DEEPSEEK_RELAY_MODEL", "", "deepseek-flash"),
    "minicpm": ("MODELBEST", "MODELBEST_MODEL", "https://api.modelbest.cn/v1", "MiniCPM-V-4.7-1B"),
    "vllm": ("VLLM", "VLLM_MODEL", "", ""),
}


def active_profile():
    profile = os.getenv("RUA_PROFILE", config.ACTIVE_PROFILE)
    if profile not in PROFILES:
        raise ValueError(f"ACTIVE_PROFILE 或 RUA_PROFILE 请选择 {'、'.join(PROFILES)}")
    return profile


def model_config():
    """Resolve the selected model even for a preview without credentials."""
    provider, name, default_base, default_model = PROFILES[active_profile()]
    model = os.getenv(name, getattr(local_config, name, default_model)).strip()
    return provider, name, default_base, model


def settings():
    provider, name, default_base, model = model_config()
    base = getattr(local_config, provider + "_BASE_URL", default_base)
    url = os.getenv(provider + "_BASE_URL", base).strip().rstrip("/")
    if not url or not model:
        raise RuntimeError(f"请设置 {provider}_BASE_URL 和 {name}")
    # An override for another provider must not inherit the local provider's key.
    key_name = provider + "_API_KEY"
    local_key = getattr(local_config, key_name, "") if url == base.rstrip("/") else ""
    key = _prompted_key or os.getenv(key_name, local_key).strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if provider not in ("OPENAI", "VLLM") and not key:
        raise RuntimeError(f"请在 grasp_agent/local_config.py 填写 {key_name}")
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError(f"{key_name} 格式无效，请只填写服务商的密钥")
    return url + "/chat/completions", model, key or None


def decide(observation, calls=None, *, on_prompt=None):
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
        or struct.unpack(">II", raw[16:24]) not in VALID_SIZES
    ):
        raise ValueError("需要 1280×800 控制台截图或 1280×480 纯相机拼接 PNG")
    img_size = struct.unpack(">II", raw[16:24])
    obs_mode = observation.get("obs_mode") or ("camera" if img_size == CAMERA_SIZE else "console")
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
        {"role": "system", "content": system_prompt(state, obs_mode=obs_mode)},
        {"role": "user", "content": content},
    ]
    body = {"model": model, "messages": messages}
    profile = active_profile()
    if profile == "kimi" and model == "kimi-k3.1-pro":
        effort = os.getenv(
            "MOONSHOT_REASONING_EFFORT", getattr(local_config, "MOONSHOT_REASONING_EFFORT", "low")
        )
        if effort not in ("none", "low", "high", "max"):
            raise ValueError("MOONSHOT_REASONING_EFFORT 请选择 none、low、high 或 max")
        body["reasoning_effort"] = effort
    if profile == "qwen4":
        raw_thinking = os.getenv(
            "DASHSCOPE_ENABLE_THINKING",
            getattr(local_config, "DASHSCOPE_ENABLE_THINKING", False),
        )
        enable_thinking = _parse_bool(raw_thinking, default=False)
        body["enable_thinking"] = enable_thinking
        if enable_thinking:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
    if profile in ("deepseek", "deepseek_relay"):
        raw_ds_thinking = os.getenv(
            "DEEPSEEK_THINKING",
            getattr(local_config, "DEEPSEEK_THINKING", "disabled"),
        )
        ds_thinking = str(raw_ds_thinking).strip().lower()
        if ds_thinking not in ("disabled", "enabled"):
            raise ValueError("DEEPSEEK_THINKING 请选择 disabled 或 enabled")
        body["thinking"] = {"type": ds_thinking}
    if profile == "vllm":
        raw_vllm_thinking = os.getenv(
            "VLLM_ENABLE_THINKING",
            getattr(local_config, "VLLM_ENABLE_THINKING", "auto"),
        )
        if raw_vllm_thinking is None or str(raw_vllm_thinking).strip().lower() == "auto":
            vllm_thinking = "grasp" in actions
        else:
            vllm_thinking = _parse_bool(raw_vllm_thinking, default=False)
        body["chat_template_kwargs"] = {"enable_thinking": vllm_thinking}
    if "grasp" in actions:
        correction = (
            '只返回一个 JSON，包含 "action":"grasp" 和 "target":{"color":...,"shape":...}，'
            f'color 只能是 {"/".join(COLORS)}，shape 只能是 {"/".join(SHAPES)}。'
        )
    else:
        correction = '只返回一个可执行动作的 JSON，含 action 和布尔 fine。'
    if model == "MiniCPM-V-4.7-1B":
        # This model sometimes omits fine when the image is the last input.
        content.append({
            "type": "text",
            "text": correction if "grasp" in actions else (
                '只输出一个 JSON 对象，必须同时写出 "action" 和 "fine" 两个字段。'
                'action 只能填 actions 中的英文键名，fine 只能填布尔值 true 或 false。常规动作使用 false。'
            ),
        })
        body["temperature"] = 0
    if os.getenv("RUA_JSON_MODE", "1") != "0" and not body.get("enable_thinking"):
        body["response_format"] = {"type": "json_object"}
    # Repair invalid output once against the same observation, without executing anything.
    for attempt in range(2):
        if on_prompt:
            # Snapshot the messages before a retry appends its correction. The
            # caller stores the original PNG once for all attempts at this step.
            parts = [
                {"type": "image"} if part["type"] == "image_url" else part
                for part in content
            ]
            on_prompt({
                "attempt": attempt + 1,
                "model": model,
                "messages": [messages[0], {"role": "user", "content": parts}, *messages[2:]],
            })
        if calls is not None:
            calls.append({})
        result = post(url, body, key)
        if calls is not None and isinstance(result, dict):
            calls[-1] = usage(result)
        try:
            reply = result["choices"][0]["message"]["content"]
            return validate(_parse_json_reply(reply), actions)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            if attempt:
                raise ValueError("模型连续两次未返回有效离散动作") from exc
            messages.append(
                {
                    "role": "user",
                    "content": "输出无效。" + correction,
                }
            )


class Relay(BaseHTTPRequestHandler):
    """Optional local HTTP adapter. The regular CLI can call decide directly."""

    def end_headers(self):
        self.send_header("X-RUA-Usage", json.dumps(self.calls, separators=(",", ":")))
        super().end_headers()

    calls = ()

    def respond(self, decision, status=200, auth=None):
        self.send_response(status)
        if auth:
            self.send_header("X-RUA-Model-Auth", auth)
        if self.calls:
            self.send_header("X-RUA-Model", json.dumps(model_config()[-1]))
        # Keep the two-field /decide response for clients without prompt logging.
        if self.prompts is not None:
            self.send_header("X-RUA-Prompts", "1")
            decision = {"decision": decision, "prompts": self.prompts}
        data = json.dumps(decision, ensure_ascii=False).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.calls = []
        self.prompts = [] if self.headers.get("X-RUA-Prompts") == "1" else None
        if self.path != "/decide":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 8 * 1024 * 1024:
                return self.send_error(413)
            result = decide(
                json.loads(self.rfile.read(size)), self.calls,
                on_prompt=self.prompts.append if self.prompts is not None else None,
            )
        except ModelAuthError as exc:
            return self.respond(None, 502, "rejected" if exc.sent else "missing")
        except (ValueError, TypeError, KeyError):
            if self.prompts is not None:
                return self.respond(None, 400)
            return self.send_error(400, "Invalid observation or model output")
        except (OSError, RuntimeError):
            if self.prompts is not None:
                return self.respond(None, 502)
            return self.send_error(502, "Model request failed")
        self.respond(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=config.TASKS, default=None,
        help="切换任务（mobile=移动操作，dexterous=灵巧手抓取），默认读取 config.TASK / RUA_TASK",
    )
    parser.add_argument("--ask-key", action="store_true", help="启动时隐藏输入模型密钥")
    args = parser.parse_args()
    try:
        task = config.active_task(args.task)
    except ValueError as exc:
        parser.error(str(exc))
    if task == "dexterous":
        from dexterous import relay as active_relay
        banner = "RUA Dexterous · POST http://127.0.0.1:8766/decide"
    else:
        active_relay = None
        banner = "RUA · POST http://127.0.0.1:8766/decide"
    try:
        if args.ask_key:
            (active_relay.prompt_key if active_relay else prompt_key)()
        model_name = (active_relay.settings if active_relay else settings)()[1]
        print(f"决策模型 · {model_name}", flush=True)
    except (RuntimeError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    handler = active_relay.Relay if active_relay else Relay
    with ThreadingHTTPServer(("127.0.0.1", 8766), handler) as server:
        print(banner, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
