"""One console screenshot and dual-arm state in, one validated atomic dexterous action out."""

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

from grasp_agent.stats import usage
from rl.dexterous.skill import (
    ARMS as S0_ARMS,
    COLOR_NAMES as S0_COLORS,
    SHAPES as S0_SHAPES,
    DexterousGoal,
)

try:
    local_config = import_module("grasp_agent.local_config")
except ModuleNotFoundError as exc:
    if exc.name != "grasp_agent.local_config":
        raise
    local_config = SimpleNamespace()

SIZE = (1280, 800)
CAMERA_SIZE = (1440, 360)
VALID_SIZES = (SIZE, CAMERA_SIZE)
ARMS = ("left", "right")
_prompted_key = None

# Pure atomic action vocabulary: 6-axis EE displacement/rotation + Wuji Hand 2 open/close.
ACTIONS = {
    "forward": "末端前移 (+X)",
    "back": "末端后移 (-X)",
    "left": "末端左移 (+Y)",
    "right": "末端右移 (-Y)",
    "up": "末端上移 (+Z)",
    "down": "末端下移 (-Z)",
    "roll_left": "左翻腕 (-X)",
    "roll_right": "右翻腕 (+X)",
    "pitch_up": "仰起 (-Y)",
    "pitch_down": "俯下 (+Y)",
    "yaw_left": "左摆 (+Z)",
    "yaw_right": "右摆 (-Z)",
    "open": "灵巧手完全张开",
    "close": "灵巧手合拢抓取",
    "widen": "灵巧手张开一点",
    "narrow": "灵巧手收紧一点",
}

PROMPT = """你操控 Marvin M6 人形双臂 + 双 Wuji 2 代五指灵巧手，完成桌面小方块抓取入篮任务。
每次收到的都是上一动作停稳后的控制台截图（包含头部全景、左腕视角、右腕视角、桌面俯视工作区、双臂末端 XYZ/RPY 位姿和五指触觉传感读数）。
历史按执行时间从早到晚排列。当前系统仅提供原子动作接口（无底层技能模型）。
每轮只返回一个 JSON 对象，严格使用 {"arm":"right","action":"forward","fine":false} 这样的格式：
- arm 只能是 "left" 或 "right"；
- action 只能是本轮 actions 列表中的英文键名；
- fine 只能是布尔值 true 或 false（open 和 close 必须用 fine=false）。
不要输出解释、额外字段、计划或多步动作。

坐标与动作约定（世界坐标系）：
- +X 为向前（桌深方向），+Y 为向左，+Z 为向上。桌面高度 76 cm，桌面小方块边长 4.8 cm（中心高度约 78.4 cm）。
- 桌面蓝色篮子内尺寸 15 × 15 cm、篮深 5.5 cm（篮沿高度约 82.3 cm），中心位置见状态中的 basket_cm。
- 灵巧手默认手掌朝向桌面（-Z）、手指朝前（+X）。腕部相机位于手腕掌侧，画面上方为手掌与五指、下方为桌面与方块/篮子。
- 末端位置 (ee_cm.left / ee_cm.right) 为手掌抓取中心坐标，ee_rpy_deg 为相对初姿的滚转/俯仰/偏航角（度）。
- fine=false 时：末端平移 3 cm、末端旋转 10°、灵巧手 widen/narrow 变化 20%。
- fine=true 时：末端平移 1 cm、末端旋转 3°、灵巧手 widen/narrow 变化 5%。

操作步骤（必须将目标方块抓取并稳妥放入蓝色篮子才算成功）：
1. 根据目标方块在桌面左右位置选择更近的一只手（左侧方块用 left，右侧方块用 right）。
2. 先保持灵巧手张开，将所选灵巧手平移到目标方块正上方（对齐 X、Y），再逐步执行 down 下降至 Z≈80 cm 左右。
3. 通过腕部相机（上方手掌、下方方块）与俯视图确认方块位于手掌正下方后，执行 close 合拢五指抓住方块，确认 held=true。
4. 抓稳后连续执行 up 抬升方块，确保方块高过蓝色篮沿（lifted=true，末端 Z≥88 cm）。
5. 保持夹持，将手平移到蓝色篮子正上方（使 ee_cm 对齐 basket_cm 的 X、Y），确认方块在篮口中央后执行 open 张开灵巧手，让方块落入篮子并静止。"""


CAMERA_PROMPT = """你操控 Marvin M6 人形双臂 + 双 Wuji 2 代五指灵巧手，完成桌面小方块抓取入篮任务。
每次收到的图像是三路原始相机水平拼接图（不含网页界面或俯视图）：左图为 CAM 1 头部全景（head_rgb），中图为 CAM 2 左腕视角（left_wrist_rgb），右图为 CAM 3 右腕视角（right_wrist_rgb）。
双臂末端位姿（ee_cm、ee_rpy_deg）、篮子坐标（basket_cm）、灵巧手张开度与五指触觉传感读数均在文本 state JSON 中提供。
历史按执行时间从早到晚排列。当前系统仅提供原子动作接口（无底层技能模型）。
每轮只返回一个 JSON 对象，严格使用 {"arm":"right","action":"forward","fine":false} 这样的格式：
- arm 只能是 "left" 或 "right"；
- action 只能是本轮 actions 列表中的英文键名；
- fine 只能是布尔值 true 或 false（open 和 close 必须用 fine=false）。
不要输出解释、额外字段、计划或多步动作。

坐标与动作约定（世界坐标系）：
- +X 为向前（桌深方向），+Y 为向左，+Z 为向上。桌面高度 76 cm，桌面小方块边长 4.8 cm（中心高度约 78.4 cm）。
- 桌面蓝色篮子内尺寸 15 × 15 cm、篮深 5.5 cm（篮沿高度约 82.3 cm），中心位置见状态中的 basket_cm。
- 灵巧手默认手掌朝向桌面（-Z）、手指朝前（+X）。腕部相机位于手腕掌侧，画面上方为手掌与五指、下方为桌面与方块/篮子；在腕部相机中，方块偏画面左侧需向左移（left/+Y），偏画面右侧需向右移（right/-Y）。
- 末端位置 (ee_cm.left / ee_cm.right) 为手掌抓取中心坐标，ee_rpy_deg 为相对初姿的滚转/俯仰/偏航角（度）。
- fine=false 时：末端平移 3 cm、末端旋转 10°、灵巧手 widen/narrow 变化 20%。
- fine=true 时：末端平移 1 cm、末端旋转 3°、灵巧手 widen/narrow 变化 5%。

操作步骤（必须将目标方块抓取并稳妥放入蓝色篮子才算成功）：
1. 根据头部全景中目标方块在桌面左右位置选择更近的一只手（左侧方块用 left，右侧方块用 right）。
2. 先保持灵巧手张开，结合头部全景、对应腕部相机和 ee_cm 将所选灵巧手平移到目标方块正上方（对齐 X、Y），再逐步执行 down 下降至 Z≈80 cm 左右。
3. 通过对应腕部相机（上方手掌、下方方块）确认方块正对五指与手掌正下方后，执行 close 合拢五指抓住方块，确认 held=true。若 close 后 held 仍为 false，说明手掌偏离方块，必须先 open 再根据腕部画面偏移调整 X/Y，不要原地重复开合。
4. 抓稳后连续执行 up 抬升方块，确保方块高过蓝色篮沿（lifted=true，末端 Z≥88 cm）。
5. 保持夹持，将手平移到蓝色篮子正上方（使 ee_cm 对齐 basket_cm 的 X、Y），确认方块在篮口中央后执行 open 张开灵巧手，让方块落入篮子并静止。"""


def system_prompt(state=None, obs_mode="console"):
    if isinstance(state, dict) and state.get("grasp_mode") == "s0" and state.get("s0_ready"):
        colors = "、".join(
            f"{k}（{v}）"
            for k, v in (
                ("orange", "橙色"),
                ("blue", "蓝色"),
                ("green", "绿色"),
                ("red", "红色"),
                ("yellow", "黄色"),
            )
            if k in S0_COLORS
        )
        shapes = "、".join(
            f"{k}（{v}）" for k, v in (("cube", "方块"),) if k in S0_SHAPES
        )
        obs_desc = (
            "每次收到的图像是三路原始相机水平拼接图（不含网页界面或俯视图）："
            "左图为 CAM 1 头部全景（head_rgb），中图为 CAM 2 左腕视角（left_wrist_rgb），"
            "右图为 CAM 3 右腕视角（right_wrist_rgb）。\n"
            if obs_mode == "camera"
            else "每次收到的图像是控制台截图（包含头部全景、左腕视角、右腕视角与桌面俯视图）。\n"
        )
        return f"""你操控 Marvin M6 人形双臂 + 双 Wuji 2 代五指灵巧手，配合高频视觉伺服小模型 S0 完成桌面抓取入篮任务。
{obs_desc}你负责高层语义理解与目标识别，底层精细抓取、抬升、搬运与放入蓝色篮子由 S0 视觉伺服小模型以 50 Hz 高频闭环执行。
请仔细阅读状态中的任务指令（instruction），并结合相机画面确认桌面上的目标物体位置（偏左选 left，偏右选 right）、颜色与形状。
每轮只返回一个 JSON 对象，严格使用以下格式：
{{"action":"grasp","arm":"right","target":{{"color":"orange","shape":"cube"}}}}
要求：
- action 必须为 "grasp"；
- arm 只能是 "left" 或 "right"（根据任务要求与目标物体所在桌面左右侧选择，桌面左侧用 left，右侧用 right）；
- target 只包含 color 和 shape 两个字段；
- S0 支持的词表：color 可选 {colors}；shape 可选 {shapes}。不要编造词表以外的颜色或形状。
不要输出解释、坐标、多余字段或多步计划。"""
    return CAMERA_PROMPT if obs_mode == "camera" else PROMPT


def available(state):
    """Return S0 semantic grasp action when S0 is ready, otherwise atomic actions per arm."""
    if isinstance(state, dict) and state.get("grasp_mode") == "s0" and state.get("s0_ready"):
        return {
            "grasp": {
                "description": "根据任务指令和相机画面识别目标物体的颜色、形状和左右手，调用灵巧手 S0 高频视觉伺服完成抓取入篮",
                "arms": list(S0_ARMS),
                "colors": list(S0_COLORS),
                "shapes": list(S0_SHAPES),
            }
        }
    hand = state.get("hand") or {}
    per_arm = {}
    for arm in ARMS:
        actions = dict(ACTIONS)
        closure = (hand.get(arm) or {}).get("closure")
        if isinstance(closure, (int, float)):
            if closure <= 0.001:
                actions.pop("open", None)
                actions.pop("widen", None)
            if closure >= 0.999:
                actions.pop("close", None)
                actions.pop("narrow", None)
        per_arm[arm] = actions
    return per_arm


def validate(decision, actions):
    if isinstance(decision, dict) and decision.get("action") == "grasp":
        if "grasp" not in actions or set(decision) != {"action", "arm", "target"}:
            raise ValueError("灵巧手 S0 未就绪，或 grasp 指令字段不合法（需严格包含 action、arm、target）")
        DexterousGoal.parse(decision["arm"], decision["target"])
        return decision
    if not isinstance(decision, dict) or set(decision) != {"arm", "action", "fine"}:
        raise ValueError("模型必须严格返回 arm、action、fine 三个字段")
    arm = decision["arm"]
    name = decision["action"]
    fine = decision["fine"]
    if arm not in ARMS or not isinstance(name, str) or type(fine) is not bool:
        raise ValueError("arm 必须为 left/right，action 为字符串，fine 为布尔值")
    arm_actions = actions.get(arm, {}) if isinstance(actions, dict) else {}
    if name not in arm_actions:
        raise ValueError(f"{arm} 手臂当前不可执行动作 {name}")
    if name in ("open", "close") and fine:
        raise ValueError("完全张开或合拢动作必须使用 fine=false")
    return decision


def command(decision, expected_id):
    if decision["action"] == "grasp":
        return {
            "action": "grasp",
            "arm": decision["arm"],
            "target": decision["target"],
            "expected_id": expected_id,
        }
    return {
        "arm": decision["arm"],
        "action": decision["action"],
        "fine": decision["fine"],
        "expected_id": expected_id,
    }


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
        raise RuntimeError(f"模型请求失败 HTTP {exc.code}") from exc


def read_usage(headers, calls):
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
    key = getpass("请输入模型服务的 API Key（输入不回显） ").strip()
    if not key:
        raise ValueError("未输入 API Key")
    _prompted_key = key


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


def settings():
    provider, name, default_base, model = model_config()
    base = getattr(local_config, provider + "_BASE_URL", default_base)
    url = os.getenv(provider + "_BASE_URL", base).strip().rstrip("/")
    if not url or not model:
        raise RuntimeError(f"请设置 {provider}_BASE_URL 和 {name}")
    key_name = provider + "_API_KEY"
    local_key = getattr(local_config, key_name, "") if url == base.rstrip("/") else ""
    key = _prompted_key or os.getenv(key_name, local_key).strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if provider not in ("OPENAI", "VLLM") and not key:
        raise RuntimeError(f"请在 grasp_agent/local_config.py 或环境变量填写 {key_name}")
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError(f"{key_name} 格式无效，请只填写服务商的密钥")
    return url + "/chat/completions", model, key or None


def decide(observation, calls=None, *, on_prompt=None):
    url, model, key = settings()
    if not isinstance(observation, dict) or not isinstance(observation.get("history"), list):
        raise TypeError("需要包含 history 数组的观测对象")
    image = observation["image"]
    raw = base64.b64decode(image, validate=True)
    if (
        not raw.startswith(b"\x89PNG\r\n\x1a\n")
        or len(raw) < 24
        or struct.unpack(">II", raw[16:24]) not in VALID_SIZES
    ):
        raise ValueError("需要 1280×800 控制台截图或 1440×360 纯相机拼接 PNG")
    img_size = struct.unpack(">II", raw[16:24])
    obs_mode = observation.get("obs_mode") or ("camera" if img_size == CAMERA_SIZE else "console")
    state = observation["state"]
    if not isinstance(state, dict) or state.get("task_status") not in ("Grasp", "Lift", "Place"):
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
            "MOONSHOT_REASONING_EFFORT", getattr(local_config, "MOONSHOT_REASONING_EFFORT", "none")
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
            # QwenCloud DashScope thinking mode streams reasoning_content + content via SSE.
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
            '只返回一个 JSON，必须严格包含 "action":"grasp"、"arm"（"left"或"right"）和 '
            f'"target":{{"color":...,"shape":...}}，color 只能是 {"/".join(S0_COLORS)}，'
            f'shape 只能是 {"/".join(S0_SHAPES)}。'
        )
    else:
        correction = (
            '只返回一个可执行动作的 JSON，必须包含 "arm"（"left"或"right"）、'
            '"action"（actions 中键名）和布尔值 "fine"（open/close 用 false）。'
        )
    if model.startswith("MiniCPM"):
        content.append({"type": "text", "text": correction})
        body["temperature"] = 0
    if os.getenv("RUA_JSON_MODE", "1") != "0" and not body.get("enable_thinking"):
        body["response_format"] = {"type": "json_object"}

    for attempt in range(2):
        if on_prompt:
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
                raise ValueError("模型连续两次未返回有效原子动作") from exc
            messages.append({"role": "user", "content": "输出无效。" + correction})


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
                json.loads(self.rfile.read(size)),
                self.calls,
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
    parser.add_argument("--ask-key", action="store_true", help="启动时隐藏输入模型密钥")
    args = parser.parse_args()
    try:
        if args.ask_key:
            prompt_key()
        print(f"决策模型 · {settings()[1]}", flush=True)
    except (RuntimeError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    with ThreadingHTTPServer(("127.0.0.1", 8766), Relay) as server:
        print("RUA Dexterous · POST http://127.0.0.1:8766/decide", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
