"""Run with uv run --no-project --with playwright python -m grasp_agent."""

import argparse
import base64
import json
import re
import shutil
import sys
from collections import deque
from datetime import datetime
from functools import cached_property
from pathlib import Path
from time import monotonic

import config
from grasp_agent.stats import RunStats
from grasp_agent.video import ActionVideos

from . import relay


def summary(frame):
    state = {
        "scene_id": frame["scene_id"],
        "scene_name": frame.get("scene_name"),
        "instruction": frame.get("instruction"),
        "target_label": frame.get("target_label"),
        "task_status": frame["task_status"],
        "phase": frame["phase"],
        "active_arm": frame.get("active_arm"),
        "ee_cm": {
            side: [round(v * 100.0, 1) for v in frame["ee"][side]]
            for side in ("left", "right")
        },
        "ee_rpy_deg": frame.get("ee_rpy_deg"),
        "basket_cm": (
            [round(v * 100.0, 1) for v in frame["basket_pos"]]
            if frame.get("basket_pos")
            else None
        ),
        "hand": frame["hand"],
        "tactile": frame["tactile"],
        "lift_cm": frame.get("lift_cm", 0.0),
        "lift_goal_cm": frame.get("lift_goal_cm", 6.0),
        "held": frame["held"],
        "held_by": frame.get("held_by"),
        "lifted": frame["lifted"],
        "in_basket": frame.get("in_basket", False),
        "message": frame["message"],
        "count": frame["count"],
        "hint": frame["hint"],
    }
    if frame.get("grasp_mode") == "s0":
        state["grasp_mode"] = "s0"
        state["s0_ready"] = bool(frame.get("s0_ready"))
    return state


class Console:
    def __init__(self, page, port, timeout):
        self.page = page
        self.timeout = timeout * 1000
        self.url = f"http://127.0.0.1:{port}"
        self.agent_model = None
        self.timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.videos = None
        page.goto(self.url, wait_until="domcontentloaded")
        page.wait_for_function("Boolean(current)", timeout=10000)
        if not page.evaluate("Boolean(current.command_id)"):
            raise RuntimeError("控制台缺少动作回执，请重启新版 python -m grasp")
        page.wait_for_function(
            "t => current.time !== t", arg=page.evaluate("current.time"), timeout=10000
        )

    def set_model(self, name):
        if isinstance(name, str) and name and name != self.agent_model:
            self.agent_model = name
            self.page.evaluate("name => showAgentModel(name)", name)

    def log_prompt(self, step, prompt):
        record = {"step": step, "image": f"observations/{step:04}.png", **prompt}
        with (self.directory / "prompts.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")

    @cached_property
    def directory(self):
        model = re.sub(r"[^\w.-]+", "_", self.agent_model or "").strip("._")[:80] or "unknown"
        parent = Path("output/grasp_agent") / model
        if parent.is_symlink():
            raise ValueError("模型输出目录不能是符号链接")
        directory = parent / self.timestamp
        directory.mkdir(parents=True)
        print(f"本次记录 {directory}", flush=True)
        return directory

    def complete(self, previous=None, expected=None):
        handle = self.page.wait_for_function(
            """([previous, expected]) => {
                if (document.querySelector('.offline')) throw Error('仿真连接中断');
                if (!current || current.command_id === previous) return false;
                if (expected && current.command_id !== expected) throw Error('外部指令已接管');
                const terminal = ['Success', 'Failed', 'Collision'].includes(current.task_status);
                if (!terminal && !current.ready) return false;
                if (document.querySelector('.agent-pointer')) return false;
                if (!['head_rgb','left_wrist_rgb','right_wrist_rgb'].every(
                    id => $(id).complete && $(id).naturalWidth))
                    return false;
                const {command_id, scene_id, scene_name, instruction, target_label,
                       task_status, phase, active_arm, ee, ee_rpy_deg, basket_pos, hand, tactile,
                       lift_cm, lift_goal_cm, held, held_by, lifted, in_basket, message, count,
                       grasp_mode, s0_ready} = current;
                return {command_id, scene_id, scene_name, instruction, target_label,
                        task_status, phase, active_arm, ee, ee_rpy_deg, basket_pos, hand, tactile,
                        lift_cm, lift_goal_cm, held, held_by, lifted, in_basket, message, count,
                        grasp_mode, s0_ready, hint: $('hint').textContent};
            }""",
            arg=[previous, expected],
            timeout=self.timeout,
            polling=50,
        )
        frame = handle.json_value()
        handle.dispose()
        return frame

    def _capture_camera_stitch(self):
        data_url = self.page.evaluate(
            """() => {
                const cams = [
                    ['head_rgb', 'CAM 1: head_rgb'],
                    ['left_wrist_rgb', 'CAM 2: left_wrist_rgb'],
                    ['right_wrist_rgb', 'CAM 3: right_wrist_rgb'],
                ];
                const tw = 480, th = 360;
                const canvas = document.createElement('canvas');
                canvas.width = tw * cams.length;
                canvas.height = th;
                const ctx = canvas.getContext('2d');
                ctx.font = 'bold 14px sans-serif';
                cams.forEach(([id, label], i) => {
                    const img = $(id);
                    const x = i * tw;
                    ctx.drawImage(img, x, 0, tw, th);
                    const w = ctx.measureText(label).width + 16;
                    ctx.fillStyle = 'rgba(15, 25, 24, 0.75)';
                    ctx.fillRect(x + 8, 8, w, 24);
                    ctx.fillStyle = '#ffffff';
                    ctx.fillText(label, x + 16, 25);
                    if (i > 0) {
                        ctx.fillStyle = '#ffffff';
                        ctx.fillRect(x - 1, 0, 2, th);
                    }
                });
                return canvas.toDataURL('image/png');
            }"""
        )
        return data_url.split(",", 1)[1]

    def observe(self, frame, history):
        obs_mode = config.active_obs_mode()
        if obs_mode == "camera":
            image_b64 = self._capture_camera_stitch()
        else:
            image_b64 = base64.b64encode(self.page.screenshot(type="png", scale="css")).decode("ascii")
        valid = self.page.evaluate(
            """frame => current.command_id === frame.command_id && current.ready &&
                current.phase === frame.phase && current.task_status === frame.task_status &&
                !document.querySelector('.offline')""",
            frame,
        )
        if not valid:
            raise RuntimeError("截图时控制状态改变，已停止")
        return {
            "image": image_b64,
            "obs_mode": obs_mode,
            "state": summary(frame),
            "history": list(history),
        }

    def execute(self, cmd, step):
        if self.videos is None:
            self.videos = ActionVideos(self.page, self.url, self.directory)
        with self.videos.action(step):
            return self._execute(cmd)

    def _submit(self, path, cmd):
        response = self.page.request.post(self.url + path, data=cmd, timeout=10000)
        if (
            path == "/preview"
            and not response.ok
            and "application/json" not in response.headers.get("content-type", "")
        ):
            raise RuntimeError("控制台不支持点击预览，请重启新版 python -m grasp")
        result = response.json()
        if not response.ok or result.get("error"):
            raise RuntimeError(result.get("error") or f"指令提交失败 HTTP {response.status}")
        return result

    def _execute(self, cmd):
        if self.agent_model:
            cmd = {**cmd, "agent_model": self.agent_model}
        preview = self._submit("/preview", cmd)["preview_id"]
        self.page.wait_for_function(
            """([id, expected]) => {
                if (document.querySelector('.offline')) throw Error('仿真连接中断');
                if (!current || current.command_id !== expected) throw Error('外部指令已接管');
                return current.agent_preview?.id === id && completedPreview === id;
            }""",
            arg=[preview, cmd["expected_id"]],
            timeout=10000,
        ).dispose()
        result = self._submit("/command", {**cmd, "preview_id": preview})
        frame = self.complete(cmd["expected_id"], result["command_id"])
        if frame["task_status"] in ("Success", "Failed", "Collision"):
            self.page.wait_for_timeout(750)
        return frame


def run(console, decide, limit, stats=None):
    stats = stats or RunStats()
    try:
        return run_steps(console, decide, limit, stats)
    finally:
        stats.save(console.directory, console.agent_model)


def run_steps(console, decide, limit, stats):
    history = deque(maxlen=5)
    frame = console.complete()
    stats.scene_id = frame["scene_id"]
    for step in range(1, limit + 1):
        if frame["task_status"] in ("Success", "Failed", "Collision"):
            break
        observation = console.observe(frame, history)
        before = len(stats.calls)
        started = monotonic()
        print(f"#{step} 正在请求模型决策 …", flush=True)
        try:
            decision = relay.validate(
                decide(observation), relay.available(observation["state"])
            )
        finally:
            inference = monotonic() - started
            stats.inference += inference
            images = console.directory / "observations"
            images.mkdir(exist_ok=True)
            (images / f"{step:04}.png").write_bytes(base64.b64decode(observation["image"]))
        cmd = relay.command(decision, frame["command_id"])
        arm_zh = "左臂" if decision["arm"] == "left" else "右臂"
        if decision["action"] == "grasp":
            from rl.dexterous.skill import DexterousGoal

            goal = DexterousGoal.parse(decision["arm"], decision["target"])
            print(f"#{step} {arm_zh} · S0 抓取{goal.target.label}并放入蓝色篮子 …", flush=True)
        else:
            label = relay.ACTIONS[decision["action"]]
            print(
                f"#{step} {arm_zh} · {label} {'微调' if decision.get('fine') else ''} …",
                flush=True,
            )
        frame = console.execute(cmd, step)
        stats.steps = step
        state = summary(frame)
        outcome = {
            "task_status": state["task_status"],
            "phase": state["phase"],
            "held": state["held"],
            "held_by": state["held_by"],
            "lift_cm": state["lift_cm"],
            "ee_cm": state["ee_cm"][decision["arm"]],
            "open_pct": state["hand"][decision["arm"]]["open_pct"],
            "message": state["message"],
        }
        history.append({**decision, "result": outcome})
        calls = stats.calls[before:]
        record = {
            "step": step,
            **decision,
            "status": state["task_status"],
            "phase": state["phase"],
            "held": state["held"],
            "lift_cm": state["lift_cm"],
            "inference_seconds": round(inference, 3),
        }
        if calls and all("total_tokens" in call for call in calls):
            record["total_tokens"] = sum(call["total_tokens"] for call in calls)
        if state["task_status"] in ("Failed", "Collision"):
            record["message"] = state["message"]
        with (console.directory / "actions.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"  {state['task_status']} · {state['message']} · 抬升 {state['lift_cm']} cm",
            flush=True,
        )
    status = frame["task_status"]
    stats.status = (
        status if status in ("Success", "Failed", "Collision") else "StepLimit"
    )
    if status == "Success":
        console.page.screenshot(path=console.directory / "success.png")
        return f"Success · {frame.get('target_label', '目标方块')}已放入蓝色篮子"
    if status in ("Failed", "Collision"):
        raise RuntimeError(f"{status} · {frame['message']}")
    raise RuntimeError(f"已完成 {limit} 步，达到本次上限")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=config.TASKS, default="dexterous",
        help="切换任务（mobile=移动操作，dexterous=灵巧手抓取），默认读取 config.TASK / RUA_TASK",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--relay", help="本地决策接口，例如 http://127.0.0.1:8766/decide"
    )
    parser.add_argument(
        "--max-steps", type=int, default=config.AGENT_MAX_STEPS,
        help="每个任务最多执行的智能体原子动作数，默认 %(default)s 步",
    )
    parser.add_argument("--timeout", type=int, default=150, help="单步等待完成超时秒数")
    parser.add_argument("--show", action="store_true", help="显示浏览器窗口")
    parser.add_argument("--ask-key", action="store_true", help="启动时隐藏输入模型密钥")
    parser.add_argument(
        "--snapshot", action="store_true", help="仅截图和保存输入，不请求模型"
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.timeout < 1:
        parser.error("步数和超时必须大于 0")
    if args.ask_key and (args.relay or args.snapshot):
        parser.error("--ask-key 仅用于直接调用模型。使用 --relay 时请在中转进程中设置密钥")
    from playwright.sync_api import Error, sync_playwright
    try:
        if args.ask_key:
            relay.prompt_key()
        if not args.snapshot and not args.relay:
            print(f"决策模型 · {relay.settings()[1]}", flush=True)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
                headless=not args.show,
            )
            context = console = None
            try:
                width, height = relay.SIZE
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                )
                page = context.new_page()
                console = Console(page, args.port, args.timeout)
                if not args.relay or args.snapshot:
                    console.set_model(relay.model_config()[-1])
                if args.snapshot:
                    sample = console.observe(console.complete(), [])
                    (console.directory / "preview.png").write_bytes(base64.b64decode(sample["image"]))
                    (console.directory / "request.json").write_text(
                        json.dumps(sample, ensure_ascii=False)
                    )
                    return

                stats = RunStats()

                def log_prompt(prompt):
                    console.log_prompt(stats.steps + 1, prompt)

                def decide(observation):
                    if args.relay:
                        return relay.post(
                            args.relay,
                            observation,
                            timeout=190,
                            via_relay=True,
                            calls=stats.calls,
                            on_model=console.set_model,
                            on_prompt=log_prompt,
                        )
                    return relay.decide(observation, stats.calls, on_prompt=log_prompt)

                print(run(console, decide, args.max_steps, stats))
            finally:
                try:
                    if context:
                        context.close()
                    if console and console.videos:
                        console.videos.close()
                finally:
                    browser.close()
    except KeyboardInterrupt:
        sys.exit("已退出决策循环，正在执行的动作可在网页按空格停止")
    except (Error, RuntimeError, OSError, ValueError, KeyError, EOFError) as exc:
        sys.exit(f"已停止决策 · {exc}")


if __name__ == "__main__":
    main()
