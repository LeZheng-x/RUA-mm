"""Run with uv run --no-project --with playwright python -m grasp_agent."""

import argparse
import base64
import json
import shutil
import subprocess
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

from . import relay
from .stats import RunStats, summarize


def record_view(port, directory, action):
    try:
        relay.post(
            f"http://127.0.0.1:{port}/record/{action}",
            {"run_id": directory.name},
            timeout=60,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"MuJoCo 录屏 {action} 失败，请确认控制台为新版 · {exc}", file=sys.stderr)
        return False
    if action == "stop":
        print(f"录屏已保存 {directory / 'mujoco.mp4'}", flush=True)
    return True


def save_mp4(source, directory):
    """Keep the original capture until the MP4 is finalized."""
    target = directory / "console.mp4"
    temp = directory / "console.part.mp4"
    try:
        encoder = shutil.which("ffmpeg")
        if not encoder:
            from imageio_ffmpeg import get_ffmpeg_exe

            encoder = get_ffmpeg_exe()
        subprocess.run(
            [
                encoder,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temp),
            ],
            check=True,
        )
        temp.replace(target)
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(
            f"MP4 转码失败，请检查 FFmpeg · {exc} · 原始录屏保存在 {source}",
            file=sys.stderr,
        )
    else:
        source.unlink()
        print(f"录屏已保存 {target}", flush=True)
    finally:
        temp.unlink(missing_ok=True)


def summary(frame):
    state = {
        k: frame[k]
        for k in (
            "scene_id",
            "task_status",
            "phase",
            "held",
            "lifted",
            "in_basket",
            "mode",
            "message",
            "count",
            "station",
            "planner",
        )
    }
    state["height_cm"] = round(frame["height"] * 100, 1)
    state["gap_cm"] = round(frame["gap"] * 100, 1)
    state["hint"] = frame["hint"]
    return state


class Console:
    def __init__(self, page, port, planner, timeout):
        self.page = page
        self.timeout = timeout * 1000
        self.url = f"http://127.0.0.1:{port}"
        page.goto(self.url, wait_until="domcontentloaded")
        page.wait_for_function("Boolean(current)", timeout=10000)
        if not page.evaluate("Boolean(current.command_id)"):
            raise RuntimeError("控制台缺少动作回执，请重启新版 python -m grasp")
        # The first /frame after an idle period may be the cached pre-reset frame.
        page.wait_for_function(
            "t => current.time !== t", arg=page.evaluate("current.time"), timeout=10000
        )
        if planner == "nav" and not page.evaluate("current.nav != null"):
            raise RuntimeError("没有 Nav 权重，请使用 auto 或 astar")
        page.evaluate("planner => $('planner').value = planner", planner)

    def complete(self, previous=None, expected=None):
        # Ignore frames already in flight when the server acknowledged this command.
        # A different command ID means a human or another client took over.
        handle = self.page.wait_for_function(
            """([previous, expected]) => {
                if (document.querySelector('.offline')) throw Error('仿真连接中断');
                if (!current || current.command_id === previous) return false;
                if (expected && current.command_id !== expected) throw Error('外部指令已接管');
                const terminal = ['Success', 'Failed', 'Collision'].includes(current.task_status);
                if (!terminal && !current.ready) return false;
                if (document.querySelector('.agent-pointer')) return false;
                if (!['front_rgb','wrist_rgb'].every(id => $(id).complete && $(id).naturalWidth))
                    return false;
                const {command_id, scene_id, task_status, phase, held, lifted, in_basket,
                       mode, message, count, station, planner, tip, gap} = current;
                return {command_id, scene_id, task_status, phase, held, lifted, in_basket,
                        mode, message, count, station, planner, height: tip[2], gap,
                        hint: $('hint').textContent};
            }""",
            arg=[previous, expected],
            timeout=self.timeout,
            polling=50,
        )
        frame = handle.json_value()
        handle.dispose()
        return frame

    def observe(self, frame, history, path):
        image = self.page.screenshot(path=path, type="png", scale="css")
        # No comparison of pixels or camera motion. Only use a current stable observation.
        valid = self.page.evaluate(
            """frame => current.command_id === frame.command_id && current.ready &&
                current.phase === frame.phase && current.task_status === frame.task_status &&
                !document.querySelector('.offline')""",
            frame,
        )
        if not valid:
            raise RuntimeError("截图时控制状态改变，已停止")
        return {
            "image": base64.b64encode(image).decode("ascii"),
            "state": summary(frame),
            "history": list(history),
        }

    def execute(self, cmd):
        response = self.page.request.post(
            self.url + "/command", data=cmd, timeout=10000
        )
        result = response.json()
        if not response.ok or result.get("error"):
            raise RuntimeError(
                result.get("error") or f"指令提交失败 HTTP {response.status}"
            )
        return self.complete(cmd["expected_id"], result["command_id"])


def run(console, decide, planner, limit, directory, stats=None):
    stats = stats or RunStats()
    try:
        return run_steps(console, decide, planner, limit, directory, stats)
    finally:
        stats.save(directory)


def run_steps(console, decide, planner, limit, directory, stats):
    history = deque(maxlen=5)
    frame = console.complete()
    for step in range(1, limit + 1):
        if frame["task_status"] in ("Success", "Failed", "Collision"):
            break
        observation = console.observe(frame, history, directory / f"{step:04}.png")
        before = len(stats.calls)
        decision = relay.validate(
            decide(observation), relay.available(observation["state"])
        )
        cmd = relay.command(decision, planner, frame["command_id"])
        print(
            f"#{step} {relay.ACTIONS[decision['action']][1]} "
            f"{'微调' if decision['fine'] else ''} …",
            flush=True,
        )
        frame = console.execute(cmd)
        stats.steps = step
        state = summary(frame)
        outcome = {
            k: state[k]
            for k in ("task_status", "phase", "held", "height_cm", "gap_cm", "message")
        }
        history.append({**decision, "result": outcome})
        record = {
            "step": step,
            "command_id": frame["command_id"],
            "before": observation["state"],
            **decision,
            "after": state,
            "usage": summarize(stats.calls[before:]),
        }
        with (directory / "actions.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"  {state['task_status']} · {state['message']} · 末端 {state['height_cm']} cm",
            flush=True,
        )
    status = frame["task_status"]
    stats.status = (
        status if status in ("Success", "Failed", "Collision") else "StepLimit"
    )
    if status == "Success":
        console.page.screenshot(path=directory / "success.png")
        return "Success · 圆柱已放稳"
    if status in ("Failed", "Collision"):
        raise RuntimeError(f"{status} · {frame['message']}")
    raise RuntimeError(f"已完成 {limit} 步，达到本次上限")


def main():
    from playwright.sync_api import Error, sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--relay", help="本地决策接口，例如 http://127.0.0.1:8766/decide"
    )
    parser.add_argument("--planner", choices=["auto", "astar", "nav"], default="astar")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--timeout", type=int, default=150, help="单步等待完成超时秒数")
    parser.add_argument("--show", action="store_true", help="显示浏览器窗口")
    parser.add_argument("--ask-key", action="store_true", help="启动时隐藏输入模型密钥")
    parser.add_argument(
        "--snapshot", action="store_true", help="仅截图和保存输入，不请求模型"
    )
    args = parser.parse_args()
    if args.max_steps < 1 or args.timeout < 1:
        parser.error("步数和超时必须大于 0")
    if args.ask_key and (args.relay or args.snapshot):
        parser.error(
            "--ask-key 仅用于直接调用模型。使用 --relay 时请在中转进程中设置密钥"
        )
    try:
        if args.ask_key:
            relay.prompt_key()
        if not args.snapshot and not args.relay:
            print(f"决策模型 · {relay.settings()[1]}", flush=True)
        directory = Path("output/grasp_agent") / datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
        directory.mkdir(parents=True)
        print(f"本次记录 {directory}", flush=True)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=shutil.which("google-chrome")
                or shutil.which("chromium"),
                headless=not args.show,
            )
            context = video = None
            recording = False
            try:
                width, height = relay.SIZE
                size = {"width": width, "height": height}
                context = browser.new_context(
                    viewport=size,
                    device_scale_factor=1,
                    record_video_dir=None if args.snapshot else directory,
                    record_video_size=None if args.snapshot else size,
                )
                page = context.new_page()
                video = page.video
                if not args.snapshot:
                    recording = record_view(args.port, directory, "start")
                console = Console(page, args.port, args.planner, args.timeout)
                if args.snapshot:
                    sample = console.observe(
                        console.complete(), [], directory / "preview.png"
                    )
                    (directory / "request.json").write_text(
                        json.dumps(sample, ensure_ascii=False)
                    )
                    return

                stats = RunStats()

                def decide(observation):
                    if args.relay:
                        return relay.post(
                            args.relay,
                            observation,
                            timeout=190,
                            via_relay=True,
                            calls=stats.calls,
                        )
                    return relay.decide(observation, stats.calls)

                print(
                    run(console, decide, args.planner, args.max_steps, directory, stats)
                )
                page.wait_for_timeout(1000)
            finally:
                try:
                    if context:
                        context.close()
                    if recording:
                        record_view(args.port, directory, "stop")
                    if video:
                        save_mp4(video.path(), directory)
                finally:
                    browser.close()
    except KeyboardInterrupt:
        sys.exit("已退出决策循环，正在执行的动作可在网页按空格停止")
    except (Error, RuntimeError, OSError, ValueError, KeyError, EOFError) as exc:
        sys.exit(f"已停止决策 · {exc}")


if __name__ == "__main__":
    main()
