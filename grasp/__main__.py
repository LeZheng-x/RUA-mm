"""Launch with rl/.venv/bin/python -m grasp from the project root."""

import argparse
import base64
import io
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from PIL import Image

import config
from grasp.control import DT, Session
from grasp.observer import observe
from grasp.recording import Recording
from grasp.scene import LAYOUTS, layout_boxes, scene_info
from model import ROOT, build_model
from rl.grasp.skill import Target

WEB = Path(__file__).with_name("web")
DESKTOP = sys.platform in ("win32", "darwin") or bool(
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
)
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


def frame(renderer, session):
    state = session.state()
    for name in ("front_rgb", "wrist_rgb"):
        renderer.update_scene(session.data, camera=name)
        buffer = io.BytesIO()
        Image.fromarray(renderer.render()).save(buffer, format="JPEG", quality=88)
        state[name] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return json.dumps(state).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in FILES:
            name, mime = FILES[self.path]
            self.respond((WEB / name).read_bytes(), mime)
        elif self.path == "/scene":
            self.respond(self.server.scene)
        elif self.path == "/frame":
            self.server.last_view = time.monotonic()
            self.respond(self.server.frame)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/preview", "/command", "/record/start", "/record/stop", "/record/pause"):
            return self.send_error(400)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 512:
                raise ValueError
            cmd = json.loads(self.rfile.read(length))
            if self.path.startswith("/record/"):
                if not isinstance(cmd, dict) or not isinstance(cmd.get("run_id"), str):
                    raise ValueError
                recorder = self.server.recording
                if self.path == "/record/start":
                    recorder.start(cmd["run_id"])
                    return self.respond(b"{}")
                if self.path == "/record/stop":
                    count = recorder.stop(cmd["run_id"])
                else:
                    count = recorder.pause(cmd["run_id"])
                return self.respond(json.dumps({"frames": count}).encode())
            if not isinstance(cmd, dict) or not isinstance(cmd.get("action"), str):
                raise TypeError
            if cmd["action"] == "grasp" and set(cmd) - {
                "action", "target", "expected_id", "agent_model", "preview_id"
            }:
                raise ValueError
            if "expected_id" in cmd and not isinstance(cmd["expected_id"], str):
                raise TypeError
            if "agent_model" in cmd and not isinstance(cmd["agent_model"], str):
                raise TypeError
            if "preview_id" in cmd and not isinstance(cmd["preview_id"], str):
                raise TypeError
            planner = cmd.get("planner", "astar")
            if not isinstance(planner, str):
                raise TypeError
            station = cmd.get("station")
            if station is not None and not isinstance(station, str):
                raise TypeError
            point = cmd.get("point")
            if point is not None:
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError
                point = list(map(float, point))
        except RuntimeError as exc:
            return self.respond(json.dumps({"error": str(exc)}).encode(), status=500)
        except (TypeError, KeyError, ValueError, OverflowError):
            return self.send_error(400)
        result = queue.Queue(1)
        args = dict(
            action=cmd["action"], fine=cmd.get("fine") is True, station=station,
            expected_id=cmd.get("expected_id"), agent_model=cmd.get("agent_model"),
            target=cmd.get("target"),
        )
        if self.path == "/command":
            args.update(
                point=point, planner=planner, scene_id=cmd.get("scene_id"),
                preview_id=cmd.get("preview_id"),
            )
        self.server.commands.put((self.path, args, result))
        receipt = result.get()
        self.respond(json.dumps(receipt).encode(), status=400 if receipt["error"] else 200)


@contextmanager
def auto_agent(port):
    """Run the browser in its own uv environment and allow it to finalize the recording."""
    command = [
        "uv", "run", "--no-project", "--with", "playwright",
    ]
    if not shutil.which("ffmpeg"):
        command.extend(["--with", "imageio-ffmpeg"])
    command.extend(["python", "-m", "grasp_agent", "--task", "mobile", "--port", str(port)])
    if config.SHOW_BROWSER and DESKTOP:
        command.append("--show")
    print("自动启动视觉智能体 · A* 导航", flush=True)
    try:
        process = subprocess.Popen(command, cwd=ROOT, start_new_session=os.name == "posix")
    except FileNotFoundError:
        sys.exit("找不到 uv，请安装 uv 并确认可以从终端运行")
    try:
        yield process
    finally:
        if process.poll() is None:
            if os.name == "posix":
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()


def run(server, session, *, viewer, agent_auto=False):
    # Create the offscreen EGL context before GLFW initializes the desktop display.
    with (
        mujoco.Renderer(session.model, height=480, width=640) as renderer,
        observe(session, viewer) as sync_viewer,
    ):
        server.commands = queue.Queue()
        server.recording = Recording(session.model)
        server.frame = frame(renderer, session)
        server.scene = json.dumps(scene_info(session.scene_id)).encode()
        server.last_view = 0
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"RUA  http://127.0.0.1:{server.server_port}", flush=True)
        if sync_viewer:
            print("第三视角 · 左键旋转，右键平移，滚轮缩放，F8 切换跟随底盘", flush=True)
        try:
            if agent_auto:
                with auto_agent(server.server_port) as agent:
                    simulate(server, session, renderer, sync_viewer, agent)
            else:
                simulate(server, session, renderer, sync_viewer)
        finally:
            server.shutdown()
            server.recording.stop()


def simulate(server, session, renderer, sync_viewer, agent=None):
    tick = 0
    deadline = time.monotonic()
    preview_start = None
    while True:
        if agent is not None and agent.poll() is not None:
            if agent.returncode:
                print("智能体已退出，控制台可继续手动操作。按 Ctrl+C 关闭仿真。", flush=True)
            else:
                print("智能体已完成，按 Ctrl+C 关闭仿真。", flush=True)
            agent = None
        while not server.commands.empty():
            path, args, result = server.commands.get()
            try:
                if path == "/preview":
                    preview_id = session.preview(**args)
                    preview_start = time.monotonic()
                    result.put({"error": None, "preview_id": preview_id})
                    continue
                command_id = session.command(**args)
            except ValueError as exc:
                result.put({"error": str(exc)})
            else:
                if session.agent_action:
                    start = preview_start if args["preview_id"] else None
                    server.recording.begin_action(session.data, start)
                preview_start = None
                if args["action"] == "scene":
                    server.scene = json.dumps(scene_info(session.scene_id)).encode()
                    server.frame = frame(renderer, session)
                result.put({"error": None, "command_id": command_id})
        if preview_start is not None and time.monotonic() - preview_start > 10:
            session.agent_preview = None
            preview_start = None
        session.tick()
        server.recording.sample(session.data)
        if sync_viewer:
            sync_viewer()
        tick += 1
        if tick % 4 == 0 and time.monotonic() - server.last_view < 1:
            server.frame = frame(renderer, session)
        deadline = max(deadline + DT, time.monotonic() - DT)
        time.sleep(max(0, deadline - time.monotonic()))


def _extract_task(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--task", choices=config.TASKS, default=None)
    known, rest = pre.parse_known_args(argv)
    return config.active_task(known.task), rest


def main(argv=None):
    try:
        task, rest = _extract_task(argv)
    except ValueError as exc:
        sys.exit(f"任务配置无效 · {exc}")
    if task == "dexterous":
        from dexterous.console import main as dexterous_main

        return dexterous_main(rest)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=config.TASKS, default=task,
        help="切换任务（mobile=移动操作，dexterous=灵巧手抓取），默认读取 config.TASK / RUA_TASK",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--scene", type=int, help=f"覆盖 config.py 的 MOBILE_SCENE_ID（1 至 {len(LAYOUTS)}）"
    )
    parser.add_argument(
        "--agent_auto", "--agent-auto", action="store_true",
        help="启动控制台后自动运行视觉智能体，默认在后台录制浏览器画面",
    )
    parser.add_argument("--checkpoint", type=Path, help="Nav latest.pt")
    parser.add_argument(
        "--grasp-mode", choices=("direct", "s0"),
        help="覆盖 config.py 的 AGENT_GRASP_MODE，也可单独启动 S0 控制台",
    )
    parser.add_argument("--s0-checkpoint", type=Path, help="覆盖 config.py 的 S0_CHECKPOINT")
    parser.add_argument(
        "--viewer",
        action=argparse.BooleanOptionalAction,
        default=DESKTOP,
        help="Open a separate third-person MuJoCo window (default on desktop)",
    )
    args = parser.parse_args(rest)
    grasp_mode = args.grasp_mode or (config.AGENT_GRASP_MODE if args.agent_auto else "direct")
    if grasp_mode not in ("direct", "s0"):
        parser.error('config.py 中的 AGENT_GRASP_MODE 必须为 "direct" 或 "s0"')
    if args.s0_checkpoint and grasp_mode != "s0":
        parser.error("--s0-checkpoint 仅适用于 --grasp-mode s0")
    target = None
    if grasp_mode == "s0":
        try:
            target = Target.parse(config.S0_TARGET)
        except ValueError as exc:
            parser.error(f"config.py 中的 S0_TARGET 无效 · {exc}")
    scene_id = args.scene if args.scene is not None else config.MOBILE_SCENE_ID
    try:
        layout_boxes(scene_id)
    except ValueError:
        parser.error(f"config.py 中的 MOBILE_SCENE_ID 必须是 1 到 {len(LAYOUTS)} 的整数")
    print(f"场景 {scene_id:02} · {LAYOUTS[scene_id - 1][0]}", flush=True)
    path = args.checkpoint or max(
        ROOT.glob("runs/navigation/*/latest.pt"), key=lambda p: p.stat().st_mtime_ns, default=None
    )
    model = build_model(grasp=True, grasp_target=target, grasp_seed=scene_id)
    servo_context = nullcontext()
    if target:
        from grasp.servo import load_servo

        servo_context = load_servo(
            model, target, args.s0_checkpoint or config.S0_CHECKPOINT, config.S0_TIMEOUT
        )
    nav = None
    if path:
        import torch

        from grasp.nav import Navigator

        torch.set_num_threads(2)
        nav = Navigator(model, path)
        print(f"Nav · {path} · {nav.update}")
    else:
        print("未找到 Nav 权重，使用 A* 导航")
    try:
        with servo_context as servo, ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            session = Session(model, nav, scene_id=scene_id, servo=servo)
            run(server, session, viewer=args.viewer, agent_auto=args.agent_auto)
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
