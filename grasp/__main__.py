"""Launch with rl/.venv/bin/python -m grasp from the project root."""

import argparse
import base64
import io
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from PIL import Image

from grasp.control import DT, Session
from grasp.observer import observe
from grasp.scene import scene_info
from model import ROOT, build_model

WEB = Path(__file__).with_name("web")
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
        if self.path != "/command" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 512:
                raise ValueError
            cmd = json.loads(self.rfile.read(length))
            if not isinstance(cmd, dict) or not isinstance(cmd.get("action"), str):
                raise TypeError
            if "expected_id" in cmd and not isinstance(cmd["expected_id"], str):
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
        except (TypeError, KeyError, ValueError, OverflowError):
            return self.send_error(400)
        result = queue.Queue(1)
        self.server.commands.put(
            (
                (
                    cmd["action"],
                    cmd.get("fine") is True,
                    point,
                    station,
                    planner,
                    cmd.get("scene_id"),
                    cmd.get("expected_id"),
                ),
                result,
            )
        )
        receipt = result.get()
        self.respond(json.dumps(receipt).encode(), status=400 if receipt["error"] else 200)


def run(server, session, *, viewer):
    # Create the offscreen EGL context before GLFW initializes the desktop display.
    with (
        mujoco.Renderer(session.model, height=480, width=640) as renderer,
        observe(session, viewer) as sync_viewer,
    ):
        server.commands = queue.Queue()
        server.frame = frame(renderer, session)
        server.scene = json.dumps(scene_info(session.scene_id)).encode()
        server.last_view = 0
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"GeoPT  http://127.0.0.1:{server.server_port}", flush=True)
        if sync_viewer:
            print("第三视角 · 左键旋转，右键平移，滚轮缩放，F8 切换跟随底盘", flush=True)
        tick = 0
        deadline = time.monotonic()
        while True:
            while not server.commands.empty():
                args, result = server.commands.get()
                try:
                    command_id = session.command(*args)
                except ValueError as exc:
                    result.put({"error": str(exc)})
                else:
                    if args[0] == "scene":
                        server.scene = json.dumps(scene_info(session.scene_id)).encode()
                        server.frame = frame(renderer, session)
                    result.put({"error": None, "command_id": command_id})
            session.tick()
            if sync_viewer:
                sync_viewer()
            tick += 1
            if tick % 4 == 0 and time.monotonic() - server.last_view < 1:
                server.frame = frame(renderer, session)
            deadline = max(deadline + DT, time.monotonic() - DT)
            time.sleep(max(0, deadline - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, help="Nav latest.pt")
    parser.add_argument(
        "--viewer",
        action=argparse.BooleanOptionalAction,
        default=sys.platform == "win32"
        or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
        help="Open a separate third-person MuJoCo window (default on desktop)",
    )
    args = parser.parse_args()
    path = args.checkpoint or max(
        ROOT.glob("runs/navigation/*/latest.pt"), key=lambda p: p.stat().st_mtime_ns, default=None
    )
    model = build_model(grasp=True)
    nav = None
    if path:
        import torch

        from grasp.nav import Navigator

        torch.set_num_threads(2)
        nav = Navigator(model, path)
        print(f"Nav · {path} · {nav.update}")
    else:
        print("未找到 Nav 权重，使用 A* 导航")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        try:
            run(server, Session(model, nav), viewer=args.viewer)
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
