"""Render the live simulation in a separate GL context without blocking control."""

import queue
import re
import subprocess
import threading
import time
from copy import copy

import mujoco

from model import ROOT
from viewer import default_camera

SIZE = (1280, 720)
FPS = 25


class Recording:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.frames = None
        self.run_id = None

    def start(self, run_id):
        # Accept exactly one model directory plus a timestamp, or an older client ID.
        if not isinstance(run_id, str) or not re.fullmatch(
            r"(?:[\w-][\w.-]{0,79}/)?[0-9]{8}-[0-9]{6}-[0-9]{6}", run_id
        ):
            raise ValueError("无效录制编号")
        folder = ROOT / "output" / "grasp_agent" / run_id
        target = folder / "mujoco.mp4"
        if not folder.is_dir() or folder.parent.is_symlink() or folder.is_symlink() or target.exists():
            raise ValueError("录制目录不存在或已录制")
        with self.lock:
            if self.frames is not None:
                raise ValueError("已有 MuJoCo 录制任务")
            self.run_id = run_id
            self.error = None
            self.start_time = None
            self.last_index = -1
            self.frames = queue.SimpleQueue()
            self.thread = threading.Thread(
                target=self._encode, args=(self.frames, target), name="MuJoCo video"
            )
            self.thread.start()

    def begin_action(self, data, preview_start=None):
        """Commit the preview only after the command passes the stale-state check."""
        if self.frames is None:
            return
        with self.lock:
            if self.frames is not None and self.start_time is None:
                self.first_index = self.last_index + 1
                self.start_time = preview_start if preview_start is not None else time.monotonic()
        # The encoder repeats this pre-motion pose through the click sequence.
        # Sampling before the first tick keeps both views on the same timeline.
        self.sample(data)

    def pause(self, run_id):
        with self.lock:
            if self.frames is None or run_id != self.run_id:
                raise ValueError("录制编号不匹配")
            if self.start_time is None:
                return 0
            self.start_time = None
            if self.error:
                raise RuntimeError(self.error)
            return self.last_index - self.first_index + 1

    def sample(self, data):
        # Only the simulation thread reads live MuJoCo state. Queue small pose snapshots.
        if self.frames is None or self.start_time is None:
            return
        with self.lock:
            if self.frames is None or self.start_time is None or self.error:
                return
            index = self.first_index + int((time.monotonic() - self.start_time) * FPS)
            if index > self.last_index:
                self.last_index = index
                self.frames.put((index, data.qpos.copy(), data.mocap_pos.copy()))

    def stop(self, run_id=None):
        with self.lock:
            if run_id is not None and self.run_id != run_id:
                raise ValueError("录制编号不匹配")
            if self.frames is None:
                return
            self.start_time = None
            self.frames.put(None)
            self.frames = None
            self.thread.join()
            self.run_id = None
            if self.error:
                raise RuntimeError(self.error)
            return self.last_index + 1

    def _encode(self, frames, target):
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            sample = frames.get()
            if sample is None:
                return
            model = copy(self.model)
            model.vis.global_.offwidth, model.vis.global_.offheight = SIZE
            data = mujoco.MjData(model)
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            command = [
                get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(target),
            ]
            with (
                mujoco.Renderer(model, height=SIZE[1], width=SIZE[0]) as renderer,
                subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
            ):
                last = -1
                while sample is not None:
                    index, qpos, obstacles = sample
                    data.qpos[:] = qpos
                    data.mocap_pos[:] = obstacles
                    mujoco.mj_forward(model, data)
                    default_camera(camera, qpos[:2])
                    renderer.update_scene(data, camera=camera)
                    pixels = renderer.render().tobytes()
                    for _ in range(index - last):
                        encoder.stdin.write(pixels)
                    last = index
                    sample = frames.get()
            if encoder.returncode or last < 0:
                raise RuntimeError("没有生成有效视频帧")
        except (ImportError, OSError, RuntimeError, ValueError, mujoco.FatalError) as exc:
            self.error = f"MuJoCo 录制失败 · {exc}"
