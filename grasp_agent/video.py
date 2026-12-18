"""Capture only action intervals. The model can take arbitrarily long between them."""

import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import relay

FPS = 25


def ffmpeg():
    if path := shutil.which("ffmpeg"):
        return path
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


class ActionVideos:
    def __init__(self, page, url, directory):
        self.page = page
        self.directory = directory
        self.clips = Path(tempfile.mkdtemp(prefix="geopt-video-"))
        self.segments = []
        self.url = url + "/record/"
        self.run_id = f"{directory.parent.name}/{directory.name}"
        self.recording = self.notify("start") is not None

    def notify(self, action):
        try:
            return relay.post(
                self.url + action, {"run_id": self.run_id}, timeout=60
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"MuJoCo 录屏 {action} 失败，请确认控制台为新版 · {exc}",
                file=sys.stderr,
            )
            return None

    @contextmanager
    def action(self, step):
        path = self.clips / f"{step:04}.webm"
        width, height = relay.SIZE
        self.page.screencast.start(
            path=path, fps=FPS, size={"width": width, "height": height}
        )
        try:
            yield
        finally:
            recorded = self.notify("pause") if self.recording else None
            self.page.screencast.stop()
            count = (recorded or {}).get("frames")
            if count == 0:
                # A stale model response was rejected before the simulation moved.
                path.unlink(missing_ok=True)
            else:
                self.segments.append((path, count))

    def close(self):
        if self.recording:
            result = self.notify("stop")
            if result and result.get("frames"):
                print(f"录屏已保存 {self.directory / 'mujoco.mp4'}", flush=True)
        try:
            if self.segments:
                self.export()
        except (
            ImportError,
            OSError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as exc:
            print(
                f"MP4 转码失败 · {exc} · 已保留分段录屏 {self.clips}", file=sys.stderr
            )
        else:
            shutil.rmtree(self.clips, ignore_errors=True)

    def export(self):
        command = [ffmpeg(), "-nostdin", "-v", "error", "-y"]
        entries = []
        for path, count in self.segments:
            # Both views have the same number of frames at each cut. Pad only the
            # last frame if the browser stopped delivering frames before MuJoCo.
            output = path.with_suffix(".mp4")
            args = [*command, "-i", str(path), "-an"]
            if count:
                args += [
                    "-vf",
                    f"fps={FPS},tpad=stop_mode=clone:stop=-1",
                    "-frames:v",
                    str(count),
                ]
            else:
                args += ["-vf", f"fps={FPS}"]
            subprocess.run(
                [
                    *args,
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
                    str(output),
                ],
                check=True,
            )
            entries.append(f"file '{output.name}'\n")
            path.unlink()

        target = self.directory / "console.mp4"
        manifest = self.clips / "clips.ffconcat"
        manifest.write_text("".join(entries), encoding="utf-8")
        subprocess.run(
            [
                *command,
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(manifest),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )
        print(f"录屏已保存 {target}", flush=True)
