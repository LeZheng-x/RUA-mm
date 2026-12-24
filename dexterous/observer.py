"""Read-only third-person MuJoCo viewer for the Marvin M6 tabletop grasp session."""

import sys
from contextlib import contextmanager
from copy import copy

import glfw
import mujoco

from viewer import dexterous_camera, open_viewer


@contextmanager
def observe(session, enabled):
    """Yield a per-tick sync function, or None for a web-only session."""
    if not enabled or not glfw.init():
        if enabled:
            print("无法打开第三视角窗口，网页控制台仍可使用。", file=sys.stderr)
        yield None
        return

    model = copy(session.model)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, session.data)
    recenter = False

    def on_key(key):
        nonlocal recenter
        if key == glfw.KEY_F8:
            recenter = True

    with open_viewer(model, data, key_callback=on_key, camera_fn=dexterous_camera) as window:
        def sync():
            nonlocal recenter
            if not window.is_running():
                return
            with window.lock():
                mujoco.mj_copyData(data, model, session.data)
                if recenter:
                    dexterous_camera(window.cam)
                    recenter = False
            window.sync()

        yield sync
