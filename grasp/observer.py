"""Read-only third-person view of the live grasp session."""

import sys
from contextlib import contextmanager
from copy import copy

import glfw
import mujoco

from viewer import open_viewer


@contextmanager
def observe(session, enabled):
    """Yield a per-tick sync function, or None for a web-only session."""
    if not enabled or not glfw.init():
        if enabled:
            print("无法打开第三视角窗口，网页控制台仍可使用。", file=sys.stderr)
        yield None
        return

    # The passive viewer can write back perturbations and UI edits on sync.
    # Isolate those edits and copy the current physics state in one direction.
    model = copy(session.model)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, session.data)
    previous = data.qpos[:2].copy()
    follow = True
    recenter = False

    def on_key(key):
        nonlocal follow, recenter
        if key == glfw.KEY_F8:
            follow = not follow
            recenter = follow

    with open_viewer(model, data, key_callback=on_key) as window:
        with window.lock():
            window.cam.azimuth = 55
            window.cam.elevation = -30
            window.cam.distance = 2.35

        def sync():
            nonlocal recenter
            if not window.is_running():
                return
            with window.lock():
                mujoco.mj_copyData(data, model, session.data)
                xy = data.qpos[:2]
                if recenter:
                    window.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    window.cam.lookat[:] = [*xy, 0.4]
                    recenter = False
                elif follow and window.cam.type == mujoco.mjtCamera.mjCAMERA_FREE:
                    window.cam.lookat[:2] += xy - previous
                previous[:] = xy
            window.sync()

        yield sync
