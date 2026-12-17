"""Native MuJoCo window shared by the keyboard demo and grasp observer."""

import threading
from contextlib import contextmanager

import mujoco


@contextmanager
def open_viewer(model, data, *, key_callback=None, show_controls=False):
    from mujoco.viewer import launch_passive

    # close() only requests shutdown. Release the render context before GLFW exits.
    before = set(threading.enumerate())
    viewer = launch_passive(
        model, data, key_callback=key_callback, show_left_ui=False, show_right_ui=show_controls
    )
    render_threads = set(threading.enumerate()) - before
    try:
        with viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = [data.qpos[0] + 0.15, data.qpos[1], 0.4]
                viewer.cam.distance = 2.9
                viewer.cam.azimuth = 120
                viewer.cam.elevation = -24
            yield viewer
    finally:
        for thread in render_threads:
            if thread.daemon:
                thread.join(timeout=5)
