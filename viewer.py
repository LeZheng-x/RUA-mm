"""Native MuJoCo window shared by the keyboard demo and tabletop grasp observer."""

import threading
from contextlib import contextmanager

import mujoco


def default_camera(camera, lookat=(0.02, 0.0, 0.90)):
    """Oblique tabletop view showing Marvin M6 dual arms, dual Wuji Hand 2, and workbench."""
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [lookat[0], lookat[1], lookat[2]]
    camera.distance = 1.65
    camera.azimuth = 142
    camera.elevation = -24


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
                default_camera(viewer.cam)
            yield viewer
    finally:
        for thread in render_threads:
            if thread.daemon:
                thread.join(timeout=5)
