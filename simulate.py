"""Run Z1 Tracer in MuJoCo and sample the Livox MID-360 scan pattern."""

import argparse
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mujoco_lidar import LivoxGenerator, MjLidarWrapper

from controls import GUIDE, OVERLAY, Keyboard, Teleop
from model import ENV_GROUP, SITE, build_model


@dataclass
class Scan:
    time_s: float
    xyz_lidar: np.ndarray
    xyz_world: np.ndarray
    world_from_lidar: np.ndarray
    ranges: np.ndarray
    valid: np.ndarray


class Mid360:
    def __init__(self, model: mujoco.MjModel):
        self.pattern = LivoxGenerator("mid360")
        groups = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        groups[ENV_GROUP] = 1  # Ignore the robot, including the LiDAR housing.
        self.lidar = MjLidarWrapper(
            model,
            site_name=SITE,
            backend="cpu",
            cutoff_dist=self.pattern.laser_max_range,
            args={"geomgroup": groups},
        )

    def scan(self, data: mujoco.MjData) -> Scan:
        """Sample a new pattern segment at the current, forward-computed pose."""
        ranges = self.lidar.trace_rays(data, *self.pattern.sample_ray_angles())
        valid = (ranges >= self.pattern.laser_min_range) & (ranges <= self.pattern.laser_max_range)
        local = self.lidar.get_hit_points()[valid]
        pose = np.eye(4)
        pose[:3, :3] = self.lidar.sensor_rotation
        pose[:3, 3] = self.lidar.sensor_position
        world = local @ pose[:3, :3].T + pose[:3, 3]
        return Scan(data.time, local, world, pose, np.where(valid, ranges, np.nan), valid)


def draw_points(scene: mujoco.MjvScene, points: np.ndarray) -> None:
    """Subsample only for display, staying within the viewer's geometry budget."""
    limit = min(1600, scene.maxgeom)
    visible = points[:: max(1, (len(points) + limit - 1) // limit)]
    scene.ngeom = len(visible)
    rotation = np.eye(3).ravel()
    for i, point in enumerate(visible):
        mujoco.mjv_initGeom(
            scene.geoms[i],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            [0.006, 0, 0],
            point,
            rotation,
            [0.1, 1.0, 0.77, 1.0],
        )


@contextmanager
def open_viewer(model: mujoco.MjModel, data: mujoco.MjData, keyboard: Keyboard):
    from mujoco.viewer import launch_passive

    # In MuJoCo 3.17 close() only requests shutdown. Wait for the render thread
    # to release its context before Python's exit handlers terminate GLFW.
    before = set(threading.enumerate())
    viewer = launch_passive(
        model, data, key_callback=keyboard.on_key, show_left_ui=False, show_right_ui=True
    )
    render_threads = set(threading.enumerate()) - before
    try:
        with viewer:
            with viewer.lock():
                keyboard.viewer = viewer
                viewer.cam.lookat[:] = [0.15, 0, 0.25]
                viewer.cam.distance = 2.9
                viewer.cam.azimuth = 120
                viewer.cam.elevation = -24
            yield viewer
    finally:
        keyboard.viewer = None
        for thread in render_threads:
            if thread.daemon:
                thread.join(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--viewer", dest="viewer", action="store_true", help="Open the viewer (default)"
    )
    mode.add_argument(
        "--headless", dest="viewer", action="store_false", help="Run without a window"
    )
    parser.set_defaults(viewer=True)
    parser.add_argument("--frames", type=int, help="Scan count (unlimited in viewer, one headless)")
    parser.add_argument("--output", type=Path, help="Write the last complete scan to a .npz file")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.output and args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    print(GUIDE, flush=True)
    if args.viewer:
        import glfw

        if not glfw.init():
            parser.error("无法打开图形窗口。无界面运行请添加 --headless。")
    else:
        print("当前为 --headless 模式，键盘控制已关闭。")
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    sensor = Mid360(model)

    keyboard = Keyboard()
    controller = Teleop(model)
    context = open_viewer(model, data, keyboard) if args.viewer else nullcontext()
    if not args.viewer:
        args.frames = args.frames or 1

    # Keep LiDAR at 10 Hz and sample controls at 50 Hz in the interactive viewer.
    scan_steps = round(0.1 / model.opt.timestep)
    tick_steps = round(0.02 / model.opt.timestep) if args.viewer else scan_steps
    dt = tick_steps * model.opt.timestep
    index = 0
    steps = 0
    guide_visible = None
    base_xy = data.body("base_link_z").xpos[:2]
    previous_xy = base_xy.copy()
    with context as viewer:
        while not viewer or viewer.is_running():
            start = time.monotonic()
            if viewer:
                with viewer.lock():
                    if not viewer.is_running():
                        break
                    # Preserve mouse pan and zoom as the chassis moves.
                    viewer.cam.lookat[:2] += base_xy - previous_xy
                    previous_xy[:] = base_xy
                    keys, action = keyboard.read()
                    show = keyboard.show_guide
                controller.update(data, keys, action, dt)
                if guide_visible != show:
                    if show:
                        viewer.set_texts(OVERLAY)
                    else:
                        viewer.clear_texts()
                    guide_visible = show

            if steps % scan_steps == 0:
                scan = sensor.scan(data)
                index += 1
                if index == 1 or index == args.frames:
                    print(
                        f"MID-360  t={scan.time_s:.2f}s  "
                        f"{len(scan.xyz_world)}/{len(scan.ranges)} valid"
                    )
                if viewer:
                    with viewer.lock():
                        draw_points(viewer.user_scn, scan.xyz_world)
            if viewer:
                viewer.sync()
            if index == args.frames:
                break
            mujoco.mj_step(model, data, nstep=tick_steps)
            mujoco.mj_forward(model, data)
            steps += tick_steps
            if viewer:
                time.sleep(max(0, dt - (time.monotonic() - start)))

    if args.output and index:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **vars(scan))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
