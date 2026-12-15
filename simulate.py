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
def open_viewer(model: mujoco.MjModel, data: mujoco.MjData):
    from mujoco.viewer import launch_passive

    # In MuJoCo 3.17 close() only requests shutdown. Wait for the render thread
    # to release its context before Python's exit handlers terminate GLFW.
    before = set(threading.enumerate())
    viewer = launch_passive(model, data, show_left_ui=False, show_right_ui=True)
    render_threads = set(threading.enumerate()) - before
    try:
        with viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.15, 0, 0.25]
                viewer.cam.distance = 2.9
                viewer.cam.azimuth = 120
                viewer.cam.elevation = -24
            yield viewer
    finally:
        for thread in render_threads:
            if thread.daemon:
                thread.join(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="Open the interactive MuJoCo viewer")
    parser.add_argument("--frames", type=int, help="Default: one frame, or unlimited with --viewer")
    parser.add_argument("--output", type=Path, help="Write the last complete scan to a .npz file")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.output and args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    sensor = Mid360(model)

    context = open_viewer(model, data) if args.viewer else nullcontext()
    if not args.viewer:
        args.frames = args.frames or 1

    # Ten scans per simulated second, independent of rendering speed.
    steps = round(0.1 / model.opt.timestep)
    with context as viewer:
        index = 0
        while args.frames is None or index < args.frames:
            if viewer and not viewer.is_running():
                break
            start = time.monotonic()
            if index:
                mujoco.mj_step(model, data, nstep=steps)
                mujoco.mj_forward(model, data)
            scan = sensor.scan(data)
            index += 1
            if index == 1 or index == args.frames:
                print(
                    f"MID-360  t={scan.time_s:.2f}s  {len(scan.xyz_world)}/{len(scan.ranges)} valid"
                )
            if viewer:
                with viewer.lock():
                    draw_points(viewer.user_scn, scan.xyz_world)
                viewer.sync()
                time.sleep(max(0, steps * model.opt.timestep - (time.monotonic() - start)))

    if args.output and index:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **vars(scan))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
