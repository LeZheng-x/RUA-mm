"""Render one evaluation world from its actual poses, including the last pre-reset pose."""

from contextlib import contextmanager

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


INK = "#101B29"
WHITE = "#F2F6FA"
GREY = "#ABC0D2"
ACTUAL = "#60CBFE"
TARGET = "#FFBE63"
LASER = "#54EBC2"
WIDTH, HEIGHT, VIEW = 1280, 720, 924


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


class Rollout:
    def __init__(self, env, args, step, renderer, encoder):
        self.env = env
        self.index = args.video_env
        self.every = 50 // args.video_fps
        self.renderer = renderer
        self.encoder = encoder
        self.cpu = mujoco.MjData(env.model)
        self.scene = env.layout_names[env.layout[self.index].item()]
        self.reference = env.refs[self.index].cpu().numpy().copy()
        self.step = step
        self.frames = 0
        self.finished = False
        self.trajectory = []
        self.cam = mujoco.MjvCamera()
        self.cam.distance = 3.05
        self.cam.azimuth = 111
        self.cam.elevation = -26
        if env.cfg.scene == "field":
            self.cam.distance = env.cfg.sampling.field_size * 1.65
            self.cam.azimuth = 90
            self.cam.elevation = -72
            self.cam.lookat[:] = [0, 0, 0.5]
        self.fonts = [font(15), font(18, True), font(23, True)]
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cpu.mocap_pos[:] = env.d.mocap_pos[self.index].cpu().numpy()
        self.cpu.mocap_quat[:] = env.d.mocap_quat[self.index].cpu().numpy()
        start = env.d.qpos[self.index, :2].cpu().numpy()
        xy = np.concatenate([self.reference[:, :2], self.cpu.mocap_pos[:, :2], start[None]])
        self.center = (xy.min(0) + xy.max(0)) * 0.5
        self.scale = 290 / (np.ptp(xy, axis=0).max() + 1.45)

    def tick(self, env, success, collision, done):
        if self.finished:
            return
        j = self.index
        last = bool(done[j])
        status = "RUNNING"
        if last:
            self.finished = True
            status = "COLLISION" if collision[j] else "SUCCESS" if success[j] else "TIMEOUT"
        t = int(env.ticks[j])
        if last or t % self.every == 0:
            self.frame(t, status)

    def frame(self, t, status):
        env, j = self.env, self.index
        d = self.cpu
        d.qpos[:] = env.d.qpos[j].cpu().numpy()
        mujoco.mj_forward(env.model, d)
        ref = self.reference[min(t, len(self.reference) - 1)]
        err = env.errors(env.error(env.target()))[j].cpu().numpy()
        if env.cfg.scene != "field":
            self.cam.lookat[:] = [d.qpos[0] + 0.23, d.qpos[1], 0.28]
        self.renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
        scene = self.renderer.scene
        data = env.lidar.sensor.data
        points = data.hit_pos_w[j][data.distances[j] >= 0.1].cpu().numpy()
        points = points[np.linalg.norm(points[:, :2] - d.qpos[:2], axis=1) < 5]
        for point in points[:: max(1, (len(points) + 599) // 600)]:
            self.marker(scene, point, 0.008, [0.12, 1, 0.72, 1])
        self.marker(scene, ref[3:6], 0.04, [1, 0.6, 0.08, 1])
        self.marker(scene, d.body("gripper").xpos, 0.024, [0.15, 0.75, 1, 1])
        canvas = Image.new("RGB", (WIDTH, HEIGHT), INK)
        canvas.paste(Image.fromarray(self.renderer.render()), (0, 0))
        draw = ImageDraw.Draw(canvas)
        small, bold, title = self.fonts
        draw.rectangle((0, 0, VIEW, 57), fill=INK)
        draw.text((22, 14), f"GeoPT   /   {env.cfg.task.upper()}", font=title, fill=WHITE)
        draw.text(
            (VIEW - 22, 19),
            f"{self.scene.upper()}     /     UPDATE {self.step:06d}",
            font=bold,
            fill=GREY,
            anchor="ra",
        )
        draw.rectangle((0, HEIGHT - 48, VIEW, HEIGHT), fill=INK)
        draw.text(
            (22, HEIGHT - 34),
            f"{t / 50:05.2f} s   /   {env.horizon / 50:.2f} s",
            font=bold,
            fill=WHITE,
        )
        draw.text(
            (VIEW - 22, HEIGHT - 34),
            status,
            font=bold,
            fill=TARGET if status in ("COLLISION", "TIMEOUT") else LASER,
            anchor="ra",
        )
        draw.rectangle((0, HEIGHT - 4, int(VIEW * t / env.horizon), HEIGHT), fill=ACTUAL)
        canvas.paste(self.map(draw, points, d.qpos, ref), (VIEW + 22, 58))
        for i, (label, color) in enumerate(
            (("Actual", ACTUAL), ("Target", TARGET), ("LiDAR", LASER))
        ):
            x = VIEW + 22 + i * 108
            draw.ellipse((x, 391, x + 9, 400), fill=color)
            draw.text((x + 15, 386), label, font=small, fill=color)
        draw.text((VIEW + 22, 437), "POSE ERROR", font=bold, fill=GREY)
        labels = ["Base position", "Base yaw", "Tool position", "Tool rotation"]
        for i, (label, v) in enumerate(zip(labels, err, strict=True)):
            ypos = 478 + 54 * i
            draw.line((VIEW + 22, ypos - 8, WIDTH - 22, ypos - 8), fill="#2B3E52")
            draw.text((VIEW + 22, ypos + 4), label, font=small, fill=GREY)
            value = f"{np.rad2deg(v):.1f} deg" if i % 2 else f"{v:.3f} m"
            draw.text((WIDTH - 22, ypos), value, font=bold, fill=WHITE, anchor="ra")
        self.encoder.send(canvas.tobytes())
        self.frames += 1
        if self.frames == 1:
            self.preview = np.asarray(canvas)

    @staticmethod
    def marker(scene, pos, radius, color):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_SPHERE, [radius, 0, 0], pos, np.eye(3).ravel(), color
        )
        geom.emission = 0.45
        scene.ngeom += 1

    def map(self, draw, points, q, ref):
        def project(xy):
            return (np.asarray(xy) - self.center) * [self.scale, -self.scale] + [156, 156]

        small, bold, _ = self.fonts
        draw.text((VIEW + 22, 19), "TOP VIEW", font=bold, fill=WHITE)
        draw.text((WIDTH - 22, 21), "MID-360", font=small, fill=LASER, anchor="ra")
        img = Image.new("RGB", (312, 312), "#18293B")
        pen = ImageDraw.Draw(img)
        for k in range(0, 312, 40):
            pen.line((k, 0, k, 312), fill="#1F3347")
            pen.line((0, k, 312, k), fill="#1F3347")
        corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
        poses = zip(self.cpu.mocap_pos[:, :2], self.cpu.mocap_quat, strict=True)
        for i, (xy, quat) in enumerate(poses):
            size = self.env.model.geom(f"obstacle{i}").size[:2]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, quat)
            polygon = project((corners * size) @ rotation.reshape(3, 3)[:2, :2].T + xy)
            pen.polygon(polygon.ravel().tolist(), fill="#44657B")
        if len(points):
            pen.point(project(points[:, :2]).ravel().tolist(), fill=LASER)
        if len(self.reference) > 1:
            pen.line(project(self.reference[:, :2]).ravel().tolist(), fill=TARGET, width=2)
        self.trajectory.append(tuple(project(q[:2])))
        if len(self.trajectory) > 1:
            pen.line(self.trajectory, fill=ACTUAL, width=3)
        for pose, color, r in [(ref, TARGET, 9), (q, ACTUAL, 5)]:
            x, y = project(pose[:2])
            pen.ellipse((x - r, y - r, x + r, y + r), outline=color, width=3)
            pen.line(
                (x, y, x + 17 * np.cos(pose[2]), y - 17 * np.sin(pose[2])), fill=color, width=3
            )
        return img


@contextmanager
def record(env, args, step, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".partial.mp4")
    model = env.model
    model.vis.global_.offwidth = VIEW
    model.vis.global_.offheight = HEIGHT
    model.vis.quality.shadowsize = 1024
    model.vis.quality.numslices = 10
    model.vis.quality.numstacks = 6
    encoder = imageio_ffmpeg.write_frames(
        str(pending),
        (WIDTH, HEIGHT),
        fps=args.video_fps,
        codec="libx264",
        quality=7,
        macro_block_size=1,
        output_params=["-movflags", "+faststart", "-threads", "2"],
    )
    try:
        with mujoco.Renderer(model, width=VIEW, height=HEIGHT) as renderer:
            encoder.send(None)
            try:
                movie = Rollout(env, args, step, renderer, encoder)
                movie.frame(0, "START")
                yield movie
            finally:
                encoder.close()
        if not pending.exists() or not pending.stat().st_size:
            raise RuntimeError("Video encoder failed to write frames")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
