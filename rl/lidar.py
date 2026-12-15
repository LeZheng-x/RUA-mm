"""Batched MID-360 scan and PIDD-compatible range images."""

import math

import torch
from mjlab.sensor.raycast_sensor import ObjRef, RayCastSensorCfg
from mjlab.sensor.sensor_context import SensorContext
from mujoco_lidar import LivoxGenerator

from model import ENV_GROUP, SITE
from rl.drive import body_xy


class MidPattern:
    def __init__(self, stride):
        self.stride = stride
        self.start = 0

    def generate_rays(self, mj_model, device):
        pattern = LivoxGenerator("mid360")
        a, b = torch.as_tensor(pattern.ray_angles, device=device).T
        self.vectors = torch.stack((b.cos() * a.cos(), b.cos() * a.sin(), b.sin()), dim=1)
        self.samples = pattern.samples
        self.indices = torch.arange(0, self.samples, self.stride, device=device)
        self.current = self.vectors[self.indices]
        return torch.zeros_like(self.current), self.current

    def advance(self):
        self.current.copy_(self.vectors[(self.indices + self.start) % len(self.vectors)])
        self.start = (self.start + self.samples) % len(self.vectors)


def range_image(xyz, valid):
    """PIDD Raycasting. 30 height slices x 180 azimuth bins. Empty bins are 1."""
    x, y, z = xyz.unbind(-1)
    radius = torch.hypot(x, y)
    azimuth = (torch.atan2(y, x) * (90 / math.pi)).floor().long() % 180
    layer = ((z - 0.1) / 0.05).floor().long()
    valid = valid & (layer >= 0) & (layer < 30) & (radius > 0) & (radius <= 5)
    bins = layer.clamp(0, 29) * 180 + azimuth
    image = xyz.new_ones((len(xyz), 30 * 180))
    image.scatter_reduce_(1, bins, torch.where(valid, radius / 5, 1.0), reduce="amin")
    return image.reshape(-1, 30, 180)


class Lidar:
    def __init__(self, sim, stride):
        self.pattern = MidPattern(stride)
        self.sensor = RayCastSensorCfg(
            name="mid360",
            frame=ObjRef(type="site", name=SITE),
            pattern=self.pattern,
            include_geom_groups=(ENV_GROUP,),
            ray_alignment="base",
            max_distance=200.0,
        ).build()
        self.sensor.initialize(sim.mj_model, sim.model, sim.data, sim.device)
        sim.set_sensor_context(
            SensorContext(sim.mj_model, sim.model, sim.data, [], [self.sensor], sim.device)
        )

    def scan(self, sim):
        self.pattern.advance()
        sim.sense()
        data = self.sensor.data
        pose = sim.data.qpos[:, :3]
        # Use chassis XY and ground-relative height, also for the upside-down mount.
        xy = body_xy(data.hit_pos_w[:, :, :2] - pose[:, None, :2], pose[:, None, 2])
        xyz = torch.cat((xy, data.hit_pos_w[:, :, 2:]), dim=2)
        return range_image(xyz, data.distances >= 0.1)
