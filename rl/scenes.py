"""Collision proxies fitted to the original visual meshes, with contacts against obstacles."""

import mujoco
import numpy as np
import trimesh

# Each layout uses two movable boxes of the same size. Distances are in metres.
# Columns describe (centre x, centre y). Walls are 0.36 x 0.86 x 1.10 m.
LAYOUTS = {
    "gate": [(1.5, 1.06), (1.5, -1.06)],
    "left": [(1.45, -0.18), (2.5, -1.4)],
    "right": [(1.45, 0.18), (2.5, 1.4)],
    "corridor": [(1.25, 0.96), (1.9, -0.96)],
}
BOX = (0.18, 0.43, 0.55)


def add_training_geometry(spec):
    # Use a single conservative bounding box per visual, in the visual's local frame.
    # Keep the original collision shapes for inertia inference only.
    for geom in list(spec.geoms):
        if geom.group == 0:
            continue
        if geom.group == 3:
            geom.contype = geom.conaffinity = 0
            continue
        center = np.zeros(3)
        if geom.meshname:
            mesh = spec.mesh(geom.meshname)
            bounds = trimesh.load_mesh(mesh.file, process=False).bounds * mesh.scale
            center = bounds.mean(axis=0)
            half_size = (bounds[1] - bounds[0]) / 2
        else:
            assert geom.type == mujoco.mjtGeom.mjGEOM_BOX
            half_size = geom.size.copy()
        offset = np.empty(3)
        mujoco.mju_rotVecQuat(offset, center, geom.quat)
        geom.parent.add_geom(
            name=f"proxy_{geom.parent.name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half_size,
            pos=geom.pos + offset,
            quat=geom.quat.copy(),
            group=3,
            density=0,
            contype=2,
            conaffinity=1,
            rgba=[1, 0.3, 0.1, 0.25],
        )
    for i, xy in enumerate(LAYOUTS["gate"]):
        wall = spec.worldbody.add_body(name=f"wall{i}", mocap=True, pos=[*xy, BOX[2]])
        wall.add_geom(
            name=f"obstacle{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=BOX,
            contype=1,
            conaffinity=2,
            group=0,
            rgba=[0.15, 0.48, 0.6, 1],
        )
