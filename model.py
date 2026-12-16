"""Load the original PIDD Z1 Tracer URDF and add a MID-360 site."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import trimesh
import yaml

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "robot/z1_tracer/urdf/z1_tracer.urdf"
BUILD = ROOT / "build"
SITE = "mid360"
ENV_GROUP = 0


def robot_spec() -> mujoco.MjSpec:
    """Resolve ROS package paths and convert COLLADA visuals for MuJoCo."""
    robot = ET.parse(URDF).getroot()
    BUILD.mkdir(exist_ok=True)
    for mesh in robot.iter("mesh"):
        src = ROOT / "robot" / mesh.attrib["filename"].removeprefix("package://")
        if src.suffix.lower() == ".dae":
            # Unique stems prevent collisions with similarly named collision STLs.
            dst = BUILD / f"visual_{src.stem}.obj"
            if not dst.exists() or dst.stat().st_mtime_ns < src.stat().st_mtime_ns:
                scene = trimesh.load_scene(src, process=False)
                scene.to_mesh().export(
                    dst, include_texture=False, include_color=False, include_normals=False
                )
            src = dst
        mesh.set("filename", str(src))

    # Keep fixed frames, including mid360_link. The planar base axes lack inertials.
    ET.SubElement(
        ET.SubElement(robot, "mujoco"),
        "compiler",
        strippath="false",
        discardvisual="false",
        fusestatic="false",
        boundmass="0.001",
        boundinertia="0.000001",
    )
    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
    spec.body("mid360_link").add_site(name=SITE, size=[0.005, 0, 0], rgba=[0, 0, 0, 0])
    colors = {
        "base_link_z": [0.17, 0.23, 0.29, 1],
        "cube_link": [0.32, 0.43, 0.5, 1],
        "mid360_link": [0.96, 0.56, 0.1, 1],
    }
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.group = 3
            geom.rgba[3] = 0
        else:
            geom.group = 1
            geom.rgba = colors.get(geom.parent.name, [0.81, 0.86, 0.9, 1])
    return spec


def build_model(*, training: bool = False, field: bool = False) -> mujoco.MjModel:
    spec = robot_spec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Hold the supplied posture with position controls for the MuJoCo viewer.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1
    for joint in spec.joints:
        actuator = spec.add_actuator(
            name=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=joint.name,
            ctrllimited=True,
            ctrlrange=joint.range,
        )
        actuator.set_to_position(kp=400 if joint.name.startswith("base_") else 70, dampratio=1)

    config = yaml.safe_load((URDF.parents[1] / "z1_tracer.yml").read_text())
    cspace = config["robot_cfg"]["kinematics"]["cspace"]
    defaults = dict(zip(cspace["joint_names"], cspace["default_joint_position"], strict=True))
    home = [defaults[j.name] for j in spec.joints]
    spec.add_key(name="home", qpos=home, ctrl=home)

    world = spec.worldbody
    world.add_light(pos=[0.5, -1.5, 3], dir=[0, 0.4, -1])
    world.add_geom(
        name="floor",
        contype=1 if not training else 0,
        conaffinity=1 if not training else 0,
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        group=ENV_GROUP,
        size=[0, 0, 0.1],
        rgba=[0.32, 0.37, 0.43, 1],
    )
    if training:
        from rl.scenes import add_training_geometry

        add_training_geometry(spec, field=field)
        return spec.compile()
    for name, pos, half_size, rgb in [
        ("front", [1.4, 0, 0.4], [0.2, 0.35, 0.4], [0.16, 0.48, 0.60]),
        ("side", [-0.6, 1.5, 0.25], [0.6, 0.15, 0.25], [0.87, 0.53, 0.21]),
        ("back", [-1.7, -0.6, 0.45], [0.2, 0.4, 0.45], [0.47, 0.61, 0.74]),
    ]:
        world.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            group=ENV_GROUP,
            pos=pos,
            size=half_size,
            rgba=[*rgb, 1],
        )
    return spec.compile()
