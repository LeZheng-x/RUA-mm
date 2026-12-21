"""Load the original PIDD Z1 Tracer URDF and add a MID-360 site."""

from math import cos, sin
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


def robot_spec(*, training=False) -> mujoco.MjSpec:
    """Resolve ROS package paths and convert COLLADA visuals for MuJoCo."""
    robot = ET.parse(URDF).getroot()
    if not training:
        # Swap the original fixed tool as a unit. The Nav training URDF stays intact.
        for component in list(robot):
            if component.get("name") in {
                "gripperStator",
                "gripperMover",
                "jointGripper",
                "gripper",
                "grasp_obj",
            }:
                robot.remove(component)
        tool = ET.parse(URDF.with_name("parallel_gripper.urdf")).getroot()
        robot.extend(part for part in tool if part.get("name") != "link06")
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
    # MuJoCo looks down local -Z with +Y upward. The elevated chassis view is
    # offset behind the arm and aimed back toward the tabletop.
    for name, parent, pos, yaw, pitch, fovy in (
        ("front_rgb", "cube_link", [0.0, 0.0, 0.8], 0, 0.4, 76),
        ("wrist_rgb", "link06", [0.031, 0, 0.079], 0, 0.49, 77),
    ):
        spec.body(parent).add_camera(
            name=name,
            pos=pos,
            xyaxes=[
                sin(yaw), -cos(yaw), 0,
                sin(pitch) * cos(yaw), sin(pitch) * sin(yaw), cos(pitch),
            ],
            fovy=fovy,
            resolution=[640, 480],
        )
    colors = {
        "palm": [0.18, 0.27, 0.32, 1],
        "left_pad": [0.09, 0.16, 0.18, 1],
        "right_pad": [0.09, 0.16, 0.18, 1],
        "base_link_z": [0.17, 0.23, 0.29, 1],
        "cube_link": [0.32, 0.43, 0.5, 1],
        "mid360_link": [0.96, 0.56, 0.1, 1],
    }
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            if not training:
                geom.contype, geom.conaffinity = 2, 1
                if geom.parent.name.endswith("_pad"):
                    geom.friction = [2, 0.008, 0.002]
                    geom.condim = 4
                    geom.solref = [0.006, 1]
            geom.group = 3
            geom.rgba[3] = 0
        else:
            geom.group = 1
            geom.rgba = colors.get(geom.parent.name, [0.81, 0.86, 0.9, 1])
    return spec


def build_model(
    *, training: bool = False, field: bool = False, grasp: bool = False, grasp_shapes=(),
    grasp_target=None, grasp_seed=0,
) -> mujoco.MjModel:
    if (grasp_shapes or grasp_target) and not grasp:
        raise ValueError("grasp objects require the grasp scene")
    if grasp_shapes and grasp_target:
        raise ValueError("choose either training objects or a pick-and-place target")
    if training and grasp:
        raise ValueError("choose the training or grasp scene")
    spec = robot_spec(training=training)
    if not training:
        spec.visual.map.znear = 0.002
        spec.body("base_link_z").add_geom(
            name="chassis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.34, 0.28, 0.085],
            pos=[0, 0, -0.05],
            group=3,
            density=0,
            contype=2,
            conaffinity=1,
            rgba=[0] * 4,
        )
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
        kp = 400 if joint.name.startswith("base_") else 70
        if joint.name.startswith("finger_"):
            kp = 550
        actuator.set_to_position(kp=kp, dampratio=1)

    config = yaml.safe_load((URDF.parents[1] / "z1_tracer.yml").read_text())
    cspace = config["robot_cfg"]["kinematics"]["cspace"]
    defaults = dict(zip(cspace["joint_names"], cspace["default_joint_position"], strict=True))
    defaults.update(finger_left=0.055, finger_right=0.055)
    home = [defaults[j.name] for j in spec.joints]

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
    if grasp:
        from grasp.scene import DOCK, START, add_scene

        objects = add_scene(spec, grasp_shapes, grasp_target, grasp_seed)
        home[:2] = DOCK if grasp_shapes else START
        poses = [v for obj in objects for v in (*obj.pos, 1, 0, 0, 0)]
        spec.add_key(name="home", qpos=[*home, *poses], ctrl=home)
        return spec.compile()
    spec.add_key(name="home", qpos=home, ctrl=home)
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
