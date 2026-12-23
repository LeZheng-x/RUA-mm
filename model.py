"""Build the Marvin M6 humanoid dual-arm + dual Wuji Hand 2 tabletop MuJoCo model."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from grasp.scene import (
    OBJECT_SLOTS,
    PARKED_POS,
    ROBOT_BASE_POS,
    ROBOT_BASE_QUAT,
    add_scene,
)

ROOT = Path(__file__).resolve().parent
MARVIN_DIR = ROOT / "robot" / "marvin_m6"
MARVIN_URDF = MARVIN_DIR / "urdf" / "Stand-m6-zero-down.urdf"
HAND2_XML = MARVIN_DIR / "wuji_hand2_right_fk.xml"

SIDES = ("left", "right")
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
CAMERAS = ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")

# Symmetric ergonomic tabletop-ready pose for Marvin M6 (Stand-m6-zero-down coordinates, rad).
# Left: [J1_L .. J7_L]; Right mirrors odd joints so both arms reach forward (+X world) symmetrically.
HOME_LEFT_ARM_DEG = np.array([-4.25, -6.66, 80.16, -80.53, -5.83, -4.09, -10.77], dtype=np.float64)
HOME_RIGHT_ARM_DEG = HOME_LEFT_ARM_DEG * np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

# Wuji Hand 2 20-DoF open/close power-grasp synergy (5 fingers x 4 joints).
# Positive joint1/3/4 curl fingers toward palmar +Y; thumb joint2 negative opposes fingers.
WUJI_OPEN_Q = np.array(
    [
        0.10, -0.25, 0.02, 0.02,  # thumb
        0.05, 0.06, 0.08, 0.05,   # index
        0.05, 0.00, 0.08, 0.05,   # middle
        0.05, -0.04, 0.08, 0.05,  # ring
        0.05, -0.08, 0.08, 0.05,  # pinky
    ],
    dtype=np.float64,
)
WUJI_CLOSE_Q = np.array(
    [
        0.88, -0.78, 0.72, 0.78,  # thumb opposing across object
        1.15, 0.00, 1.32, 0.98,   # index
        1.15, 0.00, 1.32, 0.98,   # middle
        1.12, 0.00, 1.30, 0.95,   # ring
        1.08, 0.00, 1.25, 0.92,   # pinky
    ],
    dtype=np.float64,
)

# Per-finger phalanx lengths (link1, link2, link3, link4) in metres from Wuji Hand 2 geometry.
_PHALANX_LENGTHS = {
    1: (0.014, 0.0325, 0.0350, 0.024),
    2: (0.014, 0.0376, 0.0295, 0.022),
    3: (0.014, 0.0376, 0.0295, 0.022),
    4: (0.014, 0.0376, 0.0295, 0.022),
    5: (0.014, 0.0336, 0.0275, 0.020),
}
_PHALANX_RADII = {
    1: (0.0085, 0.0088, 0.0082, 0.0078),
    2: (0.0072, 0.0074, 0.0068, 0.0065),
    3: (0.0072, 0.0074, 0.0068, 0.0065),
    4: (0.0070, 0.0072, 0.0066, 0.0063),
    5: (0.0066, 0.0068, 0.0062, 0.0060),
}
_MIRROR_X = np.diag([-1.0, 1.0, 1.0])


def hand_synergy(closure: float) -> np.ndarray:
    """Map scalar hand closure in [0.0 (open), 1.0 (closed)] to 20 Wuji Hand 2 joint targets."""
    c = float(np.clip(closure, 0.0, 1.0))
    return WUJI_OPEN_Q + c * (WUJI_CLOSE_Q - WUJI_OPEN_Q)


def _mirror_quat_wxyz(quat_wxyz: np.ndarray) -> list[float]:
    rot = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    mirrored = _MIRROR_X @ rot @ _MIRROR_X
    xyzw = Rotation.from_matrix(mirrored).as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _look_at_xyaxes(pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> list[float]:
    """Compute MuJoCo camera xyaxes looking from pos toward target (camera views along -Z)."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    return [*right.tolist(), *cam_up.tolist()]


def _attach_wuji_hand2(spec: mujoco.MjSpec, side: str) -> None:
    """Attach a 20-DoF Wuji Hand 2 (with collision geoms and tactile sensors) to TCP_Link."""
    tcp_name = "TCP_Link_L" if side == "left" else "TCP_Link_R"
    tcp_body = spec.body(tcp_name)

    hand_root = ET.parse(HAND2_XML).getroot()
    palm_elem = hand_root.find(".//body[@name='right_palm_link']")
    if palm_elem is None:
        raise RuntimeError(f"Missing right_palm_link in {HAND2_XML}")

    # Align fingers (-Z_palm) with flange +Z, palm (+Y_palm) inward, thumb up (+Z_world).
    mount_pos = [0.0, 0.0, 0.028]
    mount_quat = [0.0, 0.0, 1.0, 0.0] if side == "left" else [0.0, 1.0, 0.0, 0.0]

    # Visual wrist adapter ring between Marvin flange and Wuji Hand 2 palm.
    tcp_body.add_geom(
        name=f"{side}_wrist_adapter",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.014],
        size=[0.026, 0.014, 0.0],
        rgba=[0.18, 0.22, 0.25, 1.0],
        contype=0,
        conaffinity=0,
        group=1,
    )

    palm_color = [0.20, 0.25, 0.29, 1.0]
    link_color = [0.78, 0.82, 0.85, 1.0]
    pad_color = [0.08, 0.52, 0.48, 1.0]

    def add_body_tree(parent_body, elem, is_palm=False):
        raw_name = elem.attrib["name"]
        name = raw_name.replace("right_", f"{side}_")
        if is_palm:
            pos = mount_pos
            quat = mount_quat
        else:
            pos_arr = np.fromstring(elem.attrib["pos"], sep=" ")
            quat_arr = np.fromstring(elem.attrib["quat"], sep=" ")
            if side == "left":
                pos = (_MIRROR_X @ pos_arr).tolist()
                quat = _mirror_quat_wxyz(quat_arr)
            else:
                pos = pos_arr.tolist()
                quat = quat_arr.tolist()

        body = parent_body.add_body(name=name, pos=pos, quat=quat)
        inertial = elem.find("inertial")
        if inertial is not None:
            ipos = np.fromstring(inertial.attrib["pos"], sep=" ")
            iquat = np.fromstring(inertial.attrib["quat"], sep=" ")
            imass = max(float(inertial.attrib["mass"]), 0.008)
            idiag = np.maximum(np.fromstring(inertial.attrib["diaginertia"], sep=" "), 2e-6)
            if side == "left":
                ipos = _MIRROR_X @ ipos
                iquat = np.array(_mirror_quat_wxyz(iquat))
            body.ipos = ipos.tolist()
            body.iquat = iquat.tolist()
            body.mass = imass
            body.inertia = idiag.tolist()
        else:
            body.mass = 0.015
            body.inertia = [5e-6, 5e-6, 5e-6]

        jnt = elem.find("joint")
        if jnt is not None:
            jname = jnt.attrib["name"].replace("right_", f"{side}_")
            axis = np.fromstring(jnt.attrib["axis"], sep=" ")
            if side == "left":
                axis = -(_MIRROR_X @ axis)
            rng = np.fromstring(jnt.attrib["range"], sep=" ")
            body.add_joint(
                name=jname,
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=axis.tolist(),
                range=rng.tolist(),
                damping=0.05,
                armature=0.002,
            )

        if is_palm:
            # Palm structural collision + visual box.
            body.add_geom(
                name=f"{side}_palm_geom",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, -0.002, -0.036],
                size=[0.036, 0.011, 0.035],
                rgba=palm_color,
                friction=[2.0, 0.01, 0.003],
                condim=4,
                solref=[0.005, 1.0],
                contype=2,
                conaffinity=1,
                group=1,
            )
            # Palmar tactile pad site (flush with palmar collision surface at y=+0.009).
            palm_site = f"{side}_palm_touch_site"
            body.add_site(
                name=palm_site,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.009, -0.036],
                size=[0.037, 0.004, 0.035],
                rgba=[0.08, 0.65, 0.58, 0.35],
                group=4,
            )
            spec.add_sensor(
                name=f"{side}_palm_touch",
                type=mujoco.mjtSensor.mjSENS_TOUCH,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=palm_site,
            )
            # Grasp pocket centre (used as the end-effector target for 3-D IK).
            body.add_site(
                name=f"{side}_grasp",
                pos=[0.0, 0.048, -0.082],
                size=[0.006, 0.0, 0.0],
                rgba=[0.1, 0.9, 0.8, 0.0],
                group=4,
            )
        else:
            # Parse finger index (1..5) and link index (1..4).
            parts = raw_name.split("_")  # right, fingerK, linkM
            f_idx = int(parts[1].removeprefix("finger"))
            l_idx = int(parts[2].removeprefix("link"))
            length = _PHALANX_LENGTHS[f_idx][l_idx - 1]
            radius = _PHALANX_RADII[f_idx][l_idx - 1]
            is_tip = l_idx == 4
            body.add_geom(
                name=f"{name}_geom",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0.0, 0.0, -0.001, 0.0, 0.0, -length],
                size=[radius, 0.0, 0.0],
                rgba=pad_color if is_tip else link_color,
                friction=[2.2 if is_tip else 1.8, 0.01, 0.003],
                condim=4,
                solref=[0.005, 1.0],
                contype=2,
                conaffinity=1,
                group=1,
            )
            if is_tip:
                tip_site = f"{side}_finger{f_idx}_touch_site"
                body.add_site(
                    name=tip_site,
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[0.0, 0.0, -0.001, 0.0, 0.0, -length],
                    size=[radius + 0.0025, 0.0, 0.0],
                    rgba=[0.1, 0.85, 0.75, 0.3],
                    group=4,
                )
                spec.add_sensor(
                    name=f"{side}_{FINGER_NAMES[f_idx - 1]}_touch",
                    type=mujoco.mjtSensor.mjSENS_TOUCH,
                    objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname=tip_site,
                )

        for child in elem.findall("body"):
            add_body_tree(body, child, is_palm=False)

    add_body_tree(tcp_body, palm_elem, is_palm=True)


def robot_spec() -> mujoco.MjSpec:
    """Load Marvin M6 dual-arm URDF, mount dual Wuji Hand 2 hands, sensors, and cameras."""
    robot = ET.parse(MARVIN_URDF).getroot()
    for link in robot.findall("link"):
        if link.get("name", "").startswith("TCP_Link_"):
            # Replace zero-volume TCP flange disc with Wuji Hand 2 mount.
            for tag in ("visual", "collision"):
                el = link.find(tag)
                if el is not None:
                    link.remove(el)
    for mesh in robot.iter("mesh"):
        rel = mesh.attrib["filename"].removeprefix("package://Stand-m6/")
        mesh.set("filename", str(MARVIN_DIR / rel))

    ET.SubElement(
        ET.SubElement(robot, "mujoco"),
        "compiler",
        strippath="false",
        discardvisual="false",
        fusestatic="false",
        boundmass="0.005",
        boundinertia="0.000005",
    )
    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))

    base = spec.body("base_link")
    base.pos = list(ROBOT_BASE_POS)
    base.quat = list(ROBOT_BASE_QUAT)

    # Give Marvin M6 clean humanoid studio shading and collision separation (contype=2, conaffinity=1).
    link_colors = {
        "base_link": [0.16, 0.21, 0.25, 1.0],
        "Link1": [0.26, 0.32, 0.37, 1.0],
        "Link2": [0.85, 0.88, 0.90, 1.0],
        "Link3": [0.24, 0.31, 0.36, 1.0],
        "Link4": [0.85, 0.88, 0.90, 1.0],
        "Link5": [0.24, 0.31, 0.36, 1.0],
        "Link6": [0.13, 0.45, 0.44, 1.0],
        "Link7": [0.82, 0.86, 0.89, 1.0],
    }
    for geom in spec.geoms:
        pname = geom.parent.name
        if geom.contype or geom.conaffinity:
            geom.contype = 2
            geom.conaffinity = 1
            geom.group = 3
            geom.rgba[3] = 0.0
        else:
            geom.group = 1
            prefix = pname.rsplit("_", 1)[0] if pname.endswith(("_L", "_R")) else pname
            geom.rgba = link_colors.get(prefix, [0.80, 0.84, 0.88, 1.0])

    # Small valid inertia on TCP_Link bodies.
    for side_tag in ("L", "R"):
        tcp = spec.body(f"TCP_Link_{side_tag}")
        tcp.mass = 0.05
        tcp.inertia = [2e-5, 2e-5, 2e-5]

    # Attach Left and Right Wuji Hand 2 dexterous hands.
    _attach_wuji_hand2(spec, "left")
    _attach_wuji_hand2(spec, "right")

    # 1) Head/chest RGB camera on base_link looking down at the tabletop workspace.
    # In base_link frame: forward is -Y, left is +X, up is +Z.
    head_pos = np.array([0.0, -0.14, 1.48])
    head_target = np.array([0.0, -0.66, 0.72])
    base.add_camera(
        name="head_rgb",
        pos=head_pos.tolist(),
        xyaxes=_look_at_xyaxes(head_pos, head_target, np.array([0.0, 0.0, 1.0])),
        fovy=62,
        resolution=[640, 480],
    )

    # 2) Left & Right wrist RGB cameras mounted above the radial wrist, looking down-inward over the fingertips.
    # In palm_link frame: fingers extend along -Z, palm faces +Y, thumb points +X (right) / -X (left) = world +Z.
    for side in SIDES:
        palm = spec.body(f"{side}_palm_link")
        sign = 1.0 if side == "right" else -1.0
        up = np.array([sign, 0.0, 0.0])
        cam_pos = np.array([sign * 0.130, 0.042, 0.068])
        cam_target = np.array([-sign * 0.015, 0.070, -0.120])
        palm.add_camera(
            name=f"{side}_wrist_rgb",
            pos=cam_pos.tolist(),
            xyaxes=_look_at_xyaxes(cam_pos, cam_target, up),
            fovy=70,
            resolution=[640, 480],
        )

    return spec


def build_model() -> mujoco.MjModel:
    """Compile the Marvin M6 + Dual Wuji Hand 2 tabletop grasping MuJoCo model."""
    spec = robot_spec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.002

    # Gravity compensation on robot links so position servos hold smoothly.
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    # Add position actuators for all 14 Marvin arm joints and 40 Wuji Hand 2 finger joints.
    arm_home = {}
    for i in range(1, 8):
        arm_home[f"Joint{i}_L"] = float(np.deg2rad(HOME_LEFT_ARM_DEG[i - 1]))
        arm_home[f"Joint{i}_R"] = float(np.deg2rad(HOME_RIGHT_ARM_DEG[i - 1]))

    hand_home = {}
    for side in SIDES:
        idx = 0
        for f in range(1, 6):
            for j in range(1, 5):
                hand_home[f"{side}_finger{f}_joint{j}"] = float(WUJI_OPEN_Q[idx])
                idx += 1

    robot_home = []
    for joint in spec.joints:
        name = joint.name
        is_finger = "_finger" in name
        actuator = spec.add_actuator(
            name=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=name,
            ctrllimited=True,
            ctrlrange=joint.range,
        )
        if is_finger:
            actuator.forcelimited = True
            actuator.forcerange = [-2.5, 2.5]
            actuator.set_to_position(kp=4.5, dampratio=1.0)
            robot_home.append(hand_home[name])
        else:
            jnum = int(name[5])  # Joint{1..7}_{L,R}
            kp = 240.0 if jnum <= 4 else 110.0
            actuator.set_to_position(kp=kp, dampratio=1.0)
            robot_home.append(arm_home[name])

    add_scene(spec)

    # Freejoint default qpos for the 3 reusable object slots (parked until set_layout runs).
    obj_poses = []
    for slot, _ in enumerate(OBJECT_SLOTS):
        obj_poses.extend([PARKED_POS[0] + slot * 0.25, PARKED_POS[1], PARKED_POS[2], 1.0, 0.0, 0.0, 0.0])

    spec.add_key(name="home", qpos=[*robot_home, *obj_poses], ctrl=robot_home)
    return spec.compile()
