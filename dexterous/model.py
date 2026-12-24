"""Build the Marvin M6 humanoid dual-arm + official Dual Wuji Hand 2 tabletop MuJoCo model."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from dexterous.scene import (
    OBJECT_SLOTS,
    PARKED_POS,
    ROBOT_BASE_POS,
    ROBOT_BASE_QUAT,
    add_scene,
)

ROOT = Path(__file__).resolve().parent.parent
MARVIN_DIR = ROOT / "robot" / "marvin_m6"
MARVIN_URDF = MARVIN_DIR / "urdf" / "Stand-m6-zero-down.urdf"
WUJI_HAND2_DIR = ROOT / "robot" / "wuji_hand2"
WUJI_HAND2_MJCF = {
    "left": WUJI_HAND2_DIR / "mjcf" / "left_with_cover.xml",
    "right": WUJI_HAND2_DIR / "mjcf" / "right_with_cover.xml",
}

SIDES = ("left", "right")
SIDE_PREFIX = {"left": "l", "right": "r"}
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
CAMERAS = ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")

# Official 20 Wuji Hand 2 joint suffixes (prefixed with l_ / r_).
WUJI_JOINT_SUFFIXES = (
    "thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip",
    "index_finger_mcp_flex", "index_finger_mcp_abd", "index_finger_pip", "index_finger_dip",
    "middle_finger_mcp_flex", "middle_finger_mcp_abd", "middle_finger_pip", "middle_finger_dip",
    "ring_finger_mcp_flex", "ring_finger_mcp_abd", "ring_finger_pip", "ring_finger_dip",
    "pinky_mcp_flex", "pinky_mcp_abd", "pinky_pip", "pinky_dip",
)

# Map logical finger name -> official fingertip sensor frame body suffix & distal body suffix.
_TIP_FRAME_SUFFIX = {
    "thumb": "thumb_tip_sensor_frame",
    "index": "index_finger_tip_sensor_frame",
    "middle": "middle_finger_tip_sensor_frame",
    "ring": "ring_finger_tip_sensor_frame",
    "pinky": "pinky_tip_sensor_frame",
}

# Symmetric ergonomic palm-down tabletop-ready pose for Marvin M6 (Stand-m6-zero-down, deg).
# Both hands hover wide over the tabletop at [0.05, ±0.26, 0.89] with palms facing down (-Z), fingers forward (+X).
HOME_LEFT_ARM_DEG = np.array([-1.49, -7.18, 87.94, -96.49, 82.64, -1.22, -8.18], dtype=np.float64)
HOME_RIGHT_ARM_DEG = HOME_LEFT_ARM_DEG * np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

# Wuji Hand 2 20-DoF open/close power-grasp synergy (5 fingers x 4 joints).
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


def hand_joint_names(side: str) -> list[str]:
    p = SIDE_PREFIX[side]
    return [f"{p}_{suf}" for suf in WUJI_JOINT_SUFFIXES]


def palm_body_name(side: str) -> str:
    return f"{SIDE_PREFIX[side]}_wrist"


def hand_synergy(closure: float) -> np.ndarray:
    """Map scalar hand closure in [0.0 (open), 1.0 (closed)] to 20 Wuji Hand 2 joint targets."""
    c = float(np.clip(closure, 0.0, 1.0))
    return WUJI_OPEN_Q + c * (WUJI_CLOSE_Q - WUJI_OPEN_Q)


def _look_at_xyaxes(pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> list[float]:
    """Compute MuJoCo camera xyaxes looking from pos toward target (camera views along -Z)."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    return [*right.tolist(), *cam_up.tolist()]


def _attach_wuji_hand2(spec: mujoco.MjSpec, side: str) -> None:
    """Attach an official 20-DoF Wuji Hand 2 (with soft cover meshes & tactile sensors) to TCP_Link."""
    p = SIDE_PREFIX[side]
    tcp_name = "TCP_Link_L" if side == "left" else "TCP_Link_R"
    xml_path = WUJI_HAND2_MJCF[side]

    hspec = mujoco.MjSpec.from_file(str(xml_path))
    # Match parent solver options so attach emits zero conflict warnings.
    hspec.option.impratio = spec.option.impratio
    hspec.option.integrator = spec.option.integrator
    hspec.option.cone = spec.option.cone
    hspec.option.timestep = spec.option.timestep

    # Namespace shared material names so left/right hands attach cleanly without collision,
    # and lift pure 0-black shells slightly to dark charcoal so finger contours stay crisp.
    mat_rgba = {
        "matte_black": [0.11, 0.12, 0.14, 1.0],
        "metal_silver": [0.70, 0.73, 0.76, 1.0],
        "sensor_pad": [0.09, 0.24, 0.24, 1.0],
        "soft_rubber": [0.15, 0.17, 0.19, 1.0],
        "visual_black_shell": [0.13, 0.14, 0.16, 1.0],
    }
    for mat in hspec.materials:
        base_name = mat.name
        if base_name in mat_rgba:
            mat.rgba = mat_rgba[base_name]
        mat.name = f"{side}_{base_name}"

    for geom in hspec.geoms:
        if geom.material:
            raw_mat = geom.material
            geom.material = f"{side}_{raw_mat}"
            if raw_mat in mat_rgba:
                geom.rgba = mat_rgba[raw_mat]
        if geom.group == 2:
            # Hide purple collision hulls in camera views; keep robot (2) vs environment/object (1) contact.
            geom.group = 3
            geom.rgba = [0.0, 0.0, 0.0, 0.0]
            geom.contype = 2
            geom.conaffinity = 1
            geom.friction = [2.2, 0.01, 0.003]
            geom.condim = 4
            geom.solref = [0.005, 1.0]

    for act in list(hspec.actuators):
        hspec.delete(act)
    for jnt in hspec.joints:
        jnt.damping = [0.04, 0.0, 0.0]
        jnt.armature = max(float(jnt.armature), 0.0015)

    # Add grasp pocket site, wrist RGB camera, and palmar tactile sensor on l_wrist / r_wrist.
    # In official Wuji Hand 2 frames: fingers = -Z, thumb = +X, palm = +Y (right) / -Y (left).
    palm_sign = 1.0 if side == "right" else -1.0
    wrist = hspec.body(f"{p}_wrist")
    # Exact center of the closed Wuji Hand 2 thumb-finger-palm grasp pocket.
    wrist.add_site(
        name=f"{side}_grasp",
        pos=[0.004, palm_sign * 0.056, -0.068],
        size=[0.005, 0.0, 0.0],
        rgba=[0.1, 0.9, 0.8, 0.0],
        group=4,
    )
    palm_site = f"{side}_palm_touch_site"
    wrist.add_site(
        name=palm_site,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, palm_sign * 0.018, -0.042],
        size=[0.036, 0.008, 0.030],
        rgba=[0.08, 0.65, 0.58, 0.0],
        group=4,
    )
    hspec.add_sensor(
        name=f"{side}_palm_touch",
        type=mujoco.mjtSensor.mjSENS_TOUCH,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=palm_site,
    )

    # Fingertip touch sensors mounted directly on each official Wuji Hand 2 tip_sensor_frame body.
    for fname in FINGER_NAMES:
        tip_body = hspec.body(f"{p}_{_TIP_FRAME_SUFFIX[fname]}")
        tsite = f"{side}_{fname}_touch_site"
        tip_body.add_site(
            name=tsite,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, palm_sign * 0.002, -0.003, 0.0, palm_sign * 0.002, -0.025],
            size=[0.0095, 0.0, 0.0],
            rgba=[0.1, 0.85, 0.75, 0.0],
            group=4,
        )
        hspec.add_sensor(
            name=f"{side}_{fname}_touch",
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=tsite,
        )

    # Under-wrist (palmar) camera for palm-down posture:
    # - In wrist frame: fingers = -Z (+X world), palm = palm_sign*Y (-Z world), dorsal/up = -palm_sign*Y (+Z world).
    # - Mounting on the palmar underside behind the wrist looking forward-downward places the full palm & fingers
    #   at the TOP of the view and the tabletop & cubes at the BOTTOM of the view.
    cam_pos = np.array([0.0, palm_sign * 0.055, 0.068])
    cam_target = np.array([0.0, palm_sign * 0.080, -0.155])
    wrist.add_camera(
        name=f"{side}_wrist_rgb",
        pos=cam_pos.tolist(),
        xyaxes=_look_at_xyaxes(cam_pos, cam_target, np.array([0.0, -palm_sign, 0.0])),
        fovy=74,
        resolution=[640, 480],
    )

    # Mount l_mount / r_mount on Marvin flange: 180 deg around X maps -Z_hand -> +Z_flange, +X_hand -> +X_flange.
    frame = spec.body(tcp_name).add_frame(pos=[0.0, 0.0, 0.0], quat=[0.0, 1.0, 0.0, 0.0])
    spec.attach(hspec, prefix="", frame=frame)


def robot_spec() -> mujoco.MjSpec:
    """Load Marvin M6 dual-arm URDF, attach official Dual Wuji Hand 2 hands, sensors, and cameras."""
    robot = ET.parse(MARVIN_URDF).getroot()
    for link in robot.findall("link"):
        if link.get("name", "").startswith("TCP_Link_"):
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
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 20
    spec.option.timestep = 0.002

    base = spec.body("base_link")
    base.pos = list(ROBOT_BASE_POS)
    base.quat = list(ROBOT_BASE_QUAT)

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

    for side_tag in ("L", "R"):
        tcp = spec.body(f"TCP_Link_{side_tag}")
        tcp.mass = 0.05
        tcp.inertia = [2e-5, 2e-5, 2e-5]

    # Attach official Left and Right Wuji Hand 2 dexterous hands.
    _attach_wuji_hand2(spec, "left")
    _attach_wuji_hand2(spec, "right")

    # Head/chest RGB camera on base_link looking down at the tabletop workspace.
    head_pos = np.array([0.0, -0.14, 1.48])
    head_target = np.array([0.0, -0.66, 0.72])
    base.add_camera(
        name="head_rgb",
        pos=head_pos.tolist(),
        xyaxes=_look_at_xyaxes(head_pos, head_target, np.array([0.0, 0.0, 1.0])),
        fovy=62,
        resolution=[640, 480],
    )

    return spec


def build_model() -> mujoco.MjModel:
    """Compile the Marvin M6 + Official Dual Wuji Hand 2 tabletop grasping MuJoCo model."""
    spec = robot_spec()

    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    arm_home = {}
    for i in range(1, 8):
        arm_home[f"Joint{i}_L"] = float(np.deg2rad(HOME_LEFT_ARM_DEG[i - 1]))
        arm_home[f"Joint{i}_R"] = float(np.deg2rad(HOME_RIGHT_ARM_DEG[i - 1]))

    hand_home = {}
    for side in SIDES:
        for jname, qval in zip(hand_joint_names(side), WUJI_OPEN_Q, strict=True):
            hand_home[jname] = float(qval)

    for joint in spec.joints:
        name = joint.name
        is_hand = name in hand_home
        actuator = spec.add_actuator(
            name=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=name,
            ctrllimited=True,
            ctrlrange=joint.range,
        )
        if is_hand:
            actuator.forcelimited = True
            actuator.forcerange = [-2.5, 2.5]
            actuator.set_to_position(kp=4.5, dampratio=1.0)
        else:
            jnum = int(name[5])  # Joint{1..7}_{L,R}
            kp = 240.0 if jnum <= 4 else 110.0
            actuator.set_to_position(kp=kp, dampratio=1.0)

    add_scene(spec)
    spec.add_key(name="home")
    model = spec.compile()

    # Populate home keyframe qpos & ctrl by exact compiled joint/actuator name (order-independent).
    home_id = model.key("home").id
    all_home = {**arm_home, **hand_home}
    for name, qval in all_home.items():
        jnt = model.joint(name)
        model.key_qpos[home_id, jnt.qposadr[0]] = qval
        act = model.actuator(name)
        model.key_ctrl[home_id, act.id] = qval
    for slot, (_, joint_name, _, _) in enumerate(OBJECT_SLOTS):
        qadr = model.joint(joint_name).qposadr[0]
        model.key_qpos[home_id, qadr : qadr + 7] = [
            PARKED_POS[0] - slot * 0.25, PARKED_POS[1], PARKED_POS[2], 1.0, 0.0, 0.0, 0.0,
        ]
    return model
