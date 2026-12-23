"""Tabletop dexterous grasping benchmark scenes for Marvin M6 + Wuji Hand 2."""

from dataclasses import dataclass

import mujoco
import numpy as np

# World frame: +X forward (robot -> table), +Y left, +Z up.
ROBOT_BASE_POS = (-0.48, 0.0, 0.082)
# Rotate Stand-m6 by +90 deg around Z so its -Y front faces +X and +X left faces +Y.
ROBOT_BASE_QUAT = (0.7071067811865476, 0.0, 0.0, 0.7071067811865476)

TOP = 0.76
TABLE = (0.20, 0.0, 0.56, 1.10)  # (cx, cy, size_x, size_y)
# Tabletop 2D map bounds (x_min, y_min, x_max, y_max) in world metres.
BOUNDS = (-0.20, -0.62, 0.54, 0.62)

# Target tray inner dimensions for tabletop pick-and-place scenes.
TRAY_INNER = (0.20, 0.20)
TRAY_WALL = 0.012
TRAY_DEPTH = 0.030

COLORS = {
    "orange": (0.90, 0.42, 0.12),
    "blue": (0.14, 0.46, 0.84),
    "green": (0.16, 0.66, 0.36),
    "red": (0.85, 0.22, 0.22),
    "yellow": (0.92, 0.74, 0.14),
}
COLOR_ZH = {
    "orange": "橙色",
    "blue": "蓝色",
    "green": "绿色",
    "red": "红色",
    "yellow": "黄色",
}
SHAPE_ZH = {
    "cylinder": "圆柱",
    "box": "方块",
}

CYLINDER_SIZE = (0.032, 0.075, 0.0)  # radius 3.2 cm, height 15 cm
BOX_SIZE = (0.030, 0.030, 0.060)  # 6 cm x 6 cm x 12 cm

# Three fixed object slots in the MuJoCo model; inactive slots are parked below the floor.
OBJECT_SLOTS = (
    ("obj0", "pose0", "cylinder", CYLINDER_SIZE),
    ("obj1", "pose1", "box", BOX_SIZE),
    ("obj2", "pose2", "cylinder", CYLINDER_SIZE),
)
PARKED_POS = (-5.0, 0.0, -5.0)


@dataclass(frozen=True)
class ObjectSpec:
    slot: int
    color: str
    xy: tuple[float, float]
    is_target: bool = False

    @property
    def shape(self) -> str:
        return OBJECT_SLOTS[self.slot][2]

    @property
    def half_height(self) -> float:
        size = OBJECT_SLOTS[self.slot][3]
        return size[1] if self.shape == "cylinder" else size[2]

    @property
    def label(self) -> str:
        return f"{COLOR_ZH[self.color]}{SHAPE_ZH[self.shape]}"


@dataclass(frozen=True)
class SceneSpec:
    id: int
    name: str
    task_type: str  # "lift" or "place"
    instruction: str
    preferred_arm: str  # "right", "left", or "either"
    objects: tuple[ObjectSpec, ...]
    tray_xy: tuple[float, float] | None = None

    @property
    def target(self) -> ObjectSpec:
        return next(o for o in self.objects if o.is_target)


SCENES: tuple[SceneSpec, ...] = (
    SceneSpec(
        id=1,
        name="单物抓取 · 橙色圆柱",
        task_type="lift",
        instruction="使用右灵巧手抓取桌上的橙色圆柱并稳定抬起至少 8 cm。",
        preferred_arm="right",
        objects=(ObjectSpec(slot=0, color="orange", xy=(0.14, -0.15), is_target=True),),
    ),
    SceneSpec(
        id=2,
        name="单物抓取 · 蓝色方块",
        task_type="lift",
        instruction="使用右灵巧手抓取桌上的蓝色方块并稳定抬起至少 8 cm。",
        preferred_arm="right",
        objects=(ObjectSpec(slot=1, color="blue", xy=(0.14, -0.12), is_target=True),),
    ),
    SceneSpec(
        id=3,
        name="左手抓取 · 绿色圆柱",
        task_type="lift",
        instruction="使用左灵巧手抓取桌面左侧的绿色圆柱并稳定抬起至少 8 cm。",
        preferred_arm="left",
        objects=(ObjectSpec(slot=0, color="green", xy=(0.14, 0.15), is_target=True),),
    ),
    SceneSpec(
        id=4,
        name="多物分拣 · 抓取红色圆柱",
        task_type="lift",
        instruction="桌上有三个物体，请识别并抓取红色圆柱，稳定抬起至少 8 cm。",
        preferred_arm="right",
        objects=(
            ObjectSpec(slot=0, color="red", xy=(0.15, -0.16), is_target=True),
            ObjectSpec(slot=1, color="blue", xy=(0.17, 0.02), is_target=False),
            ObjectSpec(slot=2, color="green", xy=(0.15, 0.18), is_target=False),
        ),
    ),
    SceneSpec(
        id=5,
        name="多物分拣 · 抓取蓝色方块",
        task_type="lift",
        instruction="桌上有三个物体，请使用合适的灵巧手抓取左侧的蓝色方块并抬起至少 8 cm。",
        preferred_arm="left",
        objects=(
            ObjectSpec(slot=1, color="blue", xy=(0.15, 0.16), is_target=True),
            ObjectSpec(slot=0, color="orange", xy=(0.18, -0.02), is_target=False),
            ObjectSpec(slot=2, color="yellow", xy=(0.15, -0.18), is_target=False),
        ),
    ),
    SceneSpec(
        id=6,
        name="桌面搬运 · 放入蓝色托盘",
        task_type="place",
        instruction="抓取右侧橙色圆柱，搬运并稳妥放入桌面中央偏左的蓝色托盘内。",
        preferred_arm="right",
        objects=(ObjectSpec(slot=0, color="orange", xy=(0.14, -0.18), is_target=True),),
        tray_xy=(0.16, 0.14),
    ),
)


def get_scene(scene_id: int) -> SceneSpec:
    if type(scene_id) is not int or not 1 <= scene_id <= len(SCENES):
        raise ValueError(f"场景编号必须是 1 到 {len(SCENES)} 的整数")
    return SCENES[scene_id - 1]


def set_layout(model: mujoco.MjModel, data: mujoco.MjData, scene_id: int) -> SceneSpec:
    """Position active objects and target tray for the chosen tabletop benchmark scene."""
    spec = get_scene(scene_id)
    active = {obj.slot: obj for obj in spec.objects}
    for slot, (geom_name, joint_name, _, _) in enumerate(OBJECT_SLOTS):
        jnt_id = model.joint(joint_name).id
        qadr = model.jnt_qposadr[jnt_id]
        vadr = model.jnt_dofadr[jnt_id]
        geom_id = model.geom(geom_name).id
        if slot in active:
            obj = active[slot]
            data.qpos[qadr : qadr + 3] = (obj.xy[0], obj.xy[1], TOP + obj.half_height + 0.001)
            data.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
            model.geom_rgba[geom_id] = (*COLORS[obj.color], 1.0)
            model.geom_contype[geom_id] = 1
            model.geom_conaffinity[geom_id] = 3
        else:
            data.qpos[qadr : qadr + 3] = (PARKED_POS[0] - slot * 0.25, PARKED_POS[1], PARKED_POS[2])
            data.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0
        data.qvel[vadr : vadr + 6] = 0.0

    tray_mocap = model.body("target_tray").mocapid[0]
    tray_geoms = ("tray_floor", "tray_x-1", "tray_x1", "tray_y-1", "tray_y1")
    if spec.tray_xy is not None:
        data.mocap_pos[tray_mocap] = (spec.tray_xy[0], spec.tray_xy[1], TOP)
        for gname in tray_geoms:
            gid = model.geom(gname).id
            model.geom_contype[gid] = 1
            model.geom_conaffinity[gid] = 3
    else:
        data.mocap_pos[tray_mocap] = (-5.0, 0.0, -5.0)
        for gname in tray_geoms:
            gid = model.geom(gname).id
            model.geom_contype[gid] = 0
            model.geom_conaffinity[gid] = 0
    data.mocap_quat[tray_mocap] = (1.0, 0.0, 0.0, 0.0)
    return spec


def scene_info(scene_id: int = 1) -> dict:
    spec = get_scene(scene_id)
    return {
        "scene_id": spec.id,
        "scenes": [{"id": s.id, "name": s.name} for s in SCENES],
        "name": spec.name,
        "task_type": spec.task_type,
        "instruction": spec.instruction,
        "preferred_arm": spec.preferred_arm,
        "table": TABLE,
        "table_height": TOP,
        "bounds": BOUNDS,
        "robot_base": ROBOT_BASE_POS[:2],
        "target_slot": spec.target.slot,
        "target_label": spec.target.label,
        "objects": [
            {
                "slot": o.slot,
                "name": OBJECT_SLOTS[o.slot][0],
                "shape": o.shape,
                "color": o.color,
                "label": o.label,
                "is_target": o.is_target,
                "start": [o.xy[0], o.xy[1], TOP + o.half_height],
            }
            for o in spec.objects
        ],
        "tray": (
            {
                "center": [spec.tray_xy[0], spec.tray_xy[1], TOP],
                "inner": list(TRAY_INNER),
                "depth": TRAY_DEPTH,
                "wall": TRAY_WALL,
            }
            if spec.tray_xy is not None
            else None
        ),
    }


def add_scene(spec: mujoco.MjSpec) -> None:
    """Add tabletop, lighting, reusable object slots, and mocap target tray."""
    world = spec.worldbody
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 20
    spec.visual.headlight.ambient[:] = [0.36, 0.36, 0.36]
    spec.visual.headlight.diffuse[:] = [0.45, 0.45, 0.45]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.map.znear = 0.005
    spec.visual.rgba.haze[:] = [0.82, 0.87, 0.89, 1.0]

    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=256,
        height=256,
        rgb1=[0.54, 0.68, 0.78],
        rgb2=[0.91, 0.94, 0.95],
    )
    spec.add_texture(
        name="lab_floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=512,
        height=512,
        rgb1=[0.68, 0.72, 0.74],
        rgb2=[0.73, 0.77, 0.79],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.55, 0.59, 0.61],
    )
    mat = spec.add_material(name="floor_mat", texuniform=True, texrepeat=[1, 1])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_floor"

    world.add_light(pos=[0.35, -0.8, 2.6], dir=[-0.1, 0.25, -1.0], diffuse=[0.8, 0.8, 0.8])
    world.add_light(pos=[-0.4, 0.9, 2.4], dir=[0.2, -0.25, -1.0], diffuse=[0.45, 0.45, 0.45])
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        material="floor_mat",
        rgba=[1, 1, 1, 1],
        contype=1,
        conaffinity=3,
    )

    # Ergonomic manipulation workbench in front of Marvin M6.
    tx, ty, tw, td = TABLE
    oak = [0.83, 0.68, 0.50, 1.0]
    steel = [0.22, 0.27, 0.31, 1.0]
    world.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[tx, ty, TOP - 0.02],
        size=[tw / 2, td / 2, 0.02],
        rgba=oak,
        friction=[1.0, 0.005, 0.001],
        contype=1,
        conaffinity=3,
    )
    # Subtle tabletop workspace grid guide border (visual only).
    world.add_geom(
        name="table_mat",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[tx - 0.02, ty, TOP + 0.0004],
        size=[0.20, 0.36, 0.0004],
        rgba=[0.92, 0.95, 0.94, 0.55],
        contype=0,
        conaffinity=0,
        group=1,
    )
    for i, (u, v) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        world.add_geom(
            name=f"table_leg{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[tx + u * (tw / 2 - 0.045), ty + v * (td / 2 - 0.045), (TOP - 0.04) / 2],
            size=[0.025, 0.025, (TOP - 0.04) / 2],
            rgba=steel,
            contype=1,
            conaffinity=3,
        )

    # Movable mocap target tray (parked below floor when unused).
    tray = world.add_body(name="target_tray", mocap=True, pos=[0.20, 0.0, -5.0])
    iw, id_ = TRAY_INNER
    wall = TRAY_WALL
    depth = TRAY_DEPTH
    tray.add_geom(
        name="tray_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, 0, 0.004],
        size=[iw / 2 + wall, id_ / 2 + wall, 0.004],
        rgba=[0.30, 0.64, 0.94, 1.0],
        friction=[1.2, 0.005, 0.001],
        contype=1,
        conaffinity=3,
    )
    rim = [0.10, 0.40, 0.78, 1.0]
    for sign in (-1, 1):
        tray.add_geom(
            name=f"tray_x{sign}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sign * (iw + wall) / 2, 0, 0.004 + depth / 2],
            size=[wall / 2, id_ / 2 + wall, depth / 2],
            rgba=rim,
            contype=1,
            conaffinity=3,
        )
        tray.add_geom(
            name=f"tray_y{sign}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, sign * (id_ + wall) / 2, 0.004 + depth / 2],
            size=[iw / 2, wall / 2, depth / 2],
            rgba=rim,
            contype=1,
            conaffinity=3,
        )

    # Reusable tabletop graspable objects.
    for slot, (geom_name, joint_name, shape, size) in enumerate(OBJECT_SLOTS):
        gtype = (
            mujoco.mjtGeom.mjGEOM_CYLINDER
            if shape == "cylinder"
            else mujoco.mjtGeom.mjGEOM_BOX
        )
        body = world.add_body(
            name=f"payload_{geom_name}",
            pos=[PARKED_POS[0] + slot * 0.25, PARKED_POS[1], PARKED_POS[2]],
        )
        body.add_freejoint(name=joint_name)
        body.add_geom(
            name=geom_name,
            type=gtype,
            size=list(size),
            mass=0.11,
            rgba=[*COLORS["orange"], 1.0],
            friction=[1.8, 0.01, 0.002],
            condim=4,
            solref=[0.006, 1.0],
            contype=1,
            conaffinity=3,
        )
