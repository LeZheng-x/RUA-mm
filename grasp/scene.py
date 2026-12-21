"""Tabletop task geometry, in metres. The map uses the same world coordinates."""

import mujoco
import numpy as np

BOUNDS = (-3.5, -2.25, 3.5, 2.25)
START = (-2.10, 0.0)
DOCK = (2.10, 0.0)
TOP = 0.50
OBJECT = (2.72, 0, TOP + 0.08)
# Centre, full dimensions. The clear aisle leads to the front edge of the table.
TABLE = (2.94, 0, 0.72, 1.32)
# The robot starts at the west dock facing the pick station across the aisle.
PLACE_TABLE = (-2.94, 0, 0.72, 0.86)
PLACE_TOP = 0.34
PLACE_DOCK = START
BASKET = (-2.84, 0, PLACE_TOP + 0.018)  # centre of the inner floor
INNER = (0.44, 0.40)
WALL = 0.018
DEPTH = 0.18
DOCKS = {"pick": DOCK, "place": PLACE_DOCK}
TABLES = (TABLE, PLACE_TABLE)
CLEARANCE = 0.45
BOXES = (
    (-1.82, 1.55, 0.66, 0.62, 1.45),
    (-1.36, -1.14, 0.48, 0.84, 0.76),
    (-0.65, 0.99, 0.26, 0.76, 1.20),
    (0.06, -1.46, 0.58, 0.46, 0.40),
    (0.62, 1.70, 0.40, 0.40, 0.70),
    (1.12, -1.16, 0.26, 0.98, 1.10),
    (-2.46, -1.58, 0.54, 0.48, 0.58),
)
# Layouts share seven physical obstacles. Only mocap poses change between episodes.
# Each pair of coordinates corresponds to the block at the same index in BOXES.
_LAYOUTS = (
    ("中央直道", tuple(b[:2] for b in BOXES)),
    (
        "双排货架",
        (
            (-1.5, 1.15),
            (-1.55, -1.15),
            (-0.4, 1.15),
            (-0.35, -1.15),
            (0.75, 1.15),
            (0.85, -1.15),
            (1.8, 1.15),
        ),
    ),
    (
        "双门通道",
        ((-1, 1.05), (-1, -1.14), (1, 1.08), (0, -1.85), (0, 1.75), (1, -1.22), (-2.6, 1.7)),
    ),
    (
        "偏置门廊",
        (
            (-1.45, 1.65),
            (-1.1, -0.98),
            (-0.25, 1.38),
            (0.4, -1.48),
            (1.5, 1.6),
            (1.26, -1.03),
            (-2.5, -1.35),
        ),
    ),
    (
        "中央方柱",
        (
            (0, 0),
            (-1.9, -1.6),
            (1.7, 1.6),
            (0.75, -1.74),
            (-0.7, 1.83),
            (-0.1, -1.6),
            (-2.45, 1.35),
        ),
    ),
    (
        "西侧绕行",
        (
            (-0.85, -0.12),
            (0.35, -1.1),
            (1.45, 1.62),
            (1.55, -1.45),
            (-0.6, 1.82),
            (-1.5, -1.6),
            (-2.4, 1.5),
        ),
    ),
    (
        "东侧绕行",
        (
            (0.85, -0.12),
            (-0.35, -1.1),
            (-1.45, 1.62),
            (-1.55, -1.45),
            (0.6, 1.82),
            (1.5, -1.6),
            (2.4, 1.5),
        ),
    ),
    (
        "横向货架",
        (
            (-0.52, -0.22),
            (0.21, -0.26),
            (0.68, -0.26),
            (1.63, -1.54),
            (0.14, 1.85),
            (-1.4, -1.51),
            (-2.37, 1.37),
        ),
    ),
    (
        "双柱绕行",
        (
            (-0.8, 0),
            (0.84, 0),
            (-1.45, -1.55),
            (-0.2, -1.77),
            (-1.56, 1.85),
            (1.38, -1.63),
            (1.56, 1.82),
        ),
    ),
    (
        "南侧隔断",
        (
            (0, -0.42),
            (0, -1.25),
            (-0.62, -1.42),
            (-1.68, -1.73),
            (0.64, -1.3),
            (1.3, 1.46),
            (-1.85, 1.58),
        ),
    ),
    (
        "错位入口",
        (
            (1.03, -0.18),
            (-1, -1.12),
            (-1.4, 1.57),
            (1.35, -1.57),
            (0.21, 1.9),
            (0.16, -1.33),
            (2.4, 1.59),
        ),
    ),
    (
        "中间低台",
        (
            (1.65, -1.41),
            (-1.35, -1.54),
            (-0.12, -1.31),
            (0, 0),
            (-0.75, 1.5),
            (1.5, 1.6),
            (-2.42, 1.32),
        ),
    ),
    (
        "折线通道",
        (
            (-1.07, -0.26),
            (1.08, 0.36),
            (-0.76, -1.51),
            (1.54, 1.5),
            (-1.27, 1.81),
            (0.91, 1.63),
            (0.45, -1.81),
        ),
    ),
    (
        "斜列箱组",
        (
            (-0.78, -0.6),
            (0.18, -0.18),
            (1.01, 0.21),
            (-1.76, -1.62),
            (-1.44, 1.75),
            (1.36, -1.55),
            (-0.1, 1.92),
        ),
    ),
    (
        "中岛通道",
        (
            (0, -0.13),
            (0.72, -0.17),
            (-0.65, -0.19),
            (-0.8, -1.7),
            (0.1, 1.94),
            (1.66, -1.55),
            (-1.97, 1.57),
        ),
    ),
    (
        "三列门廊",
        (
            (-1.26, 1.06),
            (-1.27, -1.1),
            (0, 1.1),
            (0, -1.0),
            (1.29, 1.05),
            (1.28, -1.16),
            (-2.5, -1.68),
        ),
    ),
)
# Mirrored routes exercise the opposite turn for four of the detours.
LAYOUTS = _LAYOUTS + tuple(
    (name, tuple((x, -y) for x, y in _LAYOUTS[index][1]))
    for name, index in (("北侧隔断", 9), ("反向折线", 12), ("反斜列箱组", 13), ("北侧中岛", 14))
)


def layout_boxes(scene_id):
    if type(scene_id) is not int or not 1 <= scene_id <= len(LAYOUTS):
        raise ValueError("场景编号超出范围")
    return tuple((*xy, *box[2:]) for xy, box in zip(LAYOUTS[scene_id - 1][1], BOXES, strict=True))


def set_layout(data, scene_id):
    boxes = layout_boxes(scene_id)
    for i, (x, y, *_) in enumerate(boxes):
        data.mocap_pos[i, :2] = (x, y)
    return boxes


BOX = mujoco.mjtGeom.mjGEOM_BOX
CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER
STEEL = (0.22, 0.31, 0.36)
TEAL = (0.16, 0.43, 0.46)
OAK = (0.84, 0.65, 0.45)


def scene_info(scene_id=1):
    return {
        "scene_id": scene_id,
        "scenes": [{"id": i, "name": name} for i, (name, _) in enumerate(LAYOUTS, 1)],
        "boxes": layout_boxes(scene_id),
        "table": TABLE,
        "dock": DOCK,
        "bounds": BOUNDS,
        "clearance": CLEARANCE,
        "docks": DOCKS,
        "object_start": OBJECT,
        "table_height": TOP,
        "place_table": PLACE_TABLE,
        "place_height": PLACE_TOP,
        "basket": {"floor": BASKET, "inner": INNER, "depth": DEPTH, "wall": WALL},
    }


def add_scene(spec, grasp_shapes=(), grasp_target=None, grasp_seed=0):
    world = spec.worldbody
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 20
    spec.visual.headlight.ambient[:] = [0.45, 0.45, 0.45]
    spec.visual.global_.offwidth = 800
    spec.visual.global_.offheight = 600
    spec.visual.map.znear = 0.002
    spec.visual.rgba.haze[:] = [0.77, 0.83, 0.85, 1]
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=256,
        height=256,
        rgb1=[0.50, 0.66, 0.76],
        rgb2=[0.89, 0.92, 0.92],
    )
    spec.add_texture(
        name="tiles",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=512,
        height=512,
        rgb1=[0.63, 0.68, 0.69],
        rgb2=[0.67, 0.72, 0.73],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.48, 0.52, 0.54],
    )
    mat = spec.add_material(name="floor_tiles", texuniform=True, texrepeat=[1, 1])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    floor = spec.geom("floor")
    floor.material = "floor_tiles"
    floor.rgba = [1, 1, 1, 1]

    def box(name, pos, dims, color, parent=world):
        parent.add_geom(
            name=name,
            type=BOX,
            pos=pos,
            size=np.array(dims) / 2,
            rgba=[*color, 1],
            contype=1,
            conaffinity=3,
        )

    for i, (x, y, w, d, h) in enumerate(BOXES):
        body = world.add_body(name=f"obstacle{i}", mocap=True, pos=[x, y, h / 2])
        box(f"block{i}", [0, 0, 0], [w, d, h], TEAL if i % 2 == 0 else STEEL, body)
        body.add_geom(
            type=BOX,
            pos=[0, 0, h / 2 - 0.077],
            size=[w / 2 + 0.001, d / 2 + 0.001, 0.016],
            rgba=[0.91, 0.74, 0.45, 1],
            contype=0,
            conaffinity=0,
            group=1,
        )

    for name, (x, y, w, d), height in (
        ("table", TABLE, TOP),
        ("place_table", PLACE_TABLE, PLACE_TOP),
    ):
        box(name, [x, y, height - 0.025], [w, d, 0.05], OAK)
        for i, (u, v) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            box(
                f"{name}_leg{i}",
                [x + u * (w / 2 - 0.06), y + v * (d / 2 - 0.06), (height - 0.05) / 2],
                [0.065, 0.065, height - 0.05],
                STEEL,
            )

    # Four collidable walls leave the top open. Use the inner dimensions for scoring.
    x, y, z = BASKET
    w, d = INNER
    blue = (0.10, 0.39, 0.78)
    box(
        "basket_floor",
        [x, y, (z + PLACE_TOP) / 2],
        [w + 2 * WALL, d + 2 * WALL, z - PLACE_TOP],
        (0.35, 0.68, 0.96),
    )
    for sign in (-1, 1):
        box(
            f"basket_side{sign}",
            [x + sign * (w + WALL) / 2, y, z + DEPTH / 2],
            [WALL, d + 2 * WALL, DEPTH],
            blue,
        )
        box(
            f"basket_end{sign}",
            [x, y + sign * (d + WALL) / 2, z + DEPTH / 2],
            [w, WALL, DEPTH],
            blue,
        )
    if grasp_shapes:
        return [
            _payload(world, shape, (OBJECT[0], (i - (len(grasp_shapes) - 1) / 2) * 0.14, OBJECT[2]), i)
            for i, shape in enumerate(grasp_shapes)
        ]
    if grasp_target is not None:
        from rl.grasp.skill import COLORS, SHAPES

        colors = tuple(COLORS)
        color_index = colors.index(grasp_target.color)
        shape_index = SHAPES.index(grasp_target.shape)
        rng = np.random.default_rng(grasp_seed + 17 * color_index + shape_index)
        other_color = rng.choice([color for color in colors if color != grasp_target.color])
        other_shape = next(shape for shape in SHAPES if shape != grasp_target.shape)
        # Match S0's training distribution: {(a, repeated), (a, other), (b, repeated)},
        # with target being the unique-color object (b, repeated) to sort out.
        objects = [
            (grasp_target.shape, grasp_target.color),
            (grasp_target.shape, other_color),
            (other_shape, other_color),
        ]
        x = rng.uniform(2.675, 2.735, len(objects))
        y = rng.permutation([-0.155, 0.0, 0.155]) + rng.uniform(-0.012, 0.012, len(objects))
        slots = rng.permutation(len(objects))
        return [
            _payload(
                world,
                shape,
                (x[slots[i]], y[slots[i]], OBJECT[2]),
                None if i == 0 else i - 1,
                color,
            )
            for i, (shape, color) in enumerate(objects)
        ]
    obj = _payload(world, "cylinder", OBJECT)
    for z in (-0.056, 0.056):
        obj.add_geom(
            type=CYLINDER,
            pos=[0, 0, z],
            size=[0.0302, 0.004, 0],
            mass=0,
            contype=0,
            conaffinity=0,
            group=1,
            rgba=[1, 0.88, 0.55, 1],
        )
    return [obj]


def _payload(world, shape, pos, index=None, color="orange"):
    from rl.grasp.skill import COLORS

    kind, size = {"cylinder": (CYLINDER, [0.03, 0.08, 0]), "box": (BOX, [0.03, 0.03, 0.08])}[shape]
    obj = world.add_body(name=shape if index is None else f"payload{index}", pos=pos)
    obj.add_freejoint(name="object_pose" if index is None else f"pose{index}")
    obj.add_geom(
        name="target" if index is None else f"item{index}",
        type=kind,
        size=size,
        mass=0.075,
        rgba=[*COLORS[color], 1],
        friction=[1.5, 0.005, 0.001],
        condim=4,
        conaffinity=3,
    )
    return obj
