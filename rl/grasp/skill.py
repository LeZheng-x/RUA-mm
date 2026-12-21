"""S0 vocabulary and continuous end-effector action contract."""

from dataclasses import dataclass

COLORS = {"orange": (0.97, 0.26, 0.055), "blue": (0.09, 0.41, 0.95), "green": (0.12, 0.79, 0.32)}
SHAPES = ("cylinder", "box")
WIDTH, HEIGHT = 128, 96
PERIOD = 0.10
# These are the robot's live cameras, in input-channel order.
VIEWS = ("front_rgb", "wrist_rgb")
CONTRACT = {
    "version": "rgb-servo-chassis-wrist-v2",
    "colors": list(COLORS),
    "shapes": list(SHAPES),
    "rgb": [list(VIEWS), HEIGHT, WIDTH, 3],
    "period_s": PERIOD,
    "action": ["vx", "vy", "vz", "opening"],
    "max_speed_m_s": 0.12,
    "max_opening_m": 0.11,
}


@dataclass(frozen=True)
class Target:
    color: str
    shape: str

    def __post_init__(self):
        if not isinstance(self.color, str) or self.color not in COLORS or self.shape not in SHAPES:
            raise ValueError(f"color must be one of {tuple(COLORS)}, shape one of {SHAPES}")

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or set(value) != {"color", "shape"}:
            raise ValueError("抓取目标只能包含 color 和 shape")
        return cls(**value)

    @property
    def label(self):
        color = {"orange": "橙色", "blue": "蓝色", "green": "绿色"}[self.color]
        return color + {"cylinder": "圆柱", "box": "长方体"}[self.shape]

    @property
    def tokens(self):
        return tuple(COLORS).index(self.color), SHAPES.index(self.shape)


TARGETS = tuple(Target(color, shape) for color in COLORS for shape in SHAPES)
