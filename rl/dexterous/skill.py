"""Dexterous S0 vocabulary and continuous dual-arm end-effector + Wuji Hand 2 contract."""

from dataclasses import dataclass

from dexterous.scene import COLOR_ZH, COLORS, SHAPE_ZH

ARMS = ("left", "right")
ARM_ZH = {"left": "左灵巧手", "right": "右灵巧手"}
COLOR_NAMES = tuple(COLORS)
SHAPES = ("cube",)

WIDTH, HEIGHT = 128, 96
PERIOD = 0.10  # 10 Hz policy inference, executed at 50 Hz IK
VIEWS = ("head_rgb", "wrist_rgb")  # wrist_rgb resolves to f"{arm}_wrist_rgb"
MAX_SPEED = 0.14  # m/s, matches DualArmTeleop.EE_SPEED
HAND_SPEED = 1.4  # closure units/s, matches DualArmTeleop.HAND_SPEED

CONTRACT = {
    "version": "dexterous-rgb-servo-v1",
    "arms": list(ARMS),
    "colors": list(COLOR_NAMES),
    "shapes": list(SHAPES),
    "rgb": [list(VIEWS), HEIGHT, WIDTH, 3],
    "period_s": PERIOD,
    "action": ["vx", "vy", "vz", "closure"],
    "max_speed_m_s": MAX_SPEED,
    "hand_speed_s": HAND_SPEED,
}


@dataclass(frozen=True)
class DexterousTarget:
    color: str
    shape: str = "cube"

    def __post_init__(self):
        if (
            not isinstance(self.color, str)
            or self.color not in COLORS
            or not isinstance(self.shape, str)
            or self.shape not in SHAPES
        ):
            raise ValueError(f"color must be one of {COLOR_NAMES}, shape one of {SHAPES}")

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or set(value) != {"color", "shape"}:
            raise ValueError("抓取目标只能包含 color 和 shape")
        return cls(**value)

    @property
    def label(self) -> str:
        return f"{COLOR_ZH[self.color]}{SHAPE_ZH[self.shape]}"

    @property
    def tokens(self) -> tuple[int, int]:
        return COLOR_NAMES.index(self.color), SHAPES.index(self.shape)


@dataclass(frozen=True)
class DexterousGoal:
    arm: str
    target: DexterousTarget

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if not isinstance(self.target, DexterousTarget):
            raise TypeError("target must be a DexterousTarget")

    @classmethod
    def parse(cls, arm: str, target) -> "DexterousGoal":
        parsed = target if isinstance(target, DexterousTarget) else DexterousTarget.parse(target)
        return cls(arm=arm, target=parsed)

    @property
    def label(self) -> str:
        return f"{ARM_ZH[self.arm]}抓取{self.target.label}"

    @property
    def tokens(self) -> tuple[int, int, int]:
        color_idx, shape_idx = self.target.tokens
        return ARMS.index(self.arm), color_idx, shape_idx


TARGETS = tuple(DexterousTarget(color, shape) for color in COLOR_NAMES for shape in SHAPES)
GOALS = tuple(DexterousGoal(arm, target) for arm in ARMS for target in TARGETS)
