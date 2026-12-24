"""Collect on-policy dexterous pick-and-place demonstrations with visual recovery noise."""

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from dexterous.scene import SCENES, ObjectSpec, SceneSpec
from rl.dexterous.simulation import (
    DexterousLayout,
    DexterousTable,
    DexterousTeacher,
    rollout,
    sample_layout,
)
from rl.dexterous.skill import ARMS, COLOR_NAMES, DexterousGoal, DexterousTarget


def _missing_tokens(layout: DexterousLayout) -> list[tuple[int, int, int]]:
    present_colors = {obj.color for obj in layout.scene.objects}
    absent = [c for c in COLOR_NAMES if c not in present_colors]
    if not absent:
        absent = [c for c in COLOR_NAMES if c != layout.scene.target.color]
    # Pad/slice to 2 absent tokens per layout for clean batching.
    chosen = (absent + absent)[:2]
    return [DexterousGoal(layout.arm, DexterousTarget(c, "cube")).tokens for c in chosen]


def _jitter_scene(spec: SceneSpec, rng: np.random.Generator) -> DexterousLayout:
    objects = tuple(
        ObjectSpec(
            slot=o.slot,
            color=o.color,
            xy=(
                float(o.xy[0] + rng.uniform(-0.015, 0.015)),
                float(o.xy[1] + rng.uniform(-0.015, 0.015)),
            ),
            is_target=o.is_target,
        )
        for o in spec.objects
    )
    basket_xy = (
        float(np.clip(spec.basket_xy[0] + rng.uniform(-0.01, 0.01), 0.20, 0.235)),
        float(np.clip(spec.basket_xy[1] + rng.uniform(-0.012, 0.012), -0.028, 0.028)),
    )
    jittered = SceneSpec(
        id=spec.id,
        name=spec.name,
        instruction=spec.instruction,
        preferred_arm=spec.preferred_arm,
        objects=objects,
        basket_xy=basket_xy,
    )
    goal = DexterousGoal(
        arm=jittered.preferred_arm,
        target=DexterousTarget(jittered.target.color, jittered.target.shape),
    )
    return DexterousLayout(scene=jittered, arm=jittered.preferred_arm, goal=goal)


def demonstration(table: DexterousTable, renderer, layout: DexterousLayout, disturb: np.random.Generator):
    teacher = DexterousTeacher(table)
    trajectory = []
    onset = int(disturb.integers(1, 8))
    length = int(disturb.integers(1, 4)) if disturb.random() < 0.6 else 0
    lat_dir = float(disturb.choice([-0.8, 0.8]))

    def demonstrate(rgb, goal):
        clean_action = teacher.action()
        step = len(trajectory)
        trajectory.append((rgb, clean_action))
        executed = clean_action.copy()
        if teacher.phase == "reach" and onset <= step < onset + length:
            executed[1] = np.clip(executed[1] + lat_dir, -1.0, 1.0)
        elif teacher.phase in ("reach", "carry") and disturb.random() < 0.22:
            executed[:3] = np.clip(executed[:3] + disturb.normal(0.0, [0.35, 0.35, 0.08]), -1.0, 1.0)
        return executed

    if rollout(table, renderer, layout.goal, demonstrate, decisions=110) == "success":
        return trajectory
    return None


def _collect_worker(args):
    worker_id, count, seed, include_benchmark = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    rng = np.random.default_rng(seed + worker_id * 1009)
    disturb = np.random.default_rng(seed + 50000 + worker_id * 1009)
    table = DexterousTable()

    images, actions, tokens, starts, missing = [], [], [], [], []
    layouts = []
    if include_benchmark:
        for spec in SCENES:
            for _ in range(3):
                layouts.append(_jitter_scene(spec, rng))
    for i in range(count):
        arm = ARMS[(i + worker_id) % len(ARMS)]
        layouts.append(sample_layout(rng, arm=arm))

    with table.renderer() as renderer:
        for layout in layouts:
            table.reset(layout)
            traj = demonstration(table, renderer, layout, disturb)
            if not traj:
                continue
            starts.append(len(images))
            missing.append(_missing_tokens(layout))
            tok = layout.goal.tokens
            for rgb, action in traj:
                images.append(rgb)
                actions.append(action)
                tokens.append(tok)
    return images, actions, tokens, starts, missing


def collect(episodes: int, seed: int, workers: int = 8) -> dict:
    workers = max(1, min(workers, episodes))
    per_worker = [episodes // workers + (1 if i < episodes % workers else 0) for i in range(workers)]
    tasks = [(i, per_worker[i], seed, i == 0) for i in range(workers)]

    images, actions, tokens, starts, missing = [], [], [], [], []
    if workers == 1:
        parts = [_collect_worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_collect_worker, tasks))

    for w_images, w_actions, w_tokens, w_starts, w_missing in parts:
        offset = len(images)
        starts.extend(s + offset for s in w_starts)
        missing.extend(w_missing)
        images.extend(w_images)
        actions.extend(w_actions)
        tokens.extend(w_tokens)

    if not images:
        raise RuntimeError("no successful dexterous demonstrations collected")
    print(f"Collected {len(starts)} successful dexterous trajectories ({len(images)} RGB pairs)", flush=True)
    return {
        "rgb": np.stack(images),
        "actions": np.array(actions, dtype=np.float32),
        "tokens": np.array(tokens, dtype=np.int64),
        "starts": np.array(starts, dtype=np.int64),
        "missing": np.array(missing, dtype=np.int64),
    }
