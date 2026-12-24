"""Closed-loop verification of DexterousGraspPolicy on benchmark & randomized layouts."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from dexterous.scene import SCENES
from rl.dexterous.simulation import (
    DexterousTable,
    layout_from_scene,
    resting,
    rollout,
    sample_layout,
)
from rl.dexterous.skill import ARMS, COLOR_NAMES, DexterousGoal, DexterousTarget


def evaluate(policy, seed: int, random_scenes: int, out: Path) -> dict:
    rng = np.random.default_rng(seed)
    table = DexterousTable()
    benchmark_rows = []
    random_rows = []
    absent_rejected = 0
    absent_total = 0

    with table.renderer() as renderer:
        for spec in SCENES:
            layout = layout_from_scene(spec.id)
            table.reset(layout)
            act = policy.start(layout.goal)
            res = rollout(table, renderer, layout.goal, act, decisions=130)
            benchmark_rows.append(
                {
                    "scene_id": spec.id,
                    "arm": layout.arm,
                    "color": layout.goal.target.color,
                    "result": res,
                    "seconds": round(float(table.data.time), 2),
                }
            )

        for i in range(random_scenes):
            arm = ARMS[i % len(ARMS)]
            layout = sample_layout(rng, arm=arm)
            table.reset(layout)
            present_colors = {obj.color for obj in layout.scene.objects}
            init_rgb = table.image(renderer, arm)
            for color in COLOR_NAMES:
                if color not in present_colors:
                    absent_goal = DexterousGoal(arm, DexterousTarget(color, "cube"))
                    absent_rejected += int(resting(policy.start(absent_goal)(init_rgb, absent_goal)))
                    absent_total += 1
                    break
            act = policy.start(layout.goal)
            res = rollout(table, renderer, layout.goal, act, decisions=130)
            random_rows.append(
                {
                    "trial": i,
                    "arm": layout.arm,
                    "color": layout.goal.target.color,
                    "multi": len(layout.scene.objects) > 1,
                    "result": res,
                    "seconds": round(float(table.data.time), 2),
                }
            )

    stats = {
        "seed": seed,
        "benchmark_total": len(benchmark_rows),
        "benchmark_result": dict(Counter(r["result"] for r in benchmark_rows)),
        "random_total": len(random_rows),
        "random_result": dict(Counter(r["result"] for r in random_rows)),
        "absent_rejected": absent_rejected,
        "absent_total": absent_total,
    }
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(
        json.dumps(
            {"stats": stats, "benchmark": benchmark_rows, "random": random_rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return stats
