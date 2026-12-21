"""Whole grasp verification with optional paired open/closed-loop disturbances."""

import json
from collections import Counter

import numpy as np

from rl.grasp.simulation import Table, resting, rollout, sample_layout
from rl.grasp.skill import SHAPES, TARGETS


def trial(table, renderer, layout, index, policy, recovery):
    target = layout.targets[index]
    table.reset(layout)
    act = policy.start(target)
    reference = []

    def record(rgb, goal):
        action = act(rgb, goal)
        reference.append(action)
        return action

    result = rollout(table, renderer, index, target, record)
    row = {**vars(target), "result": result, "seconds": round(table.data.time, 2)}
    if not recovery:
        return row

    # Inject the same lateral velocity into both controllers at 0.5–0.8 s.
    # The simulator chooses the sign, which is never exposed to the network.
    direction = -1 if layout.xy[index, 1] > 0 else 1

    def disturbed(controller):
        table.reset(layout)
        tick = 0

        def advance(rgb, goal):
            nonlocal tick
            if controller is None:
                command = reference[min(tick, len(reference) - 1)].copy()
            else:
                command = controller(rgb, goal)
            if 5 <= tick < 8:
                command[1] = direction
            tick += 1
            return command

        return rollout(table, renderer, index, target, advance)

    row["replay"] = disturbed(None)
    row["feedback"] = disturbed(policy.start(target))
    return row


def evaluate(policy, seed, scenes, out, recovery=False):
    rng = np.random.default_rng(seed)
    results = []
    absent = 0
    for shape in SHAPES:
        table = Table(shape)
        with table.renderer() as renderer:
            for _ in range(scenes // len(SHAPES)):
                layout = sample_layout(rng, table.shape)
                table.reset(layout)
                image = table.image(renderer)
                for target in TARGETS:
                    if target not in layout.targets:
                        absent += int(resting(policy.start(target)(image, target)))
                for i in range(len(layout.targets)):
                    row = trial(table, renderer, layout, i, policy, recovery)
                    results.append({"scene": len(results) // 3, **row})
        print(f"Evaluated {len(results)} grasps", flush=True)
    stats = {
        "seed": seed,
        "grasps": len(results),
        "absent_rejected": absent,
        "absent_total": scenes * 3,
    }
    for key in ("result", "replay", "feedback") if recovery else ("result",):
        stats[key] = dict(Counter(r[key] for r in results))
    print(stats, flush=True)
    (out / "eval.json").write_text(json.dumps({"stats": stats, "trials": results}, indent=2) + "\n")
