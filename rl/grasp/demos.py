"""Record on-policy expert actions and visual recovery examples in MuJoCo."""

import numpy as np

from rl.grasp.simulation import Table, Teacher, rollout, sample_layout
from rl.grasp.skill import SHAPES, TARGETS


def demonstration(table, renderer, layout, i, disturb):
    teacher = Teacher(table, layout.xy[i])
    trajectory = []
    onset = disturb.integers(1, 12)
    length = disturb.integers(1, 5) if disturb.random() < 0.68 else 0
    lateral = -np.sign(layout.xy[i, 1])
    if abs(layout.xy[i, 1]) < 0.03:
        lateral = disturb.choice([-1, 1])

    def demonstrate(rgb, target):
        action = teacher.action()
        step = len(trajectory)
        trajectory.append((rgb, action))
        # Teach recovery from small alignment errors. Labels always
        # describe the corrective action at the observed pose.
        if onset <= step < onset + length:
            action = action.copy()
            action[1] = lateral
        elif not teacher.closing and disturb.random() < 0.30:
            action = action.copy()
            action[:3] += disturb.normal(0, [0.45, 0.45, 0.12])
        return action

    if rollout(table, renderer, i, layout.targets[i], demonstrate) == "success":
        return trajectory
    return None


def collect(scenes, seed):
    rng = np.random.default_rng(seed)
    disturb = np.random.default_rng(seed + 10000)
    images, actions, tokens, starts, missing = [], [], [], [], []
    successes = 0
    for shape in SHAPES:
        table = Table(shape)
        with table.renderer() as renderer:
            for n in range(scenes // len(SHAPES)):
                layout = sample_layout(rng, shape)
                for i, goal in enumerate(layout.targets):
                    table.reset(layout)
                    trajectory = demonstration(table, renderer, layout, i, disturb)
                    if not trajectory:
                        continue
                    starts.append(len(images))
                    missing.append([t.tokens for t in TARGETS if t not in layout.targets])
                    successes += 1
                    for rgb, action in trajectory:
                        images.append(rgb)
                        actions.append(action)
                        tokens.append(goal.tokens)
                if (n + 1) % 16 == 0:
                    print(
                        f"{shape} {n + 1} layouts, {successes} successful trajectories", flush=True
                    )
    if not images:
        raise RuntimeError("no successful demonstrations")
    return {
        "rgb": np.stack(images),
        "actions": np.array(actions, dtype=np.float32),
        "tokens": np.array(tokens),
        "starts": np.array(starts),
        "missing": np.array(missing),
    }
