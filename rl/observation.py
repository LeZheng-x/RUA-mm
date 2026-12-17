"""Shared observations for vectorized training and single-robot Nav inference."""

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_box_minus

from rl.drive import body_xy, wrap


def goal_error(q, pos, quat, ref):
    base = body_xy(ref[:, :2] - q[:, :2], q[:, 2])
    yaw = wrap(ref[:, 2] - q[:, 2])
    delta = ref[:, 3:6] - pos
    rot = quat_box_minus(ref[:, 6:], quat)
    return torch.cat(
        (
            base,
            yaw[:, None],
            body_xy(delta[:, :2], q[:, 2]),
            delta[:, 2:],
            body_xy(rot[:, :2], q[:, 2]),
            rot[:, 2:],
        ),
        1,
    )


def robot_state(q, qvel, pos, quat, wheels, progress):
    return torch.cat(
        (q, qvel, pos, axis_angle_from_quat(quat), wheels / 10, progress[:, None]), dim=1
    )


def errors(delta):
    return torch.stack(
        (
            delta[:, :2].norm(dim=1),
            delta[:, 2].abs(),
            delta[:, 3:6].norm(dim=1),
            delta[:, 6:].norm(dim=1),
        ),
        dim=1,
    )
