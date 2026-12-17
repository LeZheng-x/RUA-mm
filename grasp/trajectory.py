"""Clearance-constrained path smoothing and time parameterization for the Tracer."""

from math import ceil, pi

import numpy as np

from grasp.scene import BOUNDS, CLEARANCE

SPACING = 0.02  # metres
SPEED = 0.45  # m/s
ACCEL = 0.65  # m/s²
YAW_RATE = 1.0  # rad/s
YAW_ACCEL = 2.4  # rad/s²
YAW_LIMIT = 6.0  # base_z in z1_tracer.urdf


def turn_delta(target, yaw):
    """Choose the shortest turn to an equivalent heading within base_z limits."""
    headings = (target, target - 2 * pi, target + 2 * pi)
    return min((a - yaw for a in headings if abs(a) < YAW_LIMIT), key=abs)


def arc_length(xy):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def interpolate(t, knots, values):
    return np.column_stack([np.interp(t, knots, col) for col in values.T])


def smooth_path(points, obstacles):
    """Minimize discrete bending with fixed endpoints and local separating planes."""
    length = arc_length(points)
    s = np.linspace(0, length[-1], max(3, ceil(length[-1] / SPACING) + 1))
    xy = interpolate(s, length, points)
    if len(points) == 2:
        return xy

    # Each sample stays on the free side of the tangent to each inflated box.
    # Reserve a small margin for interpolation between samples. Near pickup,
    # preserve the original path's permitted retreat from the edge of the table.
    constraints = []
    for x, y, w, d, *_ in obstacles:
        delta = xy - [x, y]
        outward = delta - delta.clip([-w / 2, -d / 2], [w / 2, d / 2])
        gap = np.linalg.norm(outward, axis=1)
        near = np.flatnonzero(gap < CLEARANCE + 0.35)
        if len(near):
            normal = outward[near] / np.maximum(gap[near, None], 1e-9)
            margin = np.minimum(CLEARANCE + 0.012, gap[near] + np.minimum(0.012, s[near] * 0.25))
            constraints.append((near, normal, (xy[near] * normal).sum(1) + margin - gap[near]))

    # Projected Laplacian smoothing. The endpoints are the measured base and
    # the exact clicked goal, even when neither is a grid centre.
    start, end = xy[[0, -1]].copy()
    for _ in range(220):
        xy[1:-1] += 0.42 * (xy[:-2] + xy[2:] - 2 * xy[1:-1])
        for indices, normal, limit in constraints:
            correction = np.maximum(0, limit - (normal * xy[indices]).sum(1))
            xy[indices] += normal * correction[:, None]
        np.clip(xy, BOUNDS[:2], BOUNDS[2:], out=xy)
        xy[0], xy[-1] = start, end
    return xy


def turn(angle, start, dt):
    """A rest-to-rest trapezoidal turn with a triangular profile for small angles."""
    distance = abs(angle)
    if distance < 1e-8:
        return np.empty((0, 3))
    ramp = min(YAW_RATE / YAW_ACCEL, np.sqrt(distance / YAW_ACCEL))
    total = ramp + distance / (YAW_ACCEL * ramp)
    steps = ceil(total / dt)
    t = np.linspace(0, total, steps + 1)[1:]
    u = np.minimum(t, total - t)
    offset = YAW_ACCEL * np.where(u < ramp, 0.5 * u**2, ramp * (u - 0.5 * ramp))
    poses = np.tile(start, (steps, 1))
    poses[:, 2] += np.sign(angle) * np.where(t <= total / 2, offset, distance - offset)
    return poses


def drive_profile(xy, yaw, dt):
    """Use forward/backward speed passes so braking starts before a tight turn."""
    s = arc_length(xy)
    curvature = np.gradient(yaw, s)
    speed = np.minimum(SPEED, YAW_RATE / np.maximum(abs(curvature), 1e-8))
    # d(angular velocity)/dt = curvature * acceleration + v² * d(curvature)/ds
    change = np.abs(np.gradient(curvature, s))
    speed = np.minimum(speed, np.sqrt(YAW_ACCEL / np.maximum(change, 1e-8)))
    speed[0] = speed[-1] = 0
    ds = np.diff(s)
    for i in range(1, len(s)):
        speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * ACCEL * ds[i - 1]))
    for i in range(len(s) - 2, -1, -1):
        speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * ACCEL * ds[i]))
    times = np.r_[0, np.cumsum(2 * ds / (speed[1:] + speed[:-1]))]
    t = np.linspace(0, times[-1], ceil(times[-1] / dt) + 1)[1:]
    i = np.searchsorted(times, t, side="left") - 1
    elapsed = t - times[i]
    accel = (speed[i + 1] - speed[i]) / (times[i + 1] - times[i])
    progress = s[i] + elapsed * (speed[i] + 0.5 * accel * elapsed)
    return interpolate(progress, s, np.column_stack((xy, yaw)))


def trajectory(start, path, final_yaw, obstacles, dt):
    """Return time samples (x,y,unwrapped yaw) or None for a stop-turn fallback."""
    start = np.asarray(start, dtype=float)
    points = np.vstack((start[:2], path))
    if arc_length(points)[-1] < 1e-5:
        return np.vstack((start, turn(turn_delta(final_yaw, start[2]), start, dt)))
    xy = smooth_path(points, obstacles)
    if np.any(np.diff(arc_length(xy)) < 1e-6):
        return None
    tangent = np.gradient(xy, axis=0)
    yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    # Pick a continuous equivalent angle over the entire route.
    offsets = [k * 2 * pi for k in (-1, 0, 1) if np.max(abs(yaw + k * 2 * pi)) < YAW_LIMIT]
    if not offsets:
        return None
    yaw += min(offsets, key=lambda a: abs(yaw[0] + a - start[2]))
    drive = drive_profile(xy, yaw, dt)
    poses = np.vstack(
        (
            start,
            turn(yaw[0] - start[2], start, dt),
            drive,
            turn(turn_delta(final_yaw, yaw[-1]), drive[-1], dt),
        )
    )
    # Round velocity transitions over a short symmetric window; pad with rest
    # so filtering does not shift either the pickup or the docking pose.
    half = max(1, round(0.16 / dt))
    window = np.hanning(2 * half + 1)
    padded = np.pad(poses, ((2 * half, 2 * half), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(col, window / window.sum(), "valid") for col in padded.T])
