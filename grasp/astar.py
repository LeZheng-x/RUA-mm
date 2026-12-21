"""Static-map A* and trajectory execution for the grasp scene."""

from heapq import heappop, heappush
from math import atan2, cos, dist, hypot, sin

import numpy as np

from grasp.scene import BASKET, BOUNDS, BOXES, CLEARANCE, OBJECT, TABLES
from grasp.trajectory import SPEED, YAW_RATE, trajectory, turn_delta

CELL = 0.05
MAP_STRIDE = 5  # One preview point per five control ticks.
OBSTACLES = (*BOXES, *TABLES)


def clearance(x, y, obstacles=OBSTACLES):
    return min(
        hypot(max(abs(x - cx) - w / 2, 0), max(abs(y - cy) - h / 2, 0))
        for cx, cy, w, h, *_ in obstacles
    )


def valid_goal(x, y, obstacles=OBSTACLES):
    x0, y0, x1, y1 = BOUNDS
    return x0 <= x <= x1 and y0 <= y <= y1 and clearance(x, y, obstacles) >= CLEARANCE


def heading(point, station):
    target = BASKET if station == "place" else OBJECT
    return atan2(target[1] - point[1], target[0] - point[0])


def plan(start, goal, obstacles=OBSTACLES):
    """Connect exact endpoints to an inflated eight-neighbour grid, then remove bends."""
    start, goal = tuple(start), tuple(goal)

    def valid(x, y):
        return valid_goal(x, y, obstacles)

    xmin, ymin, xmax, ymax = BOUNDS
    if not valid(*goal) or not (xmin <= start[0] <= xmax and ymin <= start[1] <= ymax):
        return []

    # Allow a short retreat from the tighter clearance used for manual grasping.
    # Never allow that exception to open a corridor through an obstacle.
    def free(x, y):
        gap = clearance(x, y, obstacles)
        return gap >= CLEARANCE or (
            hypot(x - start[0], y - start[1]) < 0.15 and gap >= start_gap - 1e-8
        )

    start_gap = clearance(*start, obstacles)

    def visible(a, b):
        steps = max(1, int(dist(a, b) / (CELL / 4)) + 1)
        return all(
            free(a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps)
            for i in range(1, steps + 1)
        )

    if visible(start, goal):
        return [goal]

    def point(node):
        return (xmin + node[0] * CELL, ymin + node[1] * CELL)

    def anchor(pos):
        x, y = round((pos[0] - xmin) / CELL), round((pos[1] - ymin) / CELL)
        # The base may have moved up to 15 cm inside the clearance at pickup.
        reach = 3 if pos == start and start_gap < CLEARANCE else 1
        candidates = [
            (i, j) for i in range(x - reach, x + reach + 1) for j in range(y - reach, y + reach + 1)
        ]
        return min(
            (n for n in candidates if valid(*point(n)) and visible(pos, point(n))),
            key=lambda n: dist(pos, point(n)),
            default=None,
        )

    source, dest = anchor(start), anchor(goal)
    if source is None or dest is None:
        return []
    parent = {source: None}
    costs = {source: 0.0}
    queue = [(dist(source, dest), 0.0, source)]
    moves = [(i, j, hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    open_cells = {}

    def traversable(node):
        if node not in open_cells:
            open_cells[node] = valid(*point(node))
        return open_cells[node]

    while queue:
        _, cost, node = heappop(queue)
        if node == dest:
            break
        if cost > costs[node]:
            continue
        x, y = node
        for dx, dy, length in moves:
            nxt = (x + dx, y + dy)
            score = cost + length
            if score >= costs.get(nxt, float("inf")) or not traversable(nxt):
                continue
            if dx and dy and (not traversable((x + dx, y)) or not traversable((x, y + dy))):
                continue
            costs[nxt] = score
            parent[nxt] = node
            heappush(queue, (score + dist(nxt, dest), score, nxt))
    else:
        return []

    reverse = [goal]
    node = dest
    while node is not None:
        reverse.append(point(node))
        node = parent[node]
    path = []
    current = start
    while reverse:
        for index, candidate in enumerate(reverse):
            if visible(current, candidate):
                path.append(candidate)
                current = candidate
                del reverse[index:]
                break
        else:
            return []
    return path


def safe_route(poses, obstacles):
    """Recheck the filtered trajectory, including the planner's retreat allowance."""
    if not np.isfinite(poses).all():
        return False
    xy = poses[:, :2]
    if np.any(xy < np.array(BOUNDS[:2]) - 1e-8) or np.any(xy > np.array(BOUNDS[2:]) + 1e-8):
        return False
    near_start = np.linalg.norm(xy - xy[0], axis=1) < 0.15
    gap = np.full(len(xy), np.inf)
    for x, y, w, d, *_ in obstacles:
        delta = np.maximum(abs(xy - [x, y]) - [w / 2, d / 2], 0.0)
        gap = np.minimum(gap, np.linalg.norm(delta, axis=1))
    return bool(np.all((gap >= CLEARANCE - 1e-8) | (near_start & (gap >= gap[0] - 1e-8))))


class AStar:
    """Track smooth poses or follow the original polyline if rounding is unsafe."""

    def __init__(self, data, goal, station, boxes=BOXES, dt=0.02, final_yaw=None):
        # Leave room for the gripper to sweep around corners. Tables must remain
        # reachable from the two docks, where the raised tool passes above them.
        reach = dist(data.body("gripper").xpos[:2], data.qpos[:2]) + 0.09
        pad = max(0.0, reach - CLEARANCE)
        inflated = tuple((x, y, w + 2 * pad, d + 2 * pad) for x, y, w, d, _ in boxes)
        obstacles = inflated + TABLES
        self.path = plan(data.qpos[:2], goal, obstacles)
        if not self.path:
            obstacles = boxes + TABLES
            self.path = plan(data.qpos[:2], goal, obstacles)
        self.yaw = heading(goal, station) if final_yaw is None else final_yaw
        self.deadline = data.time + 45
        self.index = 0
        self.samples = None
        self.tick = 0
        if self.path:
            poses = trajectory(data.qpos[:3], self.path, self.yaw, obstacles, dt)
            if poses is not None and len(poses) and safe_route(poses, obstacles):
                self.samples = poses
                self.path = poses[::MAP_STRIDE, :2].tolist() + [list(goal)]

    def step(self, data, dt):
        if data.time >= self.deadline:
            return "timeout"
        ctrl = data.ctrl[:3]
        if self.samples is not None:
            ctrl[:] = self.samples[min(self.tick, len(self.samples) - 1)]
            self.tick += 1
            self.index = min((self.tick - 1) // MAP_STRIDE + 1, len(self.path) - 1)
            if (
                self.tick >= len(self.samples)
                and dist(data.qpos[:2], ctrl[:2]) < 0.008
                and abs(data.qpos[2] - ctrl[2]) < 0.012
            ):
                return "arrived"
            return None
        if self.index == len(self.path):
            delta = turn_delta(self.yaw, ctrl[2])
            ctrl[2] += np.clip(delta, -YAW_RATE * dt, YAW_RATE * dt)
            if abs(turn_delta(self.yaw, data.qpos[2])) < 0.012:
                return "arrived"
            return None
        target = self.path[self.index]
        dx, dy = target - ctrl[:2]
        distance = hypot(dx, dy)
        if distance < 0.001:
            if dist(data.qpos[:2], target) < 0.008:
                self.index += 1
            return None
        delta = turn_delta(atan2(dy, dx), ctrl[2])
        ctrl[2] += np.clip(delta, -YAW_RATE * dt, YAW_RATE * dt)
        if abs(delta) < 0.01 and abs(ctrl[2] - data.qpos[2]) < 0.025:
            step = min(SPEED * dt, distance)
            ctrl[:2] += step * np.array([cos(ctrl[2]), sin(ctrl[2])])
        return None
