"""A* path planning on the occupancy grid with line-of-sight shortcutting."""

from __future__ import annotations

import heapq

import numpy as np

from world2.sim.occupancy import OccupancyGrid

_NEIGHBOURS = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.4142),
    (-1, 1, 1.4142),
    (1, -1, 1.4142),
    (1, 1, 1.4142),
]


def _nearest_free(grid: OccupancyGrid, rc: tuple[int, int], max_radius: int = 10) -> tuple[int, int] | None:
    if grid.in_bounds(rc) and not grid.occupied[rc]:
        return rc
    for rad in range(1, max_radius + 1):
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                cand = (rc[0] + dr, rc[1] + dc)
                if grid.in_bounds(cand) and not grid.occupied[cand]:
                    return cand
    return None


def astar(grid: OccupancyGrid, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    s = _nearest_free(grid, start)
    g = _nearest_free(grid, goal)
    if s is None or g is None:
        return None
    occ = grid.occupied

    def h(a: tuple[int, int]) -> float:
        dr, dc = abs(a[0] - g[0]), abs(a[1] - g[1])
        return (dr + dc) + (1.4142 - 2) * min(dr, dc)

    open_heap: list[tuple[float, int, tuple[int, int]]] = [(h(s), 0, s)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    cost = {s: 0.0}
    counter = 1
    closed: set[tuple[int, int]] = set()
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == g:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        closed.add(cur)
        for dr, dc, w in _NEIGHBOURS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not grid.in_bounds(nxt) or occ[nxt]:
                continue
            if dr and dc and (occ[cur[0] + dr, cur[1]] or occ[cur[0], cur[1] + dc]):
                continue  # no corner cutting
            c = cost[cur] + w
            if c < cost.get(nxt, np.inf):
                cost[nxt] = c
                came[nxt] = cur
                counter += 1
                heapq.heappush(open_heap, (c + h(nxt), counter, nxt))
    return None


def line_free(grid: OccupancyGrid, a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Bresenham check that every cell between a and b is free."""
    r0, c0 = a
    r1, c1 = b
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    err = dr - dc
    r, c = r0, c0
    while True:
        if grid.occupied[r, c]:
            return False
        if (r, c) == (r1, c1):
            return True
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def shortcut(grid: OccupancyGrid, path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_free(grid, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def plan_path(
    grid: OccupancyGrid, start_xy: np.ndarray, goal_xy: np.ndarray, simplify: bool = True
) -> list[np.ndarray] | None:
    cells = astar(grid, grid.world_to_cell(np.asarray(start_xy)), grid.world_to_cell(np.asarray(goal_xy)))
    if cells is None:
        return None
    if simplify:
        cells = shortcut(grid, cells)
    pts = [grid.cell_to_world(c) for c in cells]
    pts[-1] = np.asarray(goal_xy, dtype=np.float64)[:2] if grid.is_free(np.asarray(goal_xy)) else pts[-1]
    return pts


def path_length(path: list[np.ndarray]) -> float:
    return float(sum(np.linalg.norm(path[i + 1] - path[i]) for i in range(len(path) - 1)))
