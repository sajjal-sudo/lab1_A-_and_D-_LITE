"""
A* search on a 50x50 grid
==========================
Scenario
  * 50x50 grid, 4-connected moves, every move costs 1, Manhattan heuristic
    (admissible + consistent, so A* is optimal and a closed set is safe).
  * Random obstacles at the same ~25% density as the original 10x10 version
    (625 obstacles here vs 25 on a 10x10 grid); the whole map is known in
    advance.
  * Same SEED / same generator as dstar_lite.py -> you get the SAME map,
    so you can compare the two algorithms directly (if you scale that
    script's grid to match).

Legend (in the window)
  black = obstacle | light blue = open list (frontier) | khaki = closed list (expanded)
  green line = final path
  in a cell:  top = f = g + h,  middle = g,  bottom = h
  (per-cell f/g/h text auto-hides above ~25x25 - too small to read at that
  density; toggle SHOW_VALUES yourself if you want to force it on)

Run:   python astar.py        (needs:  pip install matplotlib)
"""
import heapq
import random
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# ============================== CONFIG ==============================
GRID_SIZE = 100
NUM_OBSTACLES = 2000           # ~25% density, same ratio as the 10x10/25 original
START = (0, 0)               # (row, col); row 0 is the TOP row
GOAL = (GRID_SIZE - 1, GRID_SIZE - 1)
SEED = 7                     # None -> a different random map every run
DELAY = max(0.02, 0.5 * (100 / GRID_SIZE ** 2))  # auto-scaled so playback stays watchable
SHOW_VALUES = GRID_SIZE <= 25  # per-cell f/g/h text gets unreadable on bigger grids
# ====================================================================

INF = float("inf")


# --------------------------- grid utilities ---------------------------
def neighbors(cell, size):
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < size and 0 <= nc < size:
            yield (nr, nc)


def bfs_reachable(size, start, goal, obstacles):
    queue, seen = deque([start]), {start}
    while queue:
        cur = queue.popleft()
        if cur == goal:
            return True
        for n in neighbors(cur, size):
            if n not in obstacles and n not in seen:
                seen.add(n)
                queue.append(n)
    return False


def generate_obstacles(size, n, start, goal, rng):
    """n random obstacles (never on start/goal) such that a path still exists."""
    cells = [(r, c) for r in range(size) for c in range(size) if (r, c) not in (start, goal)]
    if n > len(cells):
        raise ValueError("Too many obstacles for this grid.")
    for _ in range(10000):
        obstacles = set(rng.sample(cells, n))
        if bfs_reachable(size, start, goal, obstacles):
            return obstacles
    raise RuntimeError("Could not generate a solvable map.")


# ------------------------------- A* -----------------------------------
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(size, start, goal, obstacles):
    """Returns (path or None, frames). frames = one snapshot per expansion."""
    g = {start: 0}
    parent = {start: None}
    closed = set()
    open_heap = [(heuristic(start, goal), heuristic(start, goal), start)]  # (f, h, cell)
    frames = []

    while open_heap:
        f, _, cur = heapq.heappop(open_heap)
        if cur in closed:                       # stale duplicate entry
            continue
        closed.add(cur)

        frames.append(dict(cur=cur, closed=set(closed),
                           open={s for s in g if s not in closed},
                           g=dict(g), path=None))

        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            frames[-1]["path"] = path
            return path, frames

        for n in neighbors(cur, size):
            if n in obstacles or n in closed:
                continue
            new_g = g[cur] + 1
            if new_g < g.get(n, INF):           # found a cheaper way to n
                g[n] = new_g
                parent[n] = cur
                h = heuristic(n, goal)
                heapq.heappush(open_heap, (new_g + h, h, n))
    return None, frames


# ---------------------------- visualisation ---------------------------
def draw(ax, fr, obstacles, step, total):
    ax.clear()
    N = GRID_SIZE
    # cell text/marker sizes shrink automatically as the grid grows so
    # nothing overlaps at 50x50 the way it would with 10x10 sizing
    scale = max(0.35, min(1.0, 10 / N))
    for r in range(N):
        for c in range(N):
            cell = (r, c)
            if cell in obstacles:
                color = "black"
            elif cell == fr["cur"] and fr["path"] is None:
                color = "#ff9f9f"               # node being expanded right now
            elif cell in fr["closed"]:
                color = "#f0e68c"
            elif cell in fr["open"]:
                color = "#bde0fe"
            else:
                color = "white"
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, facecolor=color,
                                   edgecolor="gray", lw=.8 * scale))
            if SHOW_VALUES and cell in fr["g"] and cell not in obstacles:
                gv = fr["g"][cell]
                hv = heuristic(cell, GOAL)
                fv = gv + hv
                bbox = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.4)
                fs = 8.5 * scale
                ax.text(c, r - .28, f"f={fv}", ha="center", va="center", fontsize=fs, color="dimgray", weight="bold", zorder=6, bbox=bbox)
                ax.text(c, r, f"g={gv}", ha="center", va="center", fontsize=fs, color="gray", weight="bold", zorder=6, bbox=bbox)
                ax.text(c, r + .28, f"h={hv}", ha="center", va="center", fontsize=fs, color="steelblue", weight="bold", zorder=6, bbox=bbox)
    ax.text(START[1], START[0] - .3, "S", ha="center", va="center", fontsize=max(8, 14 * scale),
            weight="bold", color="green", zorder=7)
    ax.text(GOAL[1], GOAL[0] - .3, "G", ha="center", va="center", fontsize=max(8, 14 * scale),
            weight="bold", color="darkred", zorder=7)

    if fr["path"]:
        ax.plot([c for r, c in fr["path"]], [r for r, c in fr["path"]],
                color="green", lw=max(1.5, 4 * scale), zorder=3, alpha=0.55)
        note = f"PATH FOUND - length {len(fr['path']) - 1}, nodes expanded {len(fr['closed'])}"
    else:
        note = f"Expanding {fr['cur']}  (open: {len(fr['open'])}, closed: {len(fr['closed'])})"

    ax.set_xlim(-.5, N - .5)
    ax.set_ylim(N - .5, -.5)                    # row 0 on top
    ax.set_aspect("equal")
    tick_step = max(1, N // 20)                 # thin out tick labels on big grids
    ax.set_xticks(range(0, N, tick_step))
    ax.set_yticks(range(0, N, tick_step))
    ax.set_title(f"A*  ({N}x{N})   |   expansion {step}/{total}\n{note}", fontsize=10)
    ax.legend(handles=[
        Patch(facecolor="black", label="obstacle"),
        Patch(facecolor="#bde0fe", label="open"),
        Patch(facecolor="#f0e68c", label="closed"),
        Patch(facecolor="#ff9f9f", label="expanding"),
        Line2D([0], [0], color="green", lw=4, label="path"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5, fontsize=8, frameon=False)


def main():
    rng = random.Random(SEED)
    obstacles = generate_obstacles(GRID_SIZE, NUM_OBSTACLES, START, GOAL, rng)
    path, frames = astar(GRID_SIZE, START, GOAL, obstacles)
    if path is None:
        print("No path exists.")
        return

    fig_size = max(8, GRID_SIZE * 0.16)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size + 0.5))
    fig.subplots_adjust(bottom=0.14)
    plt.ion()
    for i, fr in enumerate(frames, 1):
        if not plt.fignum_exists(fig.number):   # window closed by the user
            return
        draw(ax, fr, obstacles, i, len(frames))
        fig.canvas.draw_idle()
        plt.pause(DELAY)
    plt.ioff()
    plt.show()                                  # keep the final picture open


if __name__ == "__main__":
    main()