"""
Intelligent Systems - Lab task
D* Lite on a COLS x ROWS grid (set below) with 25-30% random obstacles.

Assumptions (same as in class)
  * a cell is written (column, row); START = (0,0), GOAL = (9,9)
  * moves: up, down, left, right only (no diagonals)
  * every move costs 1, turning costs 0
  * an obstacle makes the move cost infinity (c = inf)
  * h(n) = Manhattan distance (admissible: never overestimates)

What you can study in the output
  * Queue      -> the priority queue (inconsistent cells)
  * g(n)       -> cost-to-goal estimate of each cell
  * h(n)       -> heuristic value of each cell (Manhattan distance to the robot)
  * rhs(n)     -> called hrs(n) in the class notes
  * f(n)       -> g(n) + h(n), shown for reference alongside rhs(n)
  * shortest path and its cost

How to run
  VS Code : python dstar_lite_lab.py
  Colab   : paste the whole file in one cell and run it
"""

import os
import random
from collections import deque

# ---------------------------------------------------------------------------
# Settings you can change
# ---------------------------------------------------------------------------
COLS, ROWS = 20, 20
START = (0, 0)
GOAL = (COLS - 1, ROWS - 1)
OBSTACLE_MIN, OBSTACLE_MAX = 0.25, 0.30   # 28% to 30% of all cells (changed)
SEED = 21            # changed -> a different obstacle layout than before
TRACE_STEPS = 6
NEW_OBSTACLES = 1
PLOT = True
SELF_TEST = False

INF = float("inf")

try:
    OUT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    OUT_DIR = "."


# ---------------------------------------------------------------------------
# Grid  (UNCHANGED - calculations)
# ---------------------------------------------------------------------------
class Grid:
    def __init__(self, cols, rows, obstacles):
        self.cols, self.rows = cols, rows
        self.obstacles = set(obstacles)

    def in_bounds(self, c):
        return 0 <= c[0] < self.cols and 0 <= c[1] < self.rows

    def neighbors(self, c):
        x, y = c
        cand = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]
        return [n for n in cand if self.in_bounds(n)]

    def cost(self, a, b):
        if a in self.obstacles or b in self.obstacles:
            return INF
        return 1

    @staticmethod
    def h(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs_distance(grid, src, dst):
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            return dist[u]
        for v in grid.neighbors(u):
            if grid.cost(u, v) < INF and v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return INF


def make_random_map(seed):
    s = 0 if seed is None else seed
    all_cells = [(x, y) for x in range(COLS) for y in range(ROWS)
                 if (x, y) not in (START, GOAL)]
    while True:
        rng = random.Random(s if seed is not None else random.random())
        total = COLS * ROWS
        k = rng.randint(round(OBSTACLE_MIN * total), round(OBSTACLE_MAX * total))
        grid = Grid(COLS, ROWS, rng.sample(all_cells, k))
        if bfs_distance(grid, START, GOAL) < INF:
            return grid, s
        s += 1


# ---------------------------------------------------------------------------
# Priority queue  (UNCHANGED - calculations)
# ---------------------------------------------------------------------------
class PriorityQueue:
    def __init__(self):
        self.items = {}

    def push(self, cell, key):
        self.items[cell] = key

    def remove(self, cell):
        self.items.pop(cell, None)

    def __len__(self):
        return len(self.items)

    def top(self):
        return min(self.items.items(), key=lambda kv: (kv[1], kv[0]))

    def pop(self):
        cell, key = self.top()
        del self.items[cell]
        return cell, key

    def snapshot(self, n=6):
        ordered = sorted(self.items.items(), key=lambda kv: (kv[1], kv[0]))
        text = " | ".join(f"{c} key={k}" for c, k in ordered[:n])
        if len(ordered) > n:
            text += f" | ... (+{len(ordered) - n} more)"
        return text or "(empty)"


def fmt(v):
    return "inf" if v == INF else str(v)


# ---------------------------------------------------------------------------
# D* Lite  (UNCHANGED - calculations)
#   g(n)   = current estimate of the cost from n to the goal
#   rhs(n) = one-step look-ahead = min over neighbours ( c(n,nb) + g(nb) )
#   key(n) = ( min(g,rhs) + h(n, start) + km , min(g,rhs) )
# ---------------------------------------------------------------------------
class DStarLite:
    def __init__(self, grid, start, goal):
        self.grid, self.start, self.goal = grid, start, goal
        self.last = start
        self.km = 0
        self.g, self.rhs = {}, {}
        self.U = PriorityQueue()
        self.pops = 0
        self.rhs[goal] = 0
        self.U.push(goal, self.key(goal))

    def G(self, c):
        return self.g.get(c, INF)

    def RHS(self, c):
        return self.rhs.get(c, INF)

    def key(self, c):
        m = min(self.G(c), self.RHS(c))
        return (m + self.grid.h(c, self.start) + self.km, m)

    def update_vertex(self, u):
        if u != self.goal:
            self.rhs[u] = min((self.grid.cost(u, v) + self.G(v)
                               for v in self.grid.neighbors(u)), default=INF)
        self.U.remove(u)
        if self.G(u) != self.RHS(u):
            self.U.push(u, self.key(u))

    def compute_shortest_path(self, trace_steps=0):
        pops_now = 0
        while len(self.U) > 0 and (self.U.top()[1] < self.key(self.start)
                                   or self.RHS(self.start) != self.G(self.start)):
            u, k_old = self.U.pop()
            pops_now += 1
            self.pops += 1
            tracing = pops_now <= trace_steps
            k_new = self.key(u)
            if tracing:
                _trace_pop(pops_now, u, k_old, self.G(u), self.RHS(u))
            if k_old < k_new:
                self.U.push(u, k_new)
                if tracing:
                    _trace_requeue(k_new)
            elif self.G(u) > self.RHS(u):
                self.g[u] = self.RHS(u)
                if tracing:
                    _trace_overconsistent(self.g[u])
                for s in self.grid.neighbors(u):
                    self.update_vertex(s)
            else:
                self.g[u] = INF
                if tracing:
                    _trace_underconsistent()
                for s in self.grid.neighbors(u) + [u]:
                    self.update_vertex(s)
            if tracing:
                _trace_queue(self.U.snapshot())
        return pops_now

    def path(self):
        if self.G(self.start) == INF:
            return []
        p, n = [self.start], self.start
        while n != self.goal:
            n = min(self.grid.neighbors(n),
                    key=lambda v: self.grid.cost(n, v) + self.G(v))
            p.append(n)
        return p

    def map_changed(self, changed_cells):
        self.km += self.grid.h(self.last, self.start)
        self.last = self.start
        for c in changed_cells:
            self.update_vertex(c)
            for nb in self.grid.neighbors(c):
                self.update_vertex(nb)


# ---------------------------------------------------------------------------
# ============================  DISPLAY LAYER  =============================
# Everything below this line is presentation only - it never touches g(n),
# rhs(n), h(n), f(n), costs, the queue, or the path. Restyled from scratch:
# ANSI colour + box-drawing console panels instead of plain tables, and a
# dark heat-map style matplotlib figure instead of the old bordered grid.
# ---------------------------------------------------------------------------

# ---- ANSI colour helpers ---------------------------------------------------
class Ink:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    BLUE = "\033[34m"
    GREY = "\033[90m"
    WHITE = "\033[97m"


def _c(text, colour):
    return f"{colour}{text}{Ink.RESET}"


def banner(text):
    width = max(60, len(text) + 8)
    line = "═" * width
    pad = (width - len(text)) // 2
    print()
    print(_c(f"╔{line}╗", Ink.CYAN))
    print(_c("║", Ink.CYAN) + " " * pad + _c(text, Ink.BOLD + Ink.WHITE)
          + " " * (width - pad - len(text)) + _c("║", Ink.CYAN))
    print(_c(f"╚{line}╝", Ink.CYAN))


def subhead(text):
    print(_c(f"\n▸ {text}", Ink.MAGENTA + Ink.BOLD))
    print(_c("  " + "─" * (len(text) + 2), Ink.GREY))


# ---- trace-line renderers (used inside compute_shortest_path) -------------
def _trace_pop(step, cell, key, g, rhs):
    print(_c(f"    [{step:02d}]", Ink.YELLOW) +
          f" visiting {_c(cell, Ink.WHITE)}  "
          f"key={key}  g={_c(fmt(g), Ink.CYAN)}  rhs={_c(fmt(rhs), Ink.GREEN)}")


def _trace_requeue(new_key):
    print(_c(f"           ↺ stale key, re-inserted as {new_key}", Ink.GREY))


def _trace_overconsistent(new_g):
    print(_c(f"           ✓ over-consistent → g set to {new_g}, "
              f"neighbours refreshed", Ink.GREEN))


def _trace_underconsistent():
    print(_c("           ✗ under-consistent → g set to inf, "
              "cell + neighbours refreshed", Ink.RED))


def _trace_queue(snapshot):
    print(_c("           queue » ", Ink.GREY) + snapshot)


# ---- grid rendering (console) ----------------------------------------------
def render_map(grid, path=(), robot=None, title=""):
    on_path = set(path)
    if title:
        subhead(title)
    header = "      " + "".join(f"{x:^4}" for x in range(grid.cols))
    print(_c(header, Ink.GREY))
    print(_c("     ┌" + "───┬" * (grid.cols - 1) + "───┐", Ink.GREY))
    for y in range(grid.rows):
        cells = []
        for x in range(grid.cols):
            c = (x, y)
            if c == robot:
                cells.append(_c(" ● ", Ink.BLUE + Ink.BOLD))
            elif c == START:
                cells.append(_c(" ▶ ", Ink.RED + Ink.BOLD))
            elif c == GOAL:
                cells.append(_c(" ★ ", Ink.GREEN + Ink.BOLD))
            elif c in grid.obstacles:
                cells.append(_c("███", Ink.DIM))
            elif c in on_path:
                cells.append(_c(" ◆ ", Ink.YELLOW))
            else:
                cells.append(_c(" · ", Ink.GREY))
        print(_c(f"  {y:>2} │", Ink.GREY) + _c("│", Ink.GREY).join(cells)
              + _c("│", Ink.GREY))
        if y != grid.rows - 1:
            print(_c("     ├" + "───┼" * (grid.cols - 1) + "───┤", Ink.GREY))
    print(_c("     └" + "───┴" * (grid.cols - 1) + "───┘", Ink.GREY))
    legend = (f"{_c('▶', Ink.RED)} start   {_c('★', Ink.GREEN)} goal   "
              f"{_c('███', Ink.DIM)} obstacle   {_c('◆', Ink.YELLOW)} path   "
              f"{_c('●', Ink.BLUE)} robot")
    print("     " + legend)


def render_table(grid, title, value_of, colour=Ink.CYAN):
    subhead(title)
    header = "      " + "".join(f"{x:^6}" for x in range(grid.cols))
    print(_c(header, Ink.GREY))
    for y in range(grid.rows):
        row = []
        for x in range(grid.cols):
            c = (x, y)
            if c in grid.obstacles:
                row.append(_c("  ▓▓  ", Ink.DIM))
            else:
                v = value_of(c)
                text = "  ∞  " if v == INF else f"{v:^5}"
                row.append(_c(f" {text} ", colour))
        print(_c(f"  {y:>2} ", Ink.GREY) + "".join(row))


def report_line(label, value, colour=Ink.WHITE):
    print(f"    {_c(label + ':', Ink.GREY):<28} {_c(value, colour)}")


# ---- plot rendering (matplotlib) -------------------------------------------
def plot_grid(grid, values, path, title, filename, robot=None,
              top_values=None, top_label="", top_tag="",
              extra_values=None, extra_label="", extra_tag="",
              mid_values=None, mid_label="", mid_tag="",
              bottom_label="", bottom_tag=""):
    """Dark-themed heat-map style figure: g(n) drives a colour wash over
    every reachable cell, the route is drawn as a connected line with
    markers (not a solid colour fill), and start/goal/robot use distinct
    marker glyphs instead of coloured borders. Same four numeric layers as
    before (rhs / f / h / g) are still annotated per cell, just restyled.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print("(matplotlib not installed - skipping picture)")
        return

    plt.style.use("dark_background")
    fig_size = max(14, max(grid.cols, grid.rows) * 0.9)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    cell_inch = fig_size / max(grid.cols, grid.rows)
    scale = max(0.4, min(1.0, cell_inch / 1.4))  # shrink text/markers on bigger grids

    BG = "#0d1117"
    OBSTACLE_COLOR = "#1f2430"
    GRID_LINE = "#30363d"
    ROUTE_COLOR = "#ffb454"
    START_COLOR = "#ff5d62"
    GOAL_COLOR = "#7ee787"
    ROBOT_COLOR = "#79c0ff"
    heat_cmap = LinearSegmentedColormap.from_list(
        "gvals", ["#0d1117", "#123c5e", "#1f6f8b", "#2fa39a", "#7ee787"])

    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    finite_vals = [v for v in values.values() if v != INF]
    vmax = max(finite_vals) if finite_vals else 1
    vmax = max(vmax, 1)

    # background heat wash, cell by cell
    for x in range(grid.cols):
        for y in range(grid.rows):
            c = (x, y)
            if c in grid.obstacles:
                face = OBSTACLE_COLOR
            elif c in values and values[c] != INF:
                face = heat_cmap(values[c] / vmax)
            else:
                face = BG
            ax.add_patch(mpatches.Rectangle((x, y), 1, 1, facecolor=face,
                                             edgecolor=GRID_LINE, linewidth=0.8))

    # numeric layers stacked inside each open cell
    row_specs = [
        (top_tag, top_values),
        (extra_tag, extra_values),
        (mid_tag, mid_values),
    ]
    row_specs = [(t, v) for t, v in row_specs if v is not None]
    for x in range(grid.cols):
        for y in range(grid.rows):
            c = (x, y)
            if c in grid.obstacles:
                continue
            lines = []
            for tag, vdict in row_specs:
                if c in vdict and vdict[c] != INF:
                    prefix = f"{tag}=" if tag else ""
                    lines.append(f"{prefix}{vdict[c]}")
            if c in values and values[c] != INF:
                prefix = f"{bottom_tag}=" if bottom_tag else ""
                lines.append(f"{prefix}{values[c]}")
            if not lines:
                continue
            fs = {1: 9, 2: 8, 3: 7, 4: 6.5}.get(len(lines), 6) * scale
            ax.text(x + .5, y + .5, "\n".join(lines), ha="center", va="center",
                     fontsize=fs, color="#e6edf3", zorder=10, linespacing=1.4,
                     bbox=dict(facecolor=BG, edgecolor="none", alpha=0.55, pad=1.2 * scale))

    # route as a connected line + dots, not a filled colour - sits behind the text
    if path and len(path) > 1:
        xs = [p[0] + 0.5 for p in path]
        ys = [p[1] + 0.5 for p in path]
        ax.plot(xs, ys, color=ROUTE_COLOR, linewidth=max(1.2, 3 * scale), zorder=3, alpha=0.9)
        ax.scatter(xs, ys, color=ROUTE_COLOR, s=max(10, 40 * scale), zorder=3, edgecolor=BG)

    # distinct glyphs for start / goal - also behind the text
    def glyph(cell, marker, color, label, size=420):
        ax.scatter([cell[0] + .5], [cell[1] + .5], marker=marker, s=max(80, size * scale),
                    color=color, edgecolor=BG, linewidth=1.5, zorder=4, label=label)

    glyph(START, "^", START_COLOR, "start")
    glyph(GOAL, "*", GOAL_COLOR, "goal", size=520)

    labels = [f"{bottom_tag} = {values and bottom_label}" if bottom_label else "",
              f"{extra_tag} = {extra_label}" if extra_label else "",
              f"{mid_tag} = {mid_label}" if mid_label else "",
              f"{top_tag} = {top_label}" if top_label else ""]
    caption = "    ".join(x for x in labels if x)
    if caption:
        ax.text(.01, -.045, caption, transform=ax.transAxes, fontsize=11,
                 color="#8b949e")

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3,
               frameon=False, labelcolor="#e6edf3", fontsize=11)

    ax.set_xlim(0, grid.cols)
    ax.set_ylim(grid.rows, 0)
    ax.set_xticks([i + .5 for i in range(grid.cols)])
    ax.set_xticklabels(range(grid.cols), color="#8b949e")
    ax.set_yticks([i + .5 for i in range(grid.rows)])
    ax.set_yticklabels(range(grid.rows), color="#8b949e")
    ax.set_aspect("equal")
    ax.set_title(title, color="#e6edf3", fontsize=14, pad=14)
    for spine in ax.spines.values():
        spine.set_color(GRID_LINE)

    full = os.path.join(OUT_DIR, filename)
    fig.savefig(full, dpi=150, bbox_inches="tight", facecolor=BG)
    print(_c(f"    (figure saved → {full})", Ink.GREY))


def show_plots():
    try:
        import matplotlib.pyplot as plt
        plt.show()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Self test (optional, unchanged logic - console lines lightly restyled)
# ---------------------------------------------------------------------------
def run_self_test(n_maps=200):
    bad = 0
    for s in range(n_maps):
        grid, _ = make_random_map(s)
        best = bfs_distance(grid, START, GOAL)
        d = DStarLite(grid, START, GOAL)
        d.compute_shortest_path()
        if d.G(START) != best:
            bad += 1
            print(_c(f"mismatch on seed {s}: got {d.G(START)}, expected {best}", Ink.RED))
    verdict = "ALL CORRECT" if bad == 0 else f"{bad} WRONG"
    colour = Ink.GREEN if bad == 0 else Ink.RED
    print(_c(f"self test on {n_maps} maps: {verdict}", colour + Ink.BOLD))


# ---------------------------------------------------------------------------
# Main experiment (same calculations, restyled narration)
# ---------------------------------------------------------------------------
def main():
    if SELF_TEST:
        run_self_test()
        return

    grid, used_seed = make_random_map(SEED)
    n_obs = len(grid.obstacles)

    banner(f"D* LITE LAB — {COLS}×{ROWS} GRID SEARCH")
    report_line("seed", str(used_seed))
    report_line("obstacles", f"{n_obs}/{COLS * ROWS}  ({100 * n_obs / (COLS * ROWS):.0f}%)")
    report_line("start → goal", f"{START} → {GOAL}")

    render_map(grid, title="the map")
    render_table(grid, "h(n) — Manhattan distance to start (backward search)",
                 lambda c: grid.h(c, START), colour=Ink.CYAN)

    banner("PART 1 · FIRST PLAN  (goal → start)")
    d = DStarLite(grid, START, GOAL)
    print(_c("  every cell starts at g = rhs = inf except rhs(goal) = 0,", Ink.GREY))
    print(_c("  so the goal is the only inconsistent cell in the queue.", Ink.GREY))
    print(_c("  queue » ", Ink.GREY) + d.U.snapshot())
    first_pops = d.compute_shortest_path(trace_steps=TRACE_STEPS)
    render_table(grid, "g(n) — cost from n to the goal", lambda c: d.G(c), colour=Ink.GREEN)
    render_table(grid, "rhs(n) — one-step lookahead (hrs in class notes)",
                 lambda c: d.RHS(c), colour=Ink.MAGENTA)
    p1 = d.path()
    first_cost = d.G(START)
    render_map(grid, path=p1, title="shortest path found")
    print(_c("    path » ", Ink.GREY) + " → ".join(map(str, p1)))
    report_line("cost", str(first_cost), Ink.GREEN)
    report_line("cells processed", str(first_pops), Ink.YELLOW)

    banner("PART 2 · THE MAP CHANGES MID-WALK")
    move = max(1, len(p1) // 3)
    d.start = p1[move]
    robot = d.start
    new_obs = []
    for c in p1[move + 1:-1]:
        if len(new_obs) == NEW_OBSTACLES:
            break
        grid.obstacles.add(c)
        if bfs_distance(grid, robot, GOAL) < INF:
            new_obs.append(c)
        else:
            grid.obstacles.discard(c)
    report_line("robot position", f"{robot}  (after {move} steps)", Ink.BLUE)
    report_line("new obstacle(s)", str(new_obs), Ink.RED)
    d.map_changed(new_obs)
    report_line("km (accumulated)", str(d.km))
    print(_c("    queue after change » ", Ink.GREY) + d.U.snapshot())
    repair_pops = d.compute_shortest_path(trace_steps=TRACE_STEPS)
    p2 = d.path()
    render_map(grid, path=p2, robot=robot, title="repaired path from the robot")
    print(_c("    path » ", Ink.GREY) + " → ".join(map(str, p2)))
    report_line("cost", str(d.G(robot)), Ink.GREEN)
    report_line("cells processed in repair", str(repair_pops), Ink.YELLOW)
    full_route = p1[:move + 1] + p2[1:]

    banner("SUMMARY")
    print(f"    {'':38}{_c('cost', Ink.GREEN):>15}{_c('cells processed', Ink.YELLOW):>25}")
    print(f"    {'first plan':38}{first_cost:>6}{first_pops:>25}")
    print(f"    {'repair after map change':38}{d.G(robot):>6}{repair_pops:>25}")

    if PLOT:
        touched = set(d.g) | set(d.rhs)
        h_vals = {c: grid.h(c, d.start) for c in touched if c not in grid.obstacles}
        f_vals = {c: gv + h_vals[c] for c, gv in d.g.items() if gv != INF and c in h_vals}
        plot_grid(grid, d.g, full_route,
                  "D* Lite — rhs(n) / f(n) / h(n) / g(n), route after the change",
                  "dstar_lite_result.png", robot=robot,
                  top_values=d.rhs, top_label="rhs(n)", top_tag="rhs",
                  extra_values=f_vals, extra_label="f(n)=g+h", extra_tag="f",
                  mid_values=h_vals, mid_label="h(n)", mid_tag="h",
                  bottom_label="g(n)", bottom_tag="g")
        show_plots()


if __name__ == "__main__":
    main()