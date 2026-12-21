"""Compass-first maze shortest-path solver.

Reads every maze from the single file in the input directory and writes one
answer per maze: the number of moves on a shortest S->E path, or -1.

Strategy, chosen per maze by wall density:

* No walls at all: the answer is the Manhattan distance, immediately.
* Sparse walls (open grids, pillar lattices, room grids): A* guided by the
  Manhattan distance to E, ties broken toward the deeper cell so the search
  runs almost straight at the exit instead of flooding a diamond. If A*
  expands too many cells -- the maze is deceptive, e.g. a wall line with one
  far gap, or no path at all -- it gives up and the fallback below runs.
* Dense walls (perfect and looped mazes, serpentines, random rubble):
  bidirectional breadth-first search, one whole level at a time, always
  expanding the smaller frontier, over a flat byte grid whose rows keep
  their newline as a built-in wall column. A signed distance list records
  both searches (positive from S, negative from E), so when the frontiers
  touch, the exact total length is known.

Both searches share the padded flat grid: a wall row above and below stops
vertical moves wrapping through negative indexing, and each row's newline
stops sideways moves wrapping to the next row.
"""

import heapq
import os


def astar(grid, stride, start, goal, cap):
    """A* from start to goal; return the distance, -1, or None if capped."""
    grow, gcol = divmod(goal, stride)
    srow, scol = divmod(start, stride)
    dist = {start: 0}
    heap = [(abs(srow - grow) + abs(scol - gcol), 0, start)]
    push = heapq.heappush
    pop = heapq.heappop
    get = dist.get
    expanded = 0
    while heap:
        _, neg_g, cell = pop(heap)
        g = -neg_g
        if get(cell, -1) != g:
            continue
        if cell == goal:
            return g
        expanded += 1
        if expanded > cap:
            return None
        row, col = divmod(cell, stride)
        ng = g + 1
        nb = cell - 1
        if grid[nb] != 35 and grid[nb] != 10 and get(nb, 1 << 30) > ng:
            dist[nb] = ng
            push(heap, (ng + abs(row - grow) + abs(col - 1 - gcol), -ng, nb))
        nb = cell + 1
        if grid[nb] != 35 and grid[nb] != 10 and get(nb, 1 << 30) > ng:
            dist[nb] = ng
            push(heap, (ng + abs(row - grow) + abs(col + 1 - gcol), -ng, nb))
        nb = cell - stride
        if grid[nb] != 35 and grid[nb] != 10 and get(nb, 1 << 30) > ng:
            dist[nb] = ng
            push(heap, (ng + abs(row - 1 - grow) + abs(col - gcol), -ng, nb))
        nb = cell + stride
        if grid[nb] != 35 and grid[nb] != 10 and get(nb, 1 << 30) > ng:
            dist[nb] = ng
            push(heap, (ng + abs(row + 1 - grow) + abs(col - gcol), -ng, nb))
    return -1


def bidirectional(grid, stride, start, goal):
    """Bidirectional level BFS; return the exact shortest distance or -1."""
    dist = [0] * len(grid)
    dist[start] = 1
    dist[goal] = -1
    front_a = [start]
    front_b = [goal]
    depth_a = 0
    depth_b = 0
    best = -1
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            depth_a += 1
            nd = depth_a + 1
            nxt = []
            append = nxt.append
            for cell in front_a:
                nb = cell - 1
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d < 0:
                    total = depth_a - d - 1
                    if best < 0 or total < best:
                        best = total
                nb = cell + 1
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d < 0:
                    total = depth_a - d - 1
                    if best < 0 or total < best:
                        best = total
                nb = cell - stride
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d < 0:
                    total = depth_a - d - 1
                    if best < 0 or total < best:
                        best = total
                nb = cell + stride
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d < 0:
                    total = depth_a - d - 1
                    if best < 0 or total < best:
                        best = total
            front_a = nxt
        else:
            depth_b += 1
            nd = -depth_b - 1
            nxt = []
            append = nxt.append
            for cell in front_b:
                nb = cell - 1
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d > 0:
                    total = depth_b + d - 1
                    if best < 0 or total < best:
                        best = total
                nb = cell + 1
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d > 0:
                    total = depth_b + d - 1
                    if best < 0 or total < best:
                        best = total
                nb = cell - stride
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d > 0:
                    total = depth_b + d - 1
                    if best < 0 or total < best:
                        best = total
                nb = cell + stride
                d = dist[nb]
                if d == 0:
                    if grid[nb] != 35 and grid[nb] != 10:
                        dist[nb] = nd
                        append(nb)
                elif d > 0:
                    total = depth_b + d - 1
                    if best < 0 or total < best:
                        best = total
            front_b = nxt
        # Any later meeting is at least depth_a + depth_b + 1 long.
        if best >= 0 and depth_a + depth_b + 1 >= best:
            return best
    return best


def solve_maze(maze):
    """Return the shortest S->E move count for one maze's raw bytes."""
    nl = maze.find(b"\n")
    cols = len(maze) if nl < 0 else nl
    stride = cols + 1
    start = maze.find(b"S")
    goal = maze.find(b"E")
    walls = maze.count(b"#")

    if walls == 0:
        # Open rectangle: a monotone path always exists.
        srow, scol = divmod(start, stride)
        grow, gcol = divmod(goal, stride)
        return abs(srow - grow) + abs(scol - gcol)

    pad = b"#" * cols + b"\n"
    grid = bytearray(pad + maze + b"\n" + pad)
    start += stride
    goal += stride

    cells = len(maze) - maze.count(b"\n")
    if walls * 100 <= cells * 28:
        # Sparse: try the compass first, with a cap so a deceptive maze
        # (wall line, sealed exit) falls back before wasting much time.
        cap = cells // 4
        if cap < 20000:
            cap = 20000
        answer = astar(grid, stride, start, goal, cap)
        if answer is not None:
            return answer
    return bidirectional(grid, stride, start, goal)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = []
    for maze in data.rstrip(b"\n").split(b"\n\n"):
        if maze:
            answers.append(str(solve_maze(maze)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name.rsplit(".", 1)[0] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
