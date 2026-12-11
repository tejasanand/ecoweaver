"""Layered left-to-right layout for CAMO graphs (no external deps).

Sugiyama-style, kept small:
  1. reverse DFS back edges so feedback loops still layer;
  2. assign columns by longest path from the sources;
  3. split links spanning several columns with dummy nodes so they route
     around intermediate boxes instead of through them;
  4. order each column by barycenter sweeps to reduce crossings;
  5. stack columns and centre them vertically.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

NODE_W = 190
LINE_H = 15
NODE_PAD = 12
COL_GAP = 120
ROW_GAP = 34
DUMMY_H = 10
WRAP = 26

Point = tuple[float, float]


@dataclass
class Box:
    id: str
    lines: list[str]
    layer: int = 0
    x: float = 0.0
    y: float = 0.0
    w: float = NODE_W
    h: float = 0.0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class Layout:
    boxes: dict[str, Box]
    width: float
    height: float
    # per input link index: intermediate points (in source -> target order)
    # for links spanning more than one column; empty otherwise
    waypoints: list[list[Point]] = field(default_factory=list)


def wrap(label: str) -> list[str]:
    return textwrap.wrap(label, WRAP) or [""]


def _back_edges(ids: list[str], links: list[tuple[str, str]]) -> set[tuple[str, str]]:
    adj: dict[str, list[str]] = {i: [] for i in ids}
    for a, b in links:
        if a != b:
            adj[a].append(b)
    state: dict[str, int] = {}  # 1 = on stack, 2 = done
    back: set[tuple[str, str]] = set()
    for root in ids:
        if root in state:
            continue
        state[root] = 1
        stack = [(root, iter(adj[root]))]
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[node] = 2
                stack.pop()
            elif state.get(nxt) == 1:
                back.add((node, nxt))
            elif nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(adj[nxt])))
    return back


def layout(labels: dict[str, str], links: list[tuple[str, str]]) -> Layout:
    """Lay out nodes (id -> label) connected by directed links (id, id)."""
    ids = list(labels)
    if not ids:
        return Layout(boxes={}, width=0, height=0, waypoints=[[] for _ in links])

    valid = [(a, b) if a in labels and b in labels else None for a, b in links]
    back = _back_edges(ids, [l for l in valid if l])
    # oriented link per input index: (u, v, reversed?)
    oriented: list[tuple[str, str, bool] | None] = []
    for l in valid:
        if l is None or l[0] == l[1]:
            oriented.append(None)
        elif l in back:
            oriented.append((l[1], l[0], True))
        else:
            oriented.append((l[0], l[1], False))

    preds: dict[str, list[str]] = {i: [] for i in ids}
    succs: dict[str, list[str]] = {i: [] for i in ids}
    for o in oriented:
        if o:
            succs[o[0]].append(o[1])
            preds[o[1]].append(o[0])

    # longest-path layering (Kahn order)
    layer = {i: 0 for i in ids}
    indeg = {i: len(preds[i]) for i in ids}
    queue = [i for i in ids if indeg[i] == 0]
    while queue:
        n = queue.pop(0)
        for m in succs[n]:
            layer[m] = max(layer[m], layer[n] + 1)
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)

    # dummy chains for long links
    chains: list[list[str]] = [[] for _ in links]
    for idx, o in enumerate(oriented):
        if not o:
            continue
        u, v, _ = o
        if layer[v] - layer[u] <= 1:
            continue
        prev = u
        succs[u].remove(v)
        preds[v].remove(u)
        for li in range(layer[u] + 1, layer[v]):
            d = f"\0dummy{idx}:{li}"
            layer[d] = li
            preds[d], succs[d] = [prev], []
            succs[prev].append(d)
            chains[idx].append(d)
            prev = d
        succs[prev].append(v)
        preds[v].append(prev)

    all_ids = list(layer)
    n_layers = max(layer.values()) + 1
    columns: list[list[str]] = [[] for _ in range(n_layers)]
    for i in all_ids:
        columns[layer[i]].append(i)

    def pos_map() -> dict[str, int]:
        return {n: k for col in columns for k, n in enumerate(col)}

    for sweep in range(6):
        down = sweep % 2 == 0
        nbrs = preds if down else succs
        pos = pos_map()
        for li in range(1, n_layers) if down else range(n_layers - 2, -1, -1):

            def bary(n: str) -> float:
                ps = [pos[p] for p in nbrs[n]]
                return sum(ps) / len(ps) if ps else pos[n]

            columns[li].sort(key=bary)
            pos = pos_map()

    boxes: dict[str, Box] = {}
    col_heights = []
    for li, col in enumerate(columns):
        y = 0.0
        for n in col:
            if n in labels:
                lines = wrap(labels[n])
                b = Box(id=n, lines=lines, layer=li, h=NODE_PAD * 2 + LINE_H * len(lines))
            else:
                b = Box(id=n, lines=[], layer=li, h=DUMMY_H)
            b.x, b.y = li * (NODE_W + COL_GAP), y
            y += b.h + ROW_GAP
            boxes[n] = b
        col_heights.append(y - ROW_GAP)

    height = max(col_heights)
    for li, col in enumerate(columns):
        offset = (height - col_heights[li]) / 2
        for n in col:
            boxes[n].y += offset

    waypoints: list[list[Point]] = []
    for idx, chain in enumerate(chains):
        pts = [(boxes[d].cx, boxes[d].cy) for d in chain]
        o = oriented[idx]
        waypoints.append(pts[::-1] if o and o[2] else pts)

    real = {i: b for i, b in boxes.items() if i in labels}
    width = n_layers * NODE_W + (n_layers - 1) * COL_GAP
    return Layout(boxes=real, width=width, height=height, waypoints=waypoints)
