"""Render a CAMO CausalGraph as a standalone SVG causal diagram.

Follows the "Causal Diagram" target in causalmosaic/docs/camo-rendering-targets.md:
nodes labelled by Rosetta node rendering and coloured by entity_type; edges
coloured by predicate sign and styled by direction.status; mediators drawn as
an expanded A -> M -> B path alongside the direct arc; moderators attached to
the arc they modify, never as arrows into the object node.
"""

from __future__ import annotations

import textwrap
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from ecolink import camo
from ecolink.render.layout import LINE_H, NODE_PAD, Box, layout

MARGIN = 32
LEGEND_H = 96
MIN_W = 900
EMPTY_BODY_H = 230
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

ENTITY_STYLE: dict[str, tuple[str, str]] = {  # fill, stroke
    "management_intervention": ("#fde7c8", "#c77700"),
    "environmental_variable": ("#d7ecfb", "#1f6fae"),
    "composite_variable": ("#dff3e0", "#2e7d32"),
    "environmental_process": ("#ece1f7", "#6a3fa0"),
    "taxon": ("#fbe0e6", "#ad1457"),
}
UNTYPED_STYLE = ("#eeeeee", "#757575")

SIGN_COLOUR: dict[str, str] = {
    "positive": "#2e7d32",
    "negative": "#c62828",
    "unspecified": "#616161",
    "variable": "#6a3fa0",
    "pathway": "#1f6fae",
    "modifier": "#c77700",
    "temporal": "#00838f",
}
DASH: dict[str, str | None] = {
    "asserted": None,
    "bidirectional": None,
    "uncertain": "7 5",
    "not_addressed": "2 4",
}


def _attr(**kw: Any) -> str:
    return " ".join(f"{k.rstrip('_').replace('_', '-')}={quoteattr(str(v))}" for k, v in kw.items() if v is not None)


def _bezier_mid(p0, p1, p2, p3) -> tuple[float, float]:
    return tuple(0.125 * a + 0.375 * b + 0.375 * c + 0.125 * d for a, b, c, d in zip(p0, p1, p2, p3))  # type: ignore[return-value]


def _route(s: Box, o: Box, bend: float, waypoints: list[tuple[float, float]] | None = None) -> tuple[str, tuple[float, float]]:
    """Path data and label point for an arc from box s to box o.

    Arcs leave and enter boxes horizontally; multi-column arcs pass through the
    layout's dummy waypoints so they go around intermediate boxes.
    """
    def fmt(p):
        return f"{p[0]:.1f},{p[1]:.1f}"

    if s.id == o.id:  # self-loop off the right edge
        x, y = s.x + s.w, s.cy
        pts = ((x, y - 8), (x + 60, y - 40 - bend), (x + 60, y + 40 + bend), (x, y + 8))
        return f"M{fmt(pts[0])} C{fmt(pts[1])} {fmt(pts[2])} {fmt(pts[3])}", _bezier_mid(*pts)

    if s.layer == o.layer:  # same column: bulge out to the right
        x1, x2 = s.x + s.w, o.x + o.w
        reach = 50 + abs(o.cy - s.cy) * 0.15 + abs(bend)
        pts = ((x1, s.cy), (x1 + reach, s.cy), (x2 + reach, o.cy), (x2, o.cy))
        return f"M{fmt(pts[0])} C{fmt(pts[1])} {fmt(pts[2])} {fmt(pts[3])}", _bezier_mid(*pts)

    rightward = o.layer > s.layer
    start = (s.x + s.w, s.cy) if rightward else (s.x, s.cy)
    end = (o.x, o.cy) if rightward else (o.x + o.w, o.cy)
    chain = [start, *(waypoints or []), end]
    d = [f"M{fmt(start)}"]
    segs = []
    for i, (p, q) in enumerate(zip(chain, chain[1:])):
        dx = (q[0] - p[0]) / 2
        b = bend if len(chain) == 2 else 0
        seg = (p, (p[0] + dx, p[1] + b), (q[0] - dx, q[1] + b), q)
        segs.append(seg)
        d.append(f"C{fmt(seg[1])} {fmt(seg[2])} {fmt(seg[3])}")
    return " ".join(d), _bezier_mid(*segs[len(segs) // 2])


def _markers() -> str:
    out = []
    for sign, colour in SIGN_COLOUR.items():
        for kind, path in (("end", "M0,0 L10,5 L0,10 z"), ("start", "M10,0 L0,5 L10,10 z")):
            out.append(
                f'<marker id="arrow-{kind}-{sign}" viewBox="0 0 10 10" refX="{9 if kind == "end" else 1}" refY="5" '
                f'markerWidth="5" markerHeight="5" orient="auto"><path d="{path}" fill="{colour}"/></marker>'
            )
    out.append(
        '<marker id="arrow-end-via" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
        'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#9e9e9e"/></marker>'
    )
    return "<defs>" + "".join(out) + "</defs>"


def _text(x: float, y: float, s: str, size: int = 12, **kw: Any) -> str:
    return f"<text {_attr(x=f'{x:.1f}', y=f'{y:.1f}', font_size=size, **kw)}>{escape(s)}</text>"


def _header(graph: camo.Graph, title: str, width: float) -> tuple[str, float]:
    """Header SVG and its height."""
    doc = graph.get("source_document") or {}
    n_nodes, n_edges = len(graph.get("nodes") or []), len(graph.get("edges") or [])
    lines = textwrap.wrap(title, int((width - 2 * MARGIN) / 9.5)) or [""]
    if len(lines) > 2:
        lines = [lines[0], textwrap.shorten(" ".join(lines[1:]), int((width - 2 * MARGIN) / 9.5))]
    out = [_text(MARGIN, 36 + i * 23, ln, 18, font_weight=600, fill="#212121") for i, ln in enumerate(lines)]
    y = 36 + (len(lines) - 1) * 23 + 24
    authors = doc.get("authors")
    if isinstance(authors, list):
        authors = "; ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    byline = " · ".join(str(x) for x in (authors, doc.get("year"), doc.get("journal")) if x)
    if byline:
        out.append(_text(MARGIN, y, textwrap.shorten(byline, int((width - 2 * MARGIN) / 6.5)), 12, fill="#616161"))
        y += 19
    meta = f"{graph.get('graph_id', '')}   ·   CAMO {graph.get('schema_version', '?')}   ·   {n_nodes} nodes   ·   {n_edges} edges"
    out.append(_text(MARGIN, y, meta, 12, fill="#9e9e9e"))
    y += 16
    out.append(f'<line {_attr(x1=MARGIN, y1=y, x2=width - MARGIN, y2=y, stroke="#e0e0e0")}/>')
    return "".join(out), y + 16


def _legend(y: float) -> str:
    out = [_text(MARGIN, y + 14, "Nodes", 11, font_weight=600, fill="#424242")]
    x = MARGIN + 52
    for etype, (fill, stroke) in ENTITY_STYLE.items():
        out.append(f'<rect {_attr(x=x, y=y + 3, width=14, height=14, rx=3, fill=fill, stroke=stroke)}/>')
        label = etype.replace("_", " ")
        out.append(_text(x + 20, y + 14, label, 11, fill="#424242"))
        x += 30 + len(label) * 6.2
    y2 = y + 26
    out.append(_text(MARGIN, y2 + 14, "Edges", 11, font_weight=600, fill="#424242"))
    x = MARGIN + 52
    for sign in ("positive", "negative", "unspecified"):
        c = SIGN_COLOUR[sign]
        out.append(f'<line {_attr(x1=x, y1=y2 + 10, x2=x + 26, y2=y2 + 10, stroke=c, stroke_width=2, marker_end=f"url(#arrow-end-{sign})")}/>')
        out.append(_text(x + 32, y2 + 14, sign, 11, fill="#424242"))
        x += 46 + len(sign) * 6.2
    y3 = y2 + 26
    out.append(_text(MARGIN, y3 + 14, "Direction", 11, font_weight=600, fill="#424242"))
    x = MARGIN + 70
    for status in ("asserted", "uncertain", "not_addressed"):
        out.append(f'<line {_attr(x1=x, y1=y3 + 10, x2=x + 26, y2=y3 + 10, stroke="#616161", stroke_width=2, stroke_dasharray=DASH[status])}/>')
        label = status.replace("_", " ")
        out.append(_text(x + 32, y3 + 14, label, 11, fill="#424242"))
        x += 46 + len(label) * 6.2
    out.append(_text(x + 10, y3 + 14, "◆ moderator   ⇢ mediated path (grey)", 11, fill="#757575"))
    return "".join(out)


def _empty_body(ox: float, oy: float, w: float) -> str:
    bw, bh = min(520, w), 120
    x, y = ox + (w - bw) / 2, oy + (EMPTY_BODY_H - bh) / 2
    return (
        f'<rect {_attr(x=x, y=y, width=bw, height=bh, rx=10, fill="#fafafa", stroke="#bdbdbd", stroke_dasharray="6 5")}/>'
        + _text(x + bw / 2, y + 52, "No causal claims extracted", 16, text_anchor="middle", font_weight=600, fill="#616161")
        + _text(x + bw / 2, y + 76, "The pipeline produced 0 nodes and 0 edges for this paper.", 12, text_anchor="middle", fill="#9e9e9e")
    )


def render_svg(graph: camo.Graph, title: str | None = None) -> str:
    doc = graph.get("source_document") or {}
    title = title or doc.get("title") or graph.get("graph_id", "CAMO graph")

    nodes: dict[str, dict] = {}
    for n in graph.get("nodes") or []:
        if n.get("id") and n["id"] not in nodes:
            nodes[n["id"]] = n
    edges = [e for e in graph.get("edges") or [] if camo.ref_id(e.get("subject")) in nodes and camo.ref_id(e.get("object")) in nodes]

    # layout links: every edge, plus A->M and M->B for each mediator M
    links: list[tuple[str, str]] = []
    plan = []  # (edge, link index, [(mediator link index, a, b), ...])
    for e in edges:
        s, o = camo.ref_id(e["subject"]), camo.ref_id(e["object"])
        links.append((s, o))
        idx, med = len(links) - 1, []
        for m in (e.get("mediation") or {}).get("mediator_node_ids") or []:
            if m in nodes:
                for a, b in ((s, m), (m, o)):
                    links.append((a, b))
                    med.append((len(links) - 1, a, b))
        plan.append((e, idx, med))

    lay = layout({i: camo.node_label(n) for i, n in nodes.items()}, links)
    right_room = 90 if edges else 0  # same-column and self-loop arcs bulge right
    body_w = max(lay.width + right_room, MIN_W - 2 * MARGIN)
    body_h = lay.height + (24 if edges else 0) if nodes else EMPTY_BODY_H
    width = body_w + 2 * MARGIN
    header_svg, header_h = _header(graph, title, width)
    height = header_h + body_h + LEGEND_H + MARGIN
    ox, oy = MARGIN + (body_w - lay.width - right_room) / 2, header_h + 8

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" {_attr(width=f"{width:.0f}", height=f"{height:.0f}", viewBox=f"0 0 {width:.0f} {height:.0f}", font_family=FONT)}>',
        _markers(),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        header_svg,
    ]

    if not nodes:
        parts.append(_empty_body(MARGIN, oy, body_w))
    else:
        boxes = {i: Box(**{**b.__dict__, "x": b.x + ox, "y": b.y + oy}) for i, b in lay.boxes.items()}
        waypoints = [[(x + ox, y + oy) for x, y in pts] for pts in lay.waypoints]
        edge_svg, label_svg = [], []
        pair_count: dict[frozenset, int] = {}
        for e, idx, med in plan:
            s, o = camo.ref_id(e["subject"]), camo.ref_id(e["object"])
            k = pair_count.get(frozenset((s, o)), 0)  # fan out parallel / reciprocal arcs
            pair_count[frozenset((s, o))] = k + 1
            bend = (k + 1) // 2 * 28 * (1 if k % 2 else -1)
            sign, status = camo.edge_sign(e), camo.direction_status(e)
            colour = SIGN_COLOUR.get(sign, SIGN_COLOUR["unspecified"])
            d, (mx, my) = _route(boxes[s], boxes[o], bend, waypoints[idx])
            tip = e.get("original_sentence") or ""
            edge_svg.append(
                f'<path {_attr(d=d, fill="none", stroke=colour, stroke_width=2, stroke_dasharray=DASH.get(status), marker_end=f"url(#arrow-end-{sign})", marker_start=f"url(#arrow-start-{sign})" if status == "bidirectional" else None)}>'
                + (f"<title>{escape(tip)}</title>" if tip else "")
                + "</path>"
            )
            label = ("NOT " if e.get("negated") else "") + str(e.get("predicate", "?")).replace("_", " ")
            label_svg.append(_text(mx, my - 5, label, 11, text_anchor="middle", fill=colour, font_weight=600 if e.get("negated") else None, stroke="#ffffff", stroke_width=4, paint_order="stroke"))

            for li, a, b in med:
                dd, _ = _route(boxes[a], boxes[b], 0, waypoints[li])
                edge_svg.append(f'<path {_attr(d=dd, fill="none", stroke="#9e9e9e", stroke_width=1.3, stroke_dasharray="4 3", marker_end="url(#arrow-end-via)")}/>')

            mod = e.get("moderation") or {}
            for m in mod.get("moderator_node_ids") or []:
                if m not in boxes:
                    continue
                mb = boxes[m]
                edge_svg.append(f'<line {_attr(x1=f"{mb.cx:.1f}", y1=f"{(mb.y + mb.h if mb.cy < my else mb.y):.1f}", x2=f"{mx:.1f}", y2=f"{my:.1f}", stroke=SIGN_COLOUR["modifier"], stroke_width=1.3, stroke_dasharray="2 3")}/>')
                label_svg.append(f'<path {_attr(d=f"M{mx:.1f},{my - 6:.1f} L{mx + 6:.1f},{my:.1f} L{mx:.1f},{my + 6:.1f} L{mx - 6:.1f},{my:.1f} z", fill=SIGN_COLOUR["modifier"])}/>')
                if mod.get("interaction_type"):
                    label_svg.append(_text(mx, my + 18, str(mod["interaction_type"]), 10, text_anchor="middle", fill=SIGN_COLOUR["modifier"], stroke="#ffffff", stroke_width=3, paint_order="stroke"))

        node_svg = []
        for i, b in boxes.items():
            n = nodes[i]
            fill, stroke = ENTITY_STYLE.get(n.get("entity_type", ""), UNTYPED_STYLE)
            tip = f"{i} · {n.get('entity_type', 'untyped')} · {camo.term_label(n.get('entity_term'))}"
            node_svg.append(f'<g><title>{escape(tip)}</title><rect {_attr(x=f"{b.x:.1f}", y=f"{b.y:.1f}", width=b.w, height=f"{b.h:.1f}", rx=8, fill=fill, stroke=stroke, stroke_width=1.5)}/>')
            for li, line in enumerate(b.lines):
                node_svg.append(_text(b.cx, b.y + NODE_PAD + LINE_H * (li + 1) - 3, line, 12, text_anchor="middle", fill="#212121"))
            node_svg.append("</g>")

        parts += edge_svg + node_svg + label_svg

    parts.append(_legend(header_h + 8 + body_h + 12))
    parts.append("</svg>")
    return "\n".join(parts)