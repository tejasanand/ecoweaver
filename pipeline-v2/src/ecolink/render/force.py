"""Interactive CAMO graph for the HTML page, drawn with force-graph.

force-graph (https://github.com/vasturiano/force-graph, MIT, vendored in
`vendor/`) draws the graph on a canvas with a force layout. Hovering a node or
an edge shows all of its CAMO fields; hovering a node also highlights its
neighbours. Drag nodes to move them, scroll to zoom, drag the background to pan.

The library is inlined into the page, so the HTML stays a single offline file.
The static SVG/PNG outputs still come from `svg.py`.
"""

from __future__ import annotations

import json
import math
from functools import cache
from html import escape
from importlib.resources import files
from typing import Any

from ecolink import camo
from ecolink.render.svg import DASH, ENTITY_STYLE, SIGN_COLOUR, UNTYPED_STYLE

NODE_SHOWN = ("name", "entity_type", "entity_term", "measured_attribute", "state_or_change_qualifier")
EDGE_SHOWN = ("subject", "object", "predicate", "negated", "causal_language", "direction", "original_sentence")
NEGATED_COLOUR = "#9e9e9e"
CHANGE_MARK = {  # state_or_change_qualifier -> marker after the node name; "occurred" gets none
    "increased": "↑", "decreased": "↓", "present": "●", "absent": "○", "introduced": "+", "removed": "−",
    "unchanged": "=", "initiated": "▶", "terminated": "■", "ongoing": "↻", "interrupted": "‖", "aborted": "✕",
}
MAX_VALUE = 400  # characters per field in a tooltip

CSS = """
.fg-wrap{position:relative;background:#fff;border:1px solid #e0e0e0;border-radius:8px}
#fg canvas{border-radius:8px}
#fg{height:72vh;min-height:420px}
.fg-tools{position:absolute;top:8px;right:8px;z-index:2;display:flex;gap:6px}
.fg-tools button{font:12px system-ui,sans-serif;padding:3px 9px;border:1px solid #bdbdbd;border-radius:5px;background:#fff;cursor:pointer}
.fg-legend{font-size:12px;color:#616161;margin:6px 2px 0}
.fg-legend span{display:inline-block;margin-right:12px}
.fg-legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:4px;vertical-align:-1px;border:1px solid}
.fg-legend b{display:inline-block;width:18px;height:0;border-top:2px solid;margin-right:4px;vertical-align:3px}
.float-tooltip-kap{max-width:460px;background:rgba(33,33,33,.94)!important;color:#fff;font:12px/1.4 system-ui,sans-serif;
  padding:8px 10px!important;border-radius:6px!important;white-space:normal}
.tip h4{margin:0 0 4px;font-size:13px}
.tip table{border-collapse:collapse;background:none;font-size:11.5px;width:auto}
.tip td{border:none;padding:1px 6px 1px 0;vertical-align:top;color:#fff;overflow-wrap:anywhere}
.tip td.k{color:#b0bec5;white-space:nowrap}
.tip .sent{margin-top:5px;font-style:italic;color:#e0e0e0}
"""

SCRIPT = """
(function(){
  const data = JSON.parse(document.getElementById('fg-data').textContent);
  const el = document.getElementById('fg');
  if (!data.nodes.length) { el.innerHTML = '<p class="empty" style="margin:16px">No causal claims in this graph.</p>'; return; }
  const nbrs = new Map(data.nodes.map(n => [n.id, new Set()]));
  data.links.forEach(l => { nbrs.get(l.source).add(l.target); nbrs.get(l.target).add(l.source); });
  let hoverNode = null, hoverLink = null;
  const lit = n => !hoverNode || n.id === hoverNode.id || nbrs.get(hoverNode.id).has(n.id);
  const litLink = l => (!hoverNode && !hoverLink) || l === hoverLink ||
      (hoverNode && (l.source.id === hoverNode.id || l.target.id === hoverNode.id));
  function lines(text, max) {
    const out = []; let cur = '';
    for (const w of text.split(' ')) {
      if (cur && (cur + ' ' + w).length > max) { out.push(cur); cur = w; } else cur = cur ? cur + ' ' + w : w;
    }
    if (cur) out.push(cur);
    if (out.length > 3) { out.length = 3; out[2] += ' …'; }
    return out;
  }
  const g = ForceGraph()(el)
    .graphData(data)
    .width(el.clientWidth).height(el.clientHeight)
    .nodeId('id').nodeLabel('tip').linkLabel('tip')
    .linkColor(l => litLink(l) ? l.colour : '#e6e6e6')
    .linkWidth(l => l === hoverLink ? 3.5 : (litLink(l) && hoverNode ? 2.5 : 1.5))
    .linkLineDash(l => l.dash)
    .linkCurvature('curvature')
    .linkDirectionalArrowLength(7).linkDirectionalArrowRelPos(0.55)
    .linkHoverPrecision(6)
    .autoPauseRedraw(false)  // repaint on hover after the layout has settled
    .nodeCanvasObject((n, ctx, scale) => {
      const fs = 11, pad = 5, ls = lines(n.label, 24);
      ctx.font = fs + 'px system-ui, sans-serif';
      const w = Math.max(...ls.map(s => ctx.measureText(s).width)) + 2 * pad, h = ls.length * (fs + 2) + 2 * pad - 2;
      n.__box = [w, h];
      ctx.globalAlpha = lit(n) ? 1 : 0.18;
      ctx.fillStyle = n.fill; ctx.strokeStyle = n.stroke; ctx.lineWidth = n === hoverNode ? 2.5 : 1.2;
      ctx.beginPath(); ctx.roundRect(n.x - w / 2, n.y - h / 2, w, h, 4); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#212121'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ls.forEach((s, i) => ctx.fillText(s, n.x, n.y - h / 2 + pad + i * (fs + 2)));
      ctx.globalAlpha = 1;
    })
    .nodePointerAreaPaint((n, colour, ctx) => {
      const [w, h] = n.__box || [40, 16];
      ctx.fillStyle = colour; ctx.fillRect(n.x - w / 2, n.y - h / 2, w, h);
    })
    .onNodeHover(n => { hoverNode = n || null; el.style.cursor = n ? 'grab' : null; })
    .onLinkHover(l => { hoverLink = l || null; })
    .onNodeDragEnd(n => { n.fx = n.x; n.fy = n.y; })
    .cooldownTicks(300)
    .onEngineStop(() => { if (!g.__fitted) { g.zoomToFit(400, 40); g.__fitted = true; } });
  // keep label boxes apart (collision) and pull separate pieces toward the middle (gravity)
  function collide(alpha) {
    const ns = data.nodes;
    for (let i = 0; i < ns.length; i++) for (let j = i + 1; j < ns.length; j++) {
      const a = ns[i], b = ns[j], dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, min = a.r + b.r;
      if (d < min) { const k = (min - d) / d * 0.5; a.x -= dx * k; a.y -= dy * k; b.x += dx * k; b.y += dy * k; }
    }
  }
  function gravity(alpha) { data.nodes.forEach(n => { n.vx -= n.x * 0.04 * alpha; n.vy -= n.y * 0.04 * alpha; }); }
  g.d3Force('collide', collide).d3Force('gravity', gravity);
  g.d3Force('charge').strength(-120);
  g.d3Force('link').distance(l => l.source.r + l.target.r + 30);
  window.ecolinkGraph = g;  // for the browser console
  document.getElementById('fg-fit').onclick = () => g.zoomToFit(400, 40);
  document.getElementById('fg-unpin').onclick = () => { data.nodes.forEach(n => { n.fx = n.fy = undefined; }); g.d3ReheatSimulation(); };
  new ResizeObserver(() => g.width(el.clientWidth).height(el.clientHeight)).observe(el);
})();
"""


@cache
def library() -> str:
    return (files("ecolink.render") / "vendor" / "force-graph.min.js").read_text(encoding="utf-8")


def _value(v: Any) -> str:
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_value(x)}" for k, x in v.items() if x not in (None, "", [], {}))
    if isinstance(v, list):
        return ", ".join(_value(x) for x in v)
    return str(v)


def _rows(item: dict[str, Any], skip: tuple[str, ...]) -> str:
    rows = []
    for k, v in item.items():
        if k in skip or v in (None, "", [], {}):
            continue
        text = _value(v)
        if len(text) > MAX_VALUE:
            text = text[:MAX_VALUE] + " …"
        rows.append(f'<tr><td class="k">{escape(k)}</td><td>{escape(text)}</td></tr>')
    return f"<table>{''.join(rows)}</table>" if rows else ""


def short_label(n: dict[str, Any]) -> str:
    """Node name plus a one-symbol change marker; the full wording is in the tooltip."""
    name = n.get("name") or camo.node_label(n)
    mark = CHANGE_MARK.get(n.get("state_or_change_qualifier") or "")
    return f"{name}\u00a0{mark}" if mark else name  # no-break space: the marker never wraps alone


def _tip_title(n: dict[str, Any]) -> str:
    change = n.get("state_or_change_qualifier")
    return f"{short_label(n)} ({change})" if change and change in CHANGE_MARK else short_label(n)


def node_tip(n: dict[str, Any]) -> str:
    fields = {
        "id": n.get("id"),
        "name": n.get("name"),
        "entity type": n.get("entity_type"),
        "entity term": camo.term_label(n.get("entity_term")),
        "attribute": camo.term_label(n.get("measured_attribute")),
        "change": n.get("state_or_change_qualifier"),
    }
    rest = {k: v for k, v in n.items() if k not in NODE_SHOWN and k != "id"}
    return (f'<div class="tip"><h4>{escape(_tip_title(n))}</h4>'
            f"{_rows(fields, ())}{_rows(rest, ())}</div>")


def edge_tip(e: dict[str, Any], labels: dict[str, str]) -> str:
    s, o = camo.ref_id(e.get("subject")), camo.ref_id(e.get("object"))
    pred = ("NOT " if e.get("negated") else "") + str(e.get("predicate", ""))
    head = f"{labels.get(s, s)} → {pred} → {labels.get(o, o)}"
    fields = {"causal language": e.get("causal_language"), "direction": camo.direction_status(e)}
    sentence = e.get("original_sentence")
    sent = f'<div class="sent">“{escape(str(sentence))}”</div>' if sentence else ""
    return (f'<div class="tip"><h4>{escape(head)}</h4>{_rows(fields, ())}'
            f"{_rows(e, EDGE_SHOWN)}{sent}</div>")


def _radius(label: str) -> float:
    """Rough half-diagonal of the drawn label box (24 characters a line, at most 3 lines)."""
    width = min(len(label), 24) * 6 + 10
    height = min(-(-len(label) // 24), 3) * 13 + 8
    return round(math.hypot(width, height) / 2, 1)


def graph_data(graph: camo.Graph) -> dict[str, list[dict[str, Any]]]:
    nodes = graph.get("nodes") or []
    labels = {n.get("id"): short_label(n) for n in nodes}
    out_nodes = []
    for n in nodes:
        fill, stroke = ENTITY_STYLE.get(n.get("entity_type") or "", UNTYPED_STYLE)
        out_nodes.append({"id": n.get("id"), "label": labels[n.get("id")], "fill": fill, "stroke": stroke,
                          "r": _radius(labels[n.get("id")]), "tip": node_tip(n)})
    known = set(labels)
    links = []
    pairs: dict[tuple[str, str], int] = {}
    for e in graph.get("edges") or []:
        s, o = camo.ref_id(e.get("subject")), camo.ref_id(e.get("object"))
        if s not in known or o not in known:
            continue
        key = (min(s, o), max(s, o))
        k = pairs[key] = pairs.get(key, -1) + 1  # several edges between the same two nodes fan out
        curvature = 0.6 if s == o else (0.0 if k == 0 else 0.2 * ((k + 1) // 2) * (1 if k % 2 else -1))
        if s > o and s != o:
            curvature = -curvature
        dash = DASH.get(camo.direction_status(e))
        links.append({
            "source": s, "target": o, "curvature": curvature,
            "colour": NEGATED_COLOUR if e.get("negated") else SIGN_COLOUR.get(camo.edge_sign(e), SIGN_COLOUR["unspecified"]),
            "dash": [float(x) for x in dash.split()] if dash else None,
            "tip": edge_tip(e, labels),
        })
    return {"nodes": out_nodes, "links": links}


def _legend() -> str:
    types = "".join(f'<span><i style="background:{f};border-color:{s}"></i>{escape(t.replace("_", " "))}</span>'
                    for t, (f, s) in ENTITY_STYLE.items())
    signs = "".join(f'<span><b style="border-color:{SIGN_COLOUR[k]}"></b>{k}</span>'
                    for k in ("positive", "negative", "unspecified"))
    marks = "".join(f"<span>{m} {escape(c)}</span>" for c, m in CHANGE_MARK.items())
    return (f'<div class="fg-legend">{types}</div><div class="fg-legend">{marks}</div><div class="fg-legend">{signs}'
            f'<span><b style="border-color:{NEGATED_COLOUR}"></b>negated (NOT)</span>'
            f'<span><b style="border-top-style:dashed;border-color:#616161"></b>direction uncertain / not addressed</span>'
            f'<span class="muted">hover a node or edge for details; drag to move, scroll to zoom</span></div>')


def render_force_graph(graph: camo.Graph) -> str:
    """The interactive graph block: container, data, library and setup script."""
    data = json.dumps(graph_data(graph), ensure_ascii=False).replace("</", "<\\/")
    return (f'<div class="fg-wrap"><div class="fg-tools"><button id="fg-fit">fit</button>'
            f'<button id="fg-unpin">unpin all</button></div><div id="fg"></div></div>{_legend()}'
            f'<script type="application/json" id="fg-data">{data}</script>'
            f"<script>{library()}</script><script>{SCRIPT}</script>")
