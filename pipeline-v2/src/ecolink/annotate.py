"""Hand annotation: an HTML form for writing a gold reference by hand (`ecolink hand-annotate`).

The page lists every sentence of the paper (same segmentation and sentence IDs as
`ecolink run`), grouped by section. The annotator picks sentences and adds edges to
each (cause -> effect with the CAMO fields the scorer reads); the YAML at the bottom
of the page updates as they type, in the format of annotations/gold/YKQQZV93.yaml
(interstitial-camo-graphs/1), so `ecolink score` reads it directly. No pipeline
output is shown, so the annotation is not anchored on what the pipeline found.

Work is autosaved in the browser (localStorage). Re-running the command with
`--resume <yaml>` (by default the paper's existing gold file, if any) loads an
earlier annotation back into the form.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import yaml

from ecolink import __version__, llm
from ecolink.corpus import Paper
from ecolink.doctable import DocTable
from ecolink.pipeline import Clean, Cite, Pipeline, Register, Segment

FORMAT = "interstitial-camo-graphs/1"
DOSE_LEVELS = ("low", "intermediate", "high", "lower_than_comparator", "higher_than_comparator", "not_specified")


def sentences(paper: Paper, table: DocTable) -> list[dict[str, Any]]:
    """Every sentence of the paper as {id, section, title, text}, as `ecolink run` segments it."""
    ctx = Pipeline(stages=[Register(), Clean(), Cite(), Segment()], table=table).run(paper)
    return [{"id": s.id, "section": s.section, "title": s.section_title, "text": s.text} for s in ctx.sentences]


def load_findings(path: Path) -> list[dict[str, Any]]:
    """Findings from a YAML this form wrote, in the form's own state shape (for --resume)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = []
    for g in data.get("graphs") or []:
        graph = g.get("graph") or {}
        nodes = {n["id"]: n for n in graph.get("nodes") or []}
        edges = []
        for e in graph.get("edges") or []:
            ends = []
            for ref in (e.get("subject"), e.get("object")):
                n = nodes.get(ref) or {}
                ends.append({"entity": n.get("entity_term") or n.get("name") or "",
                             "attribute": n.get("measured_attribute") or "",
                             "type": n.get("entity_type") or "",
                             "change": n.get("state_or_change_qualifier") or ""})
            edges.append({"cause": ends[0], "effect": ends[1], "predicate": e.get("predicate") or "causes",
                          "language": e.get("causal_language") or "direct_causal",
                          "negated": bool(e.get("negated")), "dose_level": e.get("dose_level") or "",
                          "amount": (e.get("dose") or {}).get("verbatim") or "",
                          "note": e.get("annotation_notes") or ""})
        out.append({"sentence_id": g.get("sentence_id"), "sentence": g.get("sentence") or "", "edges": edges})
    return out


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def render_form(paper: Paper, sents: list[dict[str, Any]], findings: list[dict[str, Any]] | None = None,
                annotator: str = "") -> str:
    data = {
        "slug": paper.slug, "title": paper.title, "annotator": annotator, "version": __version__,
        "format": FORMAT, "sentences": sents, "findings": findings or [],
        "vocab": {"type": list(llm.ENTITY_TYPES), "change": list(llm.EXTRACT_CHANGES),
                  "predicate": list(llm.EXTRACT_PREDICATES), "language": list(llm.CAUSAL_LANGUAGES),
                  "dose_level": list(DOSE_LEVELS)},
    }
    return (PAGE.replace("__TITLE__", escape(f"Annotate {paper.slug}: {paper.title}"))
                .replace("__DATA__", _json(data)))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:0;color:#263238;background:#fafafa}
header{position:sticky;top:0;z-index:2;background:#37474f;color:#fff;padding:8px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600;flex:1 1 320px}
header input{padding:3px 6px}
#main{display:flex;gap:0;height:calc(100vh - 330px);min-height:320px}
#list{flex:1 1 50%;overflow:auto;padding:8px 14px;border-right:1px solid #cfd8dc;background:#fff}
#edit{flex:1 1 50%;overflow:auto;padding:10px 14px}
h2.sec{font-size:13px;color:#546e7a;margin:14px 0 4px;text-transform:uppercase;letter-spacing:.03em}
.s{padding:4px 6px;margin:1px 0;border-left:3px solid transparent;cursor:pointer;border-radius:2px}
.s:hover{background:#eceff1}
.s.cur{background:#e3f2fd;border-left-color:#1565c0}
.s.done{border-left-color:#2e7d32}
.s .n{color:#90a4ae;font-size:11px;margin-right:6px}
.s .b{float:right;background:#2e7d32;color:#fff;border-radius:8px;padding:0 6px;font-size:11px}
.hidden{display:none}
.sentence{background:#fff;border:1px solid #cfd8dc;padding:8px 10px;margin-bottom:10px}
.edge{background:#fff;border:1px solid #cfd8dc;border-radius:3px;padding:8px;margin:8px 0}
.edge.bad{border-color:#c62828}
.edge .row{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:3px 0}
.edge label{font-size:11px;color:#607d8b;width:46px}
.edge input[type=text]{flex:1 1 140px;min-width:90px;padding:2px 4px}
.edge select{max-width:190px}
button{cursor:pointer}
#out{height:250px;display:flex;flex-direction:column;border-top:2px solid #37474f;background:#fff}
#out .bar{padding:4px 14px;display:flex;gap:10px;align-items:center;background:#eceff1}
#yaml{flex:1;font:12px/1.35 ui-monospace,monospace;border:0;padding:6px 14px;resize:none;white-space:pre}
.warn{color:#c62828}
.muted{color:#78909c}
</style></head><body>
<header><h1 id="h"></h1>
<span>annotator <input id="who" size="14"></span>
<span><input id="q" placeholder="search sentences" size="18"></span>
<label><input type="checkbox" id="onlydone"> annotated only</label>
<span id="stat"></span></header>
<div id="main"><div id="list"></div><div id="edit"><p class="muted">Click a sentence on the left to annotate it.</p></div></div>
<div id="out"><div class="bar"><b>YAML</b>
<button id="copy">Copy</button><button id="dl">Download</button>
<span class="muted">save as annotations/gold/<span class="slug"></span>.yaml</span>
<span id="msg" class="muted"></span><span style="flex:1"></span>
<button id="reset" title="forget the browser autosave and reload the file's own state">discard autosave</button></div>
<textarea id="yaml" readonly></textarea></div>
<script>
const D = __DATA__;
const KEY = "ecolink-annotate-" + D.slug;
const $ = id => document.getElementById(id);
let S = {annotator: D.annotator, findings: {}, cur: null, saved: null};
for (const f of D.findings) {
  const s = D.sentences.find(x => x.id === f.sentence_id) || D.sentences.find(x => x.text === f.sentence);
  if (s) S.findings[s.id] = f.edges;
}
try {
  const a = JSON.parse(localStorage.getItem(KEY) || "null");
  if (a && a.findings) { S.findings = a.findings; S.annotator = a.annotator || S.annotator;
    $("msg").textContent = "restored autosave from " + a.saved; }
} catch (e) {}

const blankEnd = () => ({entity: "", attribute: "", type: "", change: ""});
const blankEdge = () => ({cause: blankEnd(), effect: blankEnd(), predicate: "causes", language: "direct_causal",
  negated: false, dose_level: "", amount: "", note: ""});
const ok = e => e.cause.entity.trim() && e.effect.entity.trim();
const order = id => D.sentences.findIndex(s => s.id === id);
const annotated = () => Object.keys(S.findings).filter(k => S.findings[k].length)
  .sort((a, b) => order(a) - order(b));

function save() {
  S.saved = new Date().toISOString().slice(0, 19).replace("T", " ");
  localStorage.setItem(KEY, JSON.stringify({annotator: S.annotator, findings: S.findings, saved: S.saved}));
  $("msg").textContent = "autosaved " + S.saved.slice(11);
}

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (k === "class") e.className = v;
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

function list() {
  const box = $("list"), q = $("q").value.toLowerCase(), only = $("onlydone").checked;
  box.innerHTML = ""; let sec = null;
  for (const s of D.sentences) {
    const n = (S.findings[s.id] || []).length;
    if (q && !s.text.toLowerCase().includes(q)) continue;
    if (only && !n) continue;
    if (s.section !== sec) { sec = s.section; box.append(el("h2", {class: "sec"}, s.title || "section " + sec)); }
    box.append(el("div", {class: "s" + (s.id === S.cur ? " cur" : "") + (n ? " done" : ""), "data-id": s.id,
      onclick: () => { S.cur = s.id; list(); editor(); }},
      el("span", {class: "n"}, s.id.split("-").slice(1).join("-")), n ? el("span", {class: "b"}, n + "") : null, s.text));
  }
}

function sel(vals, value, onchange, blank) {
  const e = el("select", {onchange: ev => onchange(ev.target.value)});
  if (blank != null) e.append(el("option", {value: ""}, blank));
  for (const v of vals) e.append(el("option", {value: v, selected: v === value}, v));
  return e;
}
function txt(value, ph, oninput, list_) {
  return el("input", {type: "text", value, placeholder: ph, list: list_, oninput: ev => oninput(ev.target.value)});
}

function endRow(label, end, changed) {
  return el("div", {class: "row"}, el("label", {}, label),
    txt(end.entity, "entity (bare)", v => { end.entity = v; changed(); }, "entities"),
    txt(end.attribute, "attribute", v => { end.attribute = v; changed(); }, "attributes"),
    sel(D.vocab.type, end.type, v => { end.type = v; changed(); }, "type?"),
    sel(D.vocab.change, end.change, v => { end.change = v; changed(); }, "change?"));
}

function editor() {
  const box = $("edit"); box.innerHTML = "";
  const s = D.sentences.find(x => x.id === S.cur); if (!s) return;
  const edges = S.findings[s.id] || (S.findings[s.id] = []);
  const changed = () => { save(); refresh(); };
  box.append(el("div", {class: "sentence"}, el("div", {class: "muted"}, s.title + " · " + s.id), s.text));
  edges.forEach((e, i) => {
    const card = el("div", {class: "edge" + (ok(e) ? "" : " bad")});
    const mark = () => { card.className = "edge" + (ok(e) ? "" : " bad"); changed(); };
    card.append(
      el("div", {class: "row"}, el("b", {}, "edge " + (i + 1)), el("span", {style: "flex:1"}),
        el("button", {onclick: () => { edges.splice(i + 1, 0, JSON.parse(JSON.stringify(e))); changed(); editor(); }}, "duplicate"),
        el("button", {onclick: () => { edges.splice(i, 1); changed(); editor(); }}, "delete")),
      endRow("cause", e.cause, mark),
      el("div", {class: "row"}, el("label", {}, "how"),
        sel(D.vocab.predicate, e.predicate, v => { e.predicate = v; mark(); }),
        sel(D.vocab.language, e.language, v => { e.language = v; mark(); }),
        el("span", {}, el("input", {type: "checkbox", checked: e.negated,
          onchange: ev => { e.negated = ev.target.checked; if (e.negated) e.language = "no_relationship";
            mark(); editor(); }}), " negated (null result)")),
      endRow("effect", e.effect, mark),
      el("div", {class: "row"}, el("label", {}, "dose"),
        sel(D.vocab.dose_level, e.dose_level, v => { e.dose_level = v; mark(); }, "dose level?"),
        txt(e.amount, "amount, as written", v => { e.amount = v; mark(); })),
      el("div", {class: "row"}, el("label", {}, "note"), txt(e.note, "note (optional)", v => { e.note = v; mark(); })));
    box.append(card);
  });
  box.append(el("button", {onclick: () => { edges.push(blankEdge()); changed(); editor(); }}, "+ add edge"),
    " ", el("span", {class: "muted"}, "Red = cause or effect entity missing (left out of the YAML)."));
}

// --- YAML (every scalar JSON-quoted: valid YAML) ---------------------------------
function hash(s, n) { let h = 2166136261; for (const c of s) { h ^= c.codePointAt(0); h = Math.imul(h, 16777619) >>> 0; }
  return h.toString(16).padStart(8, "0").slice(0, n); }
const slugify = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 60) || "node";
const name = end => [end.entity.trim(), end.attribute.trim()].filter(Boolean).join(" ");

function graphOf(fid, sid, edges) {
  const nodes = new Map(), out = [];
  const node = end => {
    const key = JSON.stringify([name(end), end.type, end.change]);
    if (!nodes.has(key)) {
      const n = {id: "causal_mosaic:" + slugify(name(end)) + "_" + hash(sid + key, 4), name: name(end)};
      if (end.type) n.entity_type = end.type;
      n.entity_term = end.entity.trim();
      if (end.attribute.trim()) n.measured_attribute = end.attribute.trim();
      if (end.change) n.state_or_change_qualifier = end.change;
      nodes.set(key, n);
    }
    return nodes.get(key).id;
  };
  edges.filter(ok).forEach((e, i) => {
    const subject = node(e.cause), object = node(e.effect);
    const x = {id: "causal_mosaic:edge_" + hash(sid + "|" + i + "|" + subject + object, 8), subject,
      predicate: e.predicate, object};
    if (e.negated) x.negated = true;
    x.causal_language = e.language;
    if (e.dose_level) x.dose_level = e.dose_level;
    if (e.amount.trim()) x.dose = {verbatim: e.amount.trim()};
    if (e.note.trim()) x.annotation_notes = e.note.trim();
    if (S.annotator) x.annotator = S.annotator;
    out.push(x);
  });
  return {graph_id: D.slug + "-" + fid, nodes: [...nodes.values()], edges: out};
}

function y(v, ind) {
  const pad = " ".repeat(ind);
  if (Array.isArray(v)) {
    if (!v.length) return " []";
    return v.map(x => "\n" + pad + "-" + (typeof x === "object" && x ? y(x, ind + 2).replace(/^\n\s*/, " ") : " " + JSON.stringify(x))).join("");
  }
  if (v && typeof v === "object") {
    const ks = Object.keys(v); if (!ks.length) return " {}";
    return ks.map(k => "\n" + pad + k + ":" + (typeof v[k] === "object" && v[k] ? y(v[k], ind + 2) : " " + JSON.stringify(v[k]))).join("");
  }
  return " " + JSON.stringify(v);
}

function yaml() {
  let bad = 0;
  const graphs = annotated().map((sid, i) => {
    const s = D.sentences.find(x => x.id === sid), edges = S.findings[sid];
    bad += edges.filter(e => !ok(e)).length;
    return {finding_id: "f" + (i + 1), sentence_id: sid, sentence: s.text, graph: graphOf("f" + (i + 1), sid, edges)};
  });
  const doc = {format: D.format, article: D.slug, title: D.title,
    annotation_method: "hand annotation with ecolink hand-annotate (no pipeline output shown)",
    annotator: S.annotator || null, exported_at: new Date().toISOString(), ecolink_version: D.version, graphs};
  return {text: "# HUMAN gold annotation (hand-made).\n" + y(doc, 0).replace(/^\n/, "") + "\n", bad, n: graphs.length};
}

function refresh() {
  const r = yaml(); $("yaml").value = r.text;
  const edges = annotated().reduce((a, k) => a + S.findings[k].filter(ok).length, 0);
  $("stat").innerHTML = r.n + " sentences, " + edges + " edges" + (r.bad ? ' <span class="warn">(' + r.bad + " incomplete)</span>" : "");
  const ents = new Set(), atts = new Set();
  for (const k in S.findings) for (const e of S.findings[k]) for (const end of [e.cause, e.effect]) {
    if (end.entity.trim()) ents.add(end.entity.trim()); if (end.attribute.trim()) atts.add(end.attribute.trim()); }
  for (const [id, vals] of [["entities", ents], ["attributes", atts]]) {
    const dl = $(id); dl.innerHTML = ""; for (const v of [...vals].sort()) dl.append(el("option", {value: v})); }
  for (const div of document.querySelectorAll("#list .s")) {
    const n = (S.findings[div.dataset.id] || []).length;
    div.classList.toggle("done", n > 0);
    let b = div.querySelector(".b");
    if (n && !b) { b = el("span", {class: "b"}); div.insertBefore(b, div.childNodes[1]); }
    if (b) { if (n) b.textContent = n; else b.remove(); }
  }
}

document.body.append(el("datalist", {id: "entities"}), el("datalist", {id: "attributes"}));
$("h").textContent = D.slug + ": " + D.title;
for (const e of document.querySelectorAll(".slug")) e.textContent = D.slug;
$("who").value = S.annotator || "";
$("who").oninput = ev => { S.annotator = ev.target.value.trim(); save(); refresh(); };
$("q").oninput = list; $("onlydone").onchange = list;
$("copy").onclick = () => { $("yaml").select(); navigator.clipboard.writeText($("yaml").value)
  .then(() => $("msg").textContent = "copied", () => document.execCommand("copy")); };
$("dl").onclick = () => { const a = el("a", {href: URL.createObjectURL(new Blob([$("yaml").value], {type: "text/yaml"})),
  download: D.slug + ".yaml"}); document.body.append(a); a.click(); a.remove(); };
$("reset").onclick = () => { if (confirm("Forget the browser autosave for " + D.slug + "?")) { localStorage.removeItem(KEY); location.reload(); } };
list(); refresh();
</script></body></html>
"""
