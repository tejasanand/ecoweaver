"""Self-contained HTML page, split in two halves.

Left: the CAMO graph (interactive force-graph diagram with hover details, node/edge tables, raw YAML).
Right: what each pipeline stage produced for this paper, read from
`<slug>.claims.json` (via `annotations.Comparison.claims`), with the scores
against the gold/silver reference on top:

    Scores vs reference     claims found, potential, possible false positives, missed
    Preprocessing           doc ID, sections, sentences, references, citations
    Stage 1 · causal        yes / maybe / no / failed sentence lists, with cues
    Stage 2 · filter        (parked) kept by source, rejected by reason, cause -> effect
    Stage 3 · extract       claims per sentence as cause -> effect arrows, grouped by source;
                            only this_study claims go into the graph on the left

Sentences that a reference finding aligns to carry a tag with the finding ID
in every list, so a finding can be followed through the stages.
"""

from __future__ import annotations

from html import escape
from typing import Any

import yaml

from ecolink import camo
from ecolink.annotations import Comparison, own_yes_count
from ecolink.llm import verdict_of
from ecolink.render import force

CSS = """
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;margin:0;color:#212121;font-size:14px}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);height:100vh}
.pane{overflow:auto;padding:20px 24px;min-width:0}
.graph-pane{background:#f5f5f5;border-right:1px solid #e0e0e0}
.stages-pane{background:#fafafa}
@media (max-width:1000px){.split{grid-template-columns:1fr;height:auto}.pane{overflow:visible}}
h1{font-size:17px;margin:0 0 4px}
h2{font-size:15px;margin:24px 0 8px;color:#424242}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}
th,td{border:1px solid #e0e0e0;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#fafafa}
.empty{color:#9e9e9e;font-style:italic;background:#fff;border:1px dashed #bdbdbd;padding:10px;border-radius:6px}
pre{background:#fff;border:1px solid #e0e0e0;padding:12px;overflow:auto;font-size:12px}
.muted{color:#757575}
.warn{color:#c62828;font-weight:600}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:600;letter-spacing:.04em}
.badge.gold{background:#ffe082;color:#5d4037}
.badge.silver{background:#e0e0e0;color:#424242}
.badge.none{background:#f5f5f5;color:#9e9e9e;border:1px dashed #bdbdbd}
.card{background:#fff;border:1px solid #e0e0e0;border-radius:8px;margin:0 0 14px}
.card>summary,.card>.head{padding:12px 16px;font-weight:600;cursor:pointer}
.card>.head{cursor:default}
.card .body{padding:0 16px 14px}
.card summary .sum{font-weight:400;color:#757575;margin-left:6px}
.scores{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0}
.score-box h3{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#757575;margin:0}
.score{font-size:28px;font-weight:600;margin:4px 0 2px}
.score .of{color:#9e9e9e;font-weight:400;font-size:20px}
.score.potential{color:#8d6e63}
.score.fp{color:#c62828}
.score-box p{margin:0;font-size:12px}
details.group{margin:6px 0}
details.group>summary{cursor:pointer;color:#424242}
ul.sents{list-style:none;padding-left:4px;margin:6px 0}
ul.sents li{padding:5px 0;border-bottom:1px solid #f0f0f0}
ul.sents code{font-size:11px;color:#616161;margin-right:4px}
.sub{font-size:12px;color:#616161;margin-top:2px}
.chip{display:inline-block;padding:0 7px;border-radius:9px;font-size:11px;margin-right:4px;background:#eeeeee;color:#424242}
.chip.yes{background:#c8e6c9;color:#1b5e20}
.chip.maybe{background:#ffe0b2;color:#e65100}
.chip.failed{background:#ffcdd2;color:#b71c1c}
.chip.ref{background:#ffe082;color:#5d4037;font-weight:600}
.chip.rej{background:#f5f5f5;color:#616161;border:1px solid #e0e0e0}
.chip.src{background:#e3f2fd;color:#0d47a1}
.arrow{font-size:12.5px;margin:3px 0 0 10px;color:#37474f}
.arrow .pred{color:#1565c0;font-weight:600}
.arrow.off{color:#9e9e9e}
.counts{margin:6px 0 10px}
.counts .chip{font-size:12px;padding:1px 8px}
"""

REASONS = {"vague_cause": "vague cause", "vague_effect": "vague effect",
           "about_the_study": "about the study", "no_claim": "no claim", "rejected": "rejected"}
SOURCES = {"this_study": "this study", "cited_work": "cited work", "background": "background"}


# --- small pieces -------------------------------------------------------------

def _table(headers: list[str], rows: list[list[str]], empty: str) -> str:
    if not rows:
        return f'<p class="empty">{escape(empty)}</p>'
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _score(value: object, total: int | None = None, cls: str = "") -> str:
    of = f' <span class="of">/ {total}</span>' if total is not None else ""
    return f'<div class="score {cls}">{value}{of}</div>'


def _score_box(title: str, value: object, total: int | None, cls: str, note: str) -> str:
    return (f'<div class="score-box"><h3>{title}</h3>{_score(value, total, cls)}'
            f'<p class="muted">{note}</p></div>')


def _chip(text: str, cls: str = "") -> str:
    return f'<span class="chip {cls}">{escape(text)}</span>'


def _short(sid: str) -> str:
    """'659c814880-9-1' -> '9-1' (section-sentence); the full ID stays in the title."""
    parts = sid.split("-")
    return "-".join(parts[-2:]) if len(parts) >= 3 else sid


def _group(label: str, items: list[str], open_: bool = False) -> str:
    if not items:
        return ""
    return (f'<details class="group"{" open" if open_ else ""}><summary>{label} ({len(items)})</summary>'
            f'<ul class="sents">{"".join(items)}</ul></details>')


def _card(title: str, summary: str, body: str, open_: bool = True) -> str:
    return (f'<details class="card"{" open" if open_ else ""}><summary>{title}'
            f'<span class="sum">{summary}</span></summary><div class="body">{body}</div></details>')


def _plain_card(title: str, body: str) -> str:
    return f'<div class="card"><div class="head">{title}</div><div class="body">{body}</div></div>'


class _Refs:
    """Sentence ID -> reference finding IDs aligned to it."""

    def __init__(self, comp: Comparison | None) -> None:
        self.by_sentence: dict[str, list[str]] = {}
        for m in (comp.matches if comp else []):
            if m.sentence_id:
                self.by_sentence.setdefault(m.sentence_id, []).append(m.finding.id)

    def chips(self, sid: str) -> str:
        return "".join(_chip(f, "ref") for f in self.by_sentence.get(sid, []))


def _sentence(x: dict[str, Any], refs: _Refs, chips: str = "", sub: str = "") -> str:
    sid = x["id"]
    return (f'<li><code title="{escape(sid)}">{escape(_short(sid))}</code>{refs.chips(sid)}{chips}'
            f'{escape(x["text"])}' + (f'<div class="sub">{sub}</div>' if sub else "") + "</li>")


def _cues(x: dict[str, Any]) -> str:
    cues = (x.get("causal") or {}).get("cues") or []
    return "cues: " + ", ".join(escape(c) for c in cues) if cues else ""


def _nodes(x: dict[str, Any]) -> str:
    f = x.get("filter") or {}
    if not (f.get("cause") or f.get("effect")):
        return ""
    return f'{escape(f.get("cause") or "?")} &rarr; {escape(f.get("effect") or "?")}'


# --- right pane: scores --------------------------------------------------------

def _reference_card(comp: Comparison | None, slug: str) -> str:
    title = "Scores vs reference"
    if comp is None or comp.kind is None:
        return _plain_card(title, '<p><span class="badge none">NO REFERENCE</span></p>'
                                  '<p class="muted">No gold or silver annotation for this paper, so nothing '
                                  'is scored. The stages below still show what the run produced.</p>')

    badge = f'<span class="badge {comp.kind}">{comp.kind.upper()}</span>'
    who = "human annotation" if comp.kind == "gold" else "machine annotation"
    head = f'<p>{badge} <span class="muted">{who}, {comp.total} findings</span></p>'
    if not comp.claims_available:
        boxes = (_score_box("Claims found", "&ndash;", comp.total, "", "")
                 + _score_box("Potential claims found", "&ndash;", comp.total, "potential", "")
                 + _score_box("Possible false positives", "&ndash;", None, "fp", ""))
        return _plain_card(title, f'{head}<div class="scores">{boxes}</div><p class="muted">No run output '
                                  f'yet: run <code>ecolink run {escape(slug)}</code> first.</p>')

    kept_by = " and the filter kept" if comp.filter_available else ""
    boxes = (
        _score_box("Claims found", comp.found, comp.total, "",
                   f"findings whose sentence stage 1 said yes to{kept_by}")
        + _score_box("Potential claims found", comp.potential, comp.total, "potential",
                     f"same, for maybe{kept_by}: annotators could go either way")
        + _score_box("Possible false positives", len(comp.unmatched_yes), own_yes_count(comp), "fp",
                     "kept yes sentences from this study that match no finding"
                     if comp.filter_available else "yes sentences that match no finding")
    )
    refs = _Refs(comp)
    fps = comp.unmatched_yes
    by_sec: dict[int, int] = {}
    for x in fps:
        by_sec[x.get("section")] = by_sec.get(x.get("section"), 0) + 1
    sec_line = ", ".join(f"{escape(comp.section_titles.get(k, str(k)) or str(k))} {v}"
                         for k, v in sorted(by_sec.items(), key=lambda kv: -kv[1]))
    note = ("Not every false positive is wrong: the reference lists each finding once, so restatements "
            "land here too" + ("" if comp.filter_available else ", and so do claims from cited work") + ".")
    fp_list = _group("Possible false positives", [_sentence(x, refs, sub=_nodes(x) or _cues(x)) for x in fps])
    return _plain_card(title, f'{head}<div class="scores">{boxes}</div>'
                              + (f'<p class="muted">By section: {sec_line}</p>' if fps else "")
                              + f'<p class="muted">{note}</p>{fp_list}{_missed(comp)}')


def _missed(comp: Comparison) -> str:
    missed = [m for m in comp.matches if not m.found and not m.potential]

    def why(m) -> str:
        if not m.sentence_id:
            return "no matching sentence in the run"
        where = f"closest: {escape(_short(m.sentence_id))} (overlap {m.overlap:.2f})"
        if m.rejected:
            reason = REASONS.get((m.filter or {}).get("reason") or "rejected", "rejected")
            return f"{where}; stage 1: {m.verdict}; lost at the filter ({reason})"
        return f"{where}; lost at stage 1 ({m.verdict or 'failed'})"

    items = [f'<li>{_chip(m.finding.id, "ref")}{escape(m.finding.text)}<div class="sub">{why(m)}</div></li>'
             for m in missed]
    return _group("Missed", items, open_=True)


# --- right pane: stages ----------------------------------------------------------

def _settings(info: dict[str, Any]) -> str:
    if not info:
        return ""
    bits = [f"model {escape(str(info.get('model')))}", f"batch size {info.get('sentence_batch_size')}",
            f"{info.get('batches')} requests"]
    if info.get("reused"):
        bits.append(f"{info['reused']} sentences reused from an earlier run")
    return f'<p class="muted">{", ".join(bits)}</p>'


def _preprocessing_card(claims: dict[str, Any]) -> str:
    doc = claims.get("document") or {}
    info = claims.get("pipeline") or {}
    sents = claims.get("sentences") or []
    rows = [[str(s.get("number")), s.get("title") or "", s.get("kind") or "", str(s.get("sentences", 0))]
            for s in claims.get("sections") or [] if s.get("sentences")]
    unresolved = info.get("unresolved_citations") or []
    with_cites = sum(1 for s in sents if s.get("citations"))
    counts = (_chip(f"{len(sents)} sentences") + _chip(f"{len(rows)} sections with text")
              + _chip(f"{info.get('references', 0)} references") + _chip(f"{with_cites} sentences cite")
              + _chip(f"{len(unresolved)} unresolved citations", "failed" if unresolved else ""))
    body = (f'<p class="muted">register, clean, cite, segment. Doc ID '
            f'<code>{escape(str(doc.get("doc_id")))}</code></p><p class="counts">{counts}</p>'
            + _table(["#", "section", "kind", "sentences"], rows, "No sections with text.")
            + (f'<p class="muted">Unresolved: {escape(", ".join(unresolved))}</p>' if unresolved else ""))
    return _card("Preprocessing", f"{len(sents)} sentences, {with_cites} with citations", body, open_=False)


def _causal_card(claims: dict[str, Any], refs: _Refs) -> str:
    sents = claims.get("sentences") or []
    if not any("causal" in s for s in sents):
        return _card("Stage 1 · causal", "not run", '<p class="empty">Stage 1 did not run (--no-llm?).</p>')
    groups: dict[str | None, list[dict]] = {"yes": [], "maybe": [], "no": [], None: []}
    for s in sents:
        groups.setdefault(verdict_of(s.get("causal")), []).append(s)
    n = {k: len(v) for k, v in groups.items()}
    counts = (_chip(f"{n['yes']} yes", "yes") + _chip(f"{n['maybe']} maybe", "maybe") + _chip(f"{n['no']} no")
              + (_chip(f"{n[None]} failed", "failed") if n[None] else ""))
    body = ('<p class="muted">Every sentence: does it contain a causal claim? Maybe = annotators could '
            f'go either way.</p>{_settings((claims.get("pipeline") or {}).get("causal", {}))}'
            f'<p class="counts">{counts}</p>'
            + _group("Yes", [_sentence(s, refs, sub=_cues(s)) for s in groups["yes"]])
            + _group("Maybe", [_sentence(s, refs, sub=_cues(s)) for s in groups["maybe"]])
            + _group("No", [_sentence(s, refs) for s in groups["no"]])
            + _group("Failed", [_sentence(s, refs, sub=escape(str(s["causal"].get("error"))))
                                for s in groups[None]]))
    summary = f"{n['yes']} yes, {n['maybe']} maybe, {n['no']} no" + (f", {n[None]} failed" if n[None] else "")
    return _card("Stage 1 · causal", summary, body)


def _filter_card(claims: dict[str, Any], refs: _Refs) -> str:
    sents = [s for s in claims.get("sentences") or [] if "filter" in s]
    if not sents:
        return _card("Stage 2 · filter", "not run", '<p class="empty">No filter results in this run.</p>',
                     open_=False)
    keep = [s for s in sents if s["filter"].get("keep") is True]
    failed = [s for s in sents if s["filter"].get("keep") is None]
    rejected = [s for s in sents if s["filter"].get("keep") is False]
    by_source: dict[str, list[dict]] = {}
    for s in keep:
        by_source.setdefault(s["filter"].get("source") or "unknown", []).append(s)
    by_reason: dict[str, list[dict]] = {}
    for s in rejected:
        by_reason.setdefault(s["filter"].get("reason") or "rejected", []).append(s)
    reasons = sorted(by_reason.items(), key=lambda kv: -len(kv[1]))

    def item(s: dict) -> str:
        maybe = _chip("maybe", "maybe") if verdict_of(s.get("causal")) == "maybe" else ""
        return _sentence(s, refs, maybe, _nodes(s))

    lost = [s for s in rejected if refs.by_sentence.get(s["id"])]
    counts = (_chip(f"{len(keep)} kept", "yes")
              + "".join(_chip(f"{SOURCES.get(k, k)} {len(v)}", "src") for k, v in by_source.items())
              + _chip(f"{len(rejected)} rejected", "rej")
              + "".join(_chip(f"{REASONS.get(k, k)} {len(v)}", "rej") for k, v in reasons)
              + (_chip(f"{len(failed)} failed (kept)", "failed") if failed else ""))
    body = ('<p class="muted">Yes/maybe sentences only, with the section and previous sentence as context: '
            'is each side a specific thing plus a measurable property, and who makes the claim?</p>'
            f'{_settings((claims.get("pipeline") or {}).get("filter", {}))}<p class="counts">{counts}</p>'
            + (f'<p class="warn">{len(lost)} rejected sentence(s) match a reference finding</p>' if lost else "")
            + "".join(_group(f"Kept · {SOURCES.get(k, k)}", [item(s) for s in v]) for k, v in by_source.items())
            + "".join(_group(f"Rejected · {REASONS.get(k, k)}", [item(s) for s in v]) for k, v in reasons)
            + _group("Failed (kept)", [_sentence(s, refs, sub=escape(str(s["filter"].get("error"))))
                                       for s in failed]))
    summary = f"{len(keep)} kept, {len(rejected)} rejected" + (f", {len(failed)} failed" if failed else "")
    return _card("Stage 2 · filter", summary, body)


def _var(v: dict[str, Any]) -> str:
    text = " ".join(x for x in (v.get("entity"), v.get("attribute")) if x)
    change = f' <span class="muted">({escape(v["change"])})</span>' if v.get("change") else ""
    return f"{escape(text)}{change}"


def _arrow(c: dict[str, Any], in_graph: bool) -> str:
    tags = ""
    if c.get("negated"):
        tags += _chip("null result", "rej")
    lang = c.get("causal_language")
    if lang in ("uncertain_causal", "associational"):
        tags += _chip(lang.replace("_", " "), "maybe")
    if c.get("hedge"):
        tags += f'<span class="muted">&ldquo;{escape(c["hedge"])}&rdquo;</span>'
    extra = "; ".join(f"{label} {escape(c[k])}" for k, label in
                      (("amount", "amount:"), ("condition", "when/where:"), ("compared_to", "vs")) if c.get(k))
    if extra:
        tags += f' <span class="muted">[{extra}]</span>'
    pred = f'<span class="pred">{"NOT " if c.get("negated") else ""}{escape(c.get("predicate") or "?")}</span>'
    return (f'<div class="arrow{"" if in_graph else " off"}">{_var(c["cause"])} &rarr; {pred} &rarr; '
            f'{_var(c["effect"])} {tags}</div>')


def _extract_card(claims: dict[str, Any], refs: _Refs) -> str:
    sents = [s for s in claims.get("sentences") or [] if "extract" in s]
    if not sents:
        return _card("Stage 3 · extract", "not run", '<p class="empty">No extract results in this run.</p>',
                     open_=False)
    groups: dict[str, list[str]] = {k: [] for k in ("this_study", "cited_work", "background", "unlabelled")}
    empty, failed, n_claims = [], [], 0
    by_source: dict[str, int] = {}
    for s in sents:
        r = s["extract"]
        if r.get("claims") is None:
            failed.append(_sentence(s, refs, sub=escape(str(r.get("error")))))
            continue
        if not r["claims"]:
            empty.append(_sentence(s, refs))
            continue
        n_claims += len(r["claims"])
        per: dict[str, list[dict]] = {}
        for c in r["claims"]:
            src = c.get("source") or "unlabelled"
            per.setdefault(src, []).append(c)
            by_source[src] = by_source.get(src, 0) + 1
        for src, cs in per.items():
            arrows = "".join(_arrow(c, src == "this_study") for c in cs)
            groups[src].append(_sentence(s, refs, sub=arrows))
    build = (claims.get("pipeline") or {}).get("build") or {}
    counts = (_chip(f"{n_claims} claims", "yes")
              + "".join(_chip(f"{SOURCES.get(k, k)} {v}", "src") for k, v in by_source.items())
              + _chip(f"{len(empty)} sentences with none", "rej")
              + (_chip(f"{len(failed)} failed", "failed") if failed else ""))
    graph_line = (f'<p class="muted">In the graph: {build.get("nodes", 0)} nodes, {build.get("edges", 0)} edges '
                  f'from the {build.get("this_study", 0)} this-study claims. Cited and background claims are '
                  'listed here (greyed) but not drawn. Required CAMO fields not extracted yet '
                  '(philosophical accounts, ontology IDs) are placeholders.</p>') if build else ""
    labels = {"this_study": "This study", "cited_work": "Cited work (not in graph)",
              "background": "Background (not in graph)", "unlabelled": "No source (not in graph)"}
    body = ('<p class="muted">Yes/maybe sentences: every claim as cause &rarr; effect, with the change on '
            'each side, negation, hedging and who makes the claim.</p>'
            f'{_settings((claims.get("pipeline") or {}).get("extract", {}))}<p class="counts">{counts}</p>'
            + graph_line
            + "".join(_group(labels[k], v, open_=(k == "this_study")) for k, v in groups.items())
            + _group("No claims extracted", empty) + _group("Failed", failed))
    summary = f"{n_claims} claims, {by_source.get('this_study', 0)} from this study" + (
        f", {len(failed)} sentences failed" if failed else "")
    return _card("Stage 3 · extract", summary, body)


def _ontology_card(claims: dict[str, Any]) -> str:
    onto = (claims.get("pipeline") or {}).get("ontology")
    if not onto:
        return _card("Ontology", "not run", '<p class="empty">No ontology step in this run.</p>', open_=False)
    rows = "".join(
        f'<tr><td><i>{escape(sp["name"])}</i></td><td>{escape(sp.get("abbrev") or "")}</td>'
        f'<td>{escape(sp["curie"]) if sp.get("curie") else "<span class=muted>not found</span>"}</td></tr>'
        for sp in onto.get("species") or [])
    table = (f'<table><tr><th>species</th><th>abbreviation</th><th>NCBITaxon</th></tr>{rows}</table>'
             if rows else '<p class="empty">No species names found.</p>')
    ents = onto.get("entities") or {}
    changed = [f'<li>{escape(raw)} &rarr; {escape(e["name"])}'
               + (f' <span class="muted">({escape(e["term"])})</span>' if e.get("term") else "") + "</li>"
               for raw, e in sorted(ents.items()) if e.get("term") or e.get("name") != raw]
    lookup = onto.get("lookup") or "lookup off: species have no IDs"
    body = (f'<p class="muted">Species named in the paper ({escape(lookup)}). Abbreviations are written '
            'out in node names; an entity that is exactly a species gets its NCBITaxon ID as entity_term. '
            'Other entities keep their text for now.</p>' + table
            + _group("Entity names changed or grounded", changed))
    summary = (f'{len(onto.get("species") or [])} species, {onto.get("grounded", 0)} of {len(ents)} '
               'entity names grounded')
    return _card("Ontology", summary, body, open_=False)


def _stages_pane(comp: Comparison | None, slug: str, title: str) -> str:
    claims = comp.claims if comp else None
    head = f'<h1>{escape(title)}</h1><p class="muted">{escape(slug)} &middot; pipeline output</p>'
    ref = _reference_card(comp, slug)
    if not claims:
        return (f'{head}{ref}<p class="empty">No run output for this paper: run '
                f'<code>ecolink run {escape(slug)}</code> into the same -o directory.</p>')
    refs = _Refs(comp)
    later = _card("Next · details", "not built yet",
                  '<p class="empty">Comparator, statistics, dose, mechanism, evidence type and '
                  'philosophical accounts per edge; ontology IDs for non-species entities.</p>', open_=False)
    stages = ", ".join((claims.get("pipeline") or {}).get("stages") or [])
    return (f'{head}{ref}<p class="muted">Stages run: {escape(stages)}</p>'
            f'{_preprocessing_card(claims)}{_causal_card(claims, refs)}{_filter_card(claims, refs)}{_extract_card(claims, refs)}{_ontology_card(claims)}{later}')


# --- page ---------------------------------------------------------------------

def render_html(graph: camo.Graph, title: str | None = None, comparison: Comparison | None = None,
                slug: str | None = None) -> str:
    doc = graph.get("source_document") or {}
    title = title or doc.get("title") or graph.get("graph_id", "CAMO graph")
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    labels = {n.get("id"): camo.node_label(n) for n in nodes}

    node_rows = [
        [str(n.get("id", "")), camo.node_label(n), str(n.get("entity_type", "")), camo.term_label(n.get("entity_term"))]
        for n in nodes
    ]
    edge_rows = []
    for e in edges:
        s, o = camo.ref_id(e.get("subject")), camo.ref_id(e.get("object"))
        pred = ("NOT " if e.get("negated") else "") + str(e.get("predicate", ""))
        edge_rows.append([
            str(e.get("id", "")),
            labels.get(s, str(s)),
            pred,
            labels.get(o, str(o)),
            str(e.get("causal_language", "")),
            camo.direction_status(e),
            str(e.get("original_sentence", "")),
        ])

    raw = yaml.safe_dump(graph, sort_keys=False, allow_unicode=True)
    slug = slug or str(doc.get("document_id", ""))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(str(title))} - ecolink</title>
<style>{CSS}{force.CSS}</style></head>
<body><div class="split">
<main class="pane graph-pane">
{force.render_force_graph(graph)}
<h2>Nodes ({len(nodes)})</h2>
{_table(["id", "label", "entity_type", "entity_term"], node_rows, "No nodes.")}
<h2>Edges ({len(edges)})</h2>
{_table(["id", "subject", "predicate", "object", "causal_language", "direction", "original_sentence"], edge_rows, "No edges.")}
<details><summary>CAMO graph (YAML)</summary><pre>{escape(raw)}</pre></details>
</main>
<section class="pane stages-pane">
{_stages_pane(comparison, slug, str(title))}
</section>
</div></body></html>
"""
