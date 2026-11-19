"""Three ways to turn a paper into claims, plus a generic baseline.

    generic  "list cause -> effect pairs". What an off-the-shelf prompt returns (RQ3 baseline).
    A        schema-guided: one call per chunk returns complete claims, nuance included.
    B        staged: find claim sentences, then cause/effect, then nuance, each its own call.

All designs return the same flat claim dicts (see ``claims.py``); ``build.py`` turns
them into CAMO. Every design gets the same header: title, species list and a one-off
study-design summary of the paper (the "paper card"), because the evidence type of a
claim is usually stated in the Methods, pages away from the claim itself.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List

from . import claims as C
from . import config, corpus, llm, taxa

log = logging.getLogger("camo.extract")
PROMPTS = Path(__file__).resolve().parent / "prompts"
# p3 (default): p1 with its two dose examples replaced by invented ones.
# p1: used for the 18 Nov results; its dose examples were copied from the gold paper (leak).
# p2: p1 plus a "thing + measured property" rule whose example comes from silver paper 3KPITIV3 (leak).
# Kept only so the reported runs can be rebuilt from cache. See docs/RESULTS.md, "Contamination".
PROMPT_VERSION = config.env("CAMO_PROMPT", "p3")
RULES = (PROMPTS / f"rules_{PROMPT_VERSION}.txt").read_text()
EXAMPLE = (PROMPTS / "example.txt").read_text()
DESIGNS = ("generic", "A", "B", "H")


# ------------------------------------------------------------------------------------ paper card
def paper_card(paper: corpus.Paper, **kw) -> Dict:
    msg = [
        {"role": "system", "content":
            "You summarise the study design of an ecology article for later annotation. Use only what the text "
            "says. study_design is the evidence type of the study's own data collection: randomized_experiment for "
            "field or lab experiments with assigned treatments, quasi_experiment for before-after or "
            "control-impact designs without random assignment, observational_* for surveys and monitoring, "
            "modeling_simulation for models, case_study for a single site narrative, systematic_review or "
            "meta_analysis for syntheses. Use \"\" or \"none\" when the text does not say."},
        {"role": "user", "content": f"TITLE: {paper.title}\n\nTEXT (abstract and methods):\n{paper.context_text()}"},
    ]
    try:
        return C_card(llm.chat_json(msg, C.schema_card(), stage="card", max_tokens=1200, **kw))
    except llm.LLMError as exc:
        log.warning("%s: paper card failed: %s", paper.slug, exc)
        return C_card({})


def C_card(d: Dict) -> Dict:
    base = {"study_design": C.NONE, "design_summary": "", "treatments": [], "comparison": "",
            "location": "", "country": "", "province_or_state": "", "study_period": "", "ecosystem": C.NONE}
    base.update({k: v for k, v in d.items() if k in base})
    return base


def header(paper: corpus.Paper, card: Dict, legend: List[taxa.Taxon]) -> str:
    design = card.get("study_design", C.NONE)
    lines = [f"TITLE: {paper.title}",
             f"STUDY DESIGN (background, do not annotate): {design}. {card.get('design_summary', '')}".strip()]
    if card.get("treatments"):
        lines.append("TREATMENTS: " + "; ".join(card["treatments"][:8]))
    if card.get("comparison"):
        lines.append("COMPARISON: " + card["comparison"])
    lines.append("SPECIES:\n" + taxa.render_legend(legend))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------- helpers
def _valid_ids(ids: List[str], paper: corpus.Paper) -> List[str]:
    return [i for i in dict.fromkeys(ids) if i in paper.by_id]


def _call_chunked(chunk: List[corpus.Sentence], make_messages: Callable, schema: Dict, key: str,
                  stage: str, max_tokens: int, depth: int = 0, **kw) -> List[Dict]:
    """Call once per chunk; if the answer is cut off, split the chunk and try each half."""
    try:
        ans = llm.chat_json(make_messages(chunk), schema, stage=stage, max_tokens=max_tokens, **kw)
        return list(ans.get(key, []))
    except llm.LLMError as exc:
        if len(chunk) > 3 and depth < 3:
            mid = len(chunk) // 2
            log.info("%s: splitting a chunk of %d sentences (%s)", stage, len(chunk), str(exc)[:80])
            return (_call_chunked(chunk[:mid], make_messages, schema, key, stage, max_tokens, depth + 1, **kw)
                    + _call_chunked(chunk[mid:], make_messages, schema, key, stage, max_tokens, depth + 1, **kw))
        log.warning("%s: dropped a chunk of %d sentences: %s", stage, len(chunk), str(exc)[:200])
        llm.note_dropped(stage, len(chunk))
        return []


def _pool_map(fn, items):
    with ThreadPoolExecutor(max_workers=config.CONCURRENCY) as ex:
        return list(ex.map(fn, items))


def _norm_var(v: Dict, legend) -> Dict:
    v = dict(v)
    v["entity"] = taxa.canonical_name((v.get("entity") or "").strip(), legend)
    v["attribute"] = (v.get("attribute") or "").strip()
    return v


# ------------------------------------------------------------------------------------ design A
def design_a(paper: corpus.Paper, card: Dict, legend, **kw) -> List[Dict]:
    head = header(paper, card, legend)
    system = RULES + "\n\nAnswer with JSON: {\"claims\": [...]}.\n\n" + EXAMPLE

    def messages(chunk):
        return [{"role": "system", "content": system},
                {"role": "user", "content": f"{head}\n\nSENTENCES:\n{corpus.render(chunk)}"}]

    out: List[Dict] = []
    # Small chunks (~12 sentences) keep each answer well under the output limit.
    for part in _pool_map(lambda ch: _call_chunked(ch, messages, C.schema_a(), "claims", "A.extract", 6000, **kw),
                          corpus.chunks(paper.selected(), max_tokens=config.A_CHUNK_TOKENS)):
        out.extend(part)
    return out


# ------------------------------------------------------------------------------------ design B
FIND_SYSTEM = """You find the sentences of a restoration-ecology article that state the authors' OWN causal claims: results, null results, interpretations, mechanisms, predictions or management recommendations in which one thing affects or is linked to another.
Skip sentences that report other studies' findings, describe methods or the study site, or only give background.
Return every qualifying sentence id with its kind. Answer with JSON: {"sentences": [...]}."""

def _core_system() -> str:
    return (RULES.split("NUANCE FIELDS")[0]
            + "\nTASK: for each listed TARGET sentence, write every claim it states: cause, predicate, effect and "
              "whether it is a null result (negated). Context sentences are there only to resolve words like "
              "\"this\" or \"these treatments\". Answer with JSON: {\"claims\": [...]}.")


def _nuance_system() -> str:
    return (RULES + "\nTASK: you get one sentence and the claims already extracted from it, numbered. For each "
            "claim fill the nuance fields from the sentence (and, for evidence_type, from the STUDY DESIGN). "
            "Answer with JSON: {\"nuance\": [...]}, one entry per claim number.")


def design_b(paper: corpus.Paper, card: Dict, legend, **kw) -> List[Dict]:
    head = header(paper, card, legend)
    sel = paper.selected()

    # Stage 1: find claim sentences
    def find_msgs(chunk):
        return [{"role": "system", "content": FIND_SYSTEM},
                {"role": "user", "content": f"{head}\n\nSENTENCES:\n{corpus.render(chunk)}"}]

    found: Dict[str, str] = {}
    for part in _pool_map(lambda ch: _call_chunked(ch, find_msgs, C.schema_b_find(), "sentences", "B.find", 3000, **kw),
                          corpus.chunks(sel)):
        for item in part:
            if item.get("sentence_id") in paper.by_id:
                found[item["sentence_id"]] = item.get("kind", "result")
    targets = [s for s in sel if s.sid in found]
    if not targets:
        return []

    # Stage 2: core claims, a few target sentences at a time, each with its neighbours as context
    order = {s.sid: i for i, s in enumerate(paper.sentences)}
    core_sys = _core_system()

    def core_msgs(batch):
        ctx_ids = set()
        for s in batch:
            i = order[s.sid]
            ctx_ids.update(x.sid for x in paper.sentences[max(0, i - 1): i + 2])
        ctx = [x for x in paper.sentences if x.sid in ctx_ids]
        lines = [f"{'TARGET ' if x.sid in found and x in batch else 'context '}[{x.sid}] ({x.section}) {x.text}"
                 for x in ctx]
        return [{"role": "system", "content": core_sys},
                {"role": "user", "content": f"{head}\n\nSENTENCES:\n" + "\n".join(lines)}]

    batches = [targets[i:i + 6] for i in range(0, len(targets), 6)]
    core: List[Dict] = []
    for part in _pool_map(lambda b: _call_chunked(b, core_msgs, C.schema_b_core(), "claims", "B.core", 5000, **kw),
                          batches):
        core.extend(c for c in part if c.get("sentence_id") in found)

    # Stage 3: nuance, one call per sentence with all its core claims
    return nuance_pass(paper, head, core, **kw)


def nuance_pass(paper: corpus.Paper, head: str, core: List[Dict], keep_existing: bool = False, **kw) -> List[Dict]:
    """One call per sentence: fill the nuance fields of the claims already found in it.

    With ``keep_existing`` (design H) a value the first pass already gave is kept when this
    pass leaves the field out; a value this pass gives replaces it.
    """
    nuance_sys = _nuance_system()
    by_sid: Dict[str, List[Dict]] = {}
    for c in core:
        sid = c.get("sentence_id") or (c.get("sentence_ids") or [None])[0]
        if sid in paper.by_id:
            by_sid.setdefault(sid, []).append(c)

    def nuance_for(item):
        sid, cs = item
        s = paper.by_id[sid]
        listing = "\n".join(
            f"{k}. {c['cause'].get('entity')} ({c['cause'].get('attribute') or '-'}, {c['cause'].get('change')}) "
            f"--{c['predicate']}--> {c['effect'].get('entity')} ({c['effect'].get('attribute') or '-'}, "
            f"{c['effect'].get('change')}){' [null result]' if c.get('negated') else ''}"
            for k, c in enumerate(cs, 1))
        msgs = [{"role": "system", "content": nuance_sys},
                {"role": "user", "content": f"{head}\n\nSENTENCE [{sid}] ({s.section}): {s.text}\n\nCLAIMS:\n{listing}"}]
        try:
            ans = llm.chat_json(msgs, C.schema_b_nuance(), stage="nuance", max_tokens=4000, **kw)
        except llm.LLMError as exc:
            log.warning("nuance %s: %s", sid, str(exc)[:120])
            llm.note_dropped("nuance")
            ans = {"nuance": []}
        got = {int(n.get("claim", 0)): n for n in ans.get("nuance", [])}
        merged = []
        for k, c in enumerate(cs, 1):
            n = {kk: vv for kk, vv in got.get(k, {}).items() if kk != "claim" and vv not in ("", C.NONE, [], None)}
            base = dict(c) if keep_existing else {kk: c[kk] for kk in ("cause", "predicate", "effect", "negated") if kk in c}
            base.update(n)
            if base.get("causal_language") == "no_relationship":
                base["negated"] = True
            base["sentence_ids"] = c.get("sentence_ids") or [sid]
            merged.append(base)
        return merged

    out: List[Dict] = []
    for part in _pool_map(nuance_for, list(by_sid.items())):
        out.extend(part)
    return out


# ------------------------------------------------------------------------------------ design H
def design_h(paper: corpus.Paper, card: Dict, legend, **kw) -> List[Dict]:
    """Hybrid: design A finds the claims (best recall), then a per-sentence nuance pass
    fills the detail that A, writing many claims at once, tends to leave out."""
    first = design_a(paper, card, legend, **kw)
    first = [c for c in first if c.get("sentence_ids")]
    return nuance_pass(paper, header(paper, card, legend), first, keep_existing=True, **kw)


# ------------------------------------------------------------------------------- generic baseline
GENERIC_SYSTEM = """Extract the cause-and-effect relationships stated in these sentences from a scientific article.
For each, give the sentence id, the cause, the relation (a short verb such as increases, decreases, causes, affects) and the effect.
Answer with JSON: {"relations": [...]}."""

UP_WORDS = ("increas", "promot", "enhanc", "more", "higher", "improv", "rais", "boost", "favou", "favor")
DOWN_WORDS = ("decreas", "reduc", "suppress", "less", "lower", "inhibit", "declin", "harm", "kill", "limit", "prevent")


def design_generic(paper: corpus.Paper, card: Dict, legend, **kw) -> List[Dict]:
    def messages(chunk):
        return [{"role": "system", "content": GENERIC_SYSTEM},
                {"role": "user", "content": corpus.render(chunk)}]

    rels: List[Dict] = []
    for part in _pool_map(lambda ch: _call_chunked(ch, messages, C.schema_generic(), "relations", "generic", 6000, **kw),
                          corpus.chunks(paper.selected())):
        rels.extend(part)
    out = []
    for r in rels:
        verb = (r.get("relation") or "").lower()
        change = "increased" if any(w in verb for w in UP_WORDS) else "decreased" if any(w in verb for w in DOWN_WORDS) else C.NONE
        def var(text, ch):
            name = taxa.canonical_name(text, legend)
            return {"entity": name, "entity_type": "taxon" if taxa.ground(name, legend) else "environmental_variable",
                    "attribute": "", "change": ch, "life_stage": C.NONE}
        out.append({"sentence_ids": [r.get("sentence_id", "")],
                    "cause": var(r.get("cause", ""), "occurred"), "predicate": "causes",
                    "effect": var(r.get("effect", ""), change), "negated": False,
                    # a flat triple carries no nuance: everything reads as a direct, unconditional cause
                    "causal_language": "direct_causal", "accounts": ["regularity"], "relation_verb": verb})
    return out


# ----------------------------------------------------------------------------------- dispatcher
RUNNERS = {"generic": design_generic, "A": design_a, "B": design_b, "H": design_h}


def extract(paper: corpus.Paper, design: str, **kw) -> Dict:
    legend = taxa.legend(paper.raw)
    card = paper_card(paper, **kw) if design != "generic" else C_card({})
    raw_claims = RUNNERS[design](paper, card, legend, **kw)
    kept, lost = [], []
    for c in raw_claims:
        ids = _valid_ids(c.get("sentence_ids") or [], paper)
        if not ids or not (c.get("cause") or {}).get("entity") or not (c.get("effect") or {}).get("entity"):
            lost.append(c)
            continue
        c["sentence_ids"] = ids
        c["cause"] = _norm_var(c["cause"], legend)
        c["effect"] = _norm_var(c["effect"], legend)
        kept.append(c)
    return {"slug": paper.slug, "design": design, "card": card, "legend": [t.__dict__ for t in legend],
            "claims": kept, "lost": lost}
