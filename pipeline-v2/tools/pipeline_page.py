"""One HTML page that walks through the ecolink pipeline, one sidebar tab per stage.

Every LLM stage shows its system prompt and JSON schema exactly as they are in
src/ecolink/llm.py (read at generation time, so the page never drifts from the code),
a real user message built by the stage's own prompt code, and a stored reply from a
real run. Each tab also says why the stage is built the way it is. One sentence of
the example paper is followed through every stage.

    uv run --with numpy --with scipy python tools/pipeline_page.py [--slug YKQQZV93]
        [--run results/runs/details-qwen] [-o out/pipeline.html]

numpy and scipy are only needed for the score tab's birdOfPray scorer; without them that
part of the tab says so and the rest of the page is built as usual.

The run supplies the stored stage results (it must contain <slug>/<slug>.claims.json and
<slug>.camo.yaml); the prompts are always the current ones, so a reply shown next to a
prompt may come from an earlier prompt version. The page says so where it matters.
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path
from typing import Any

import yaml

from ecolink import annotations, corpus, llm, pipeline, score
from ecolink.doctable import DocTable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
try:
    import scorer_birdofpray as bop
except ImportError:  # numpy / scipy missing
    bop = None


# ------------------------------------------------------------------ data
def load_context(slug: str, run: Path) -> tuple[pipeline.Context, dict[str, Any], dict[str, Any]]:
    """Preprocessing re-run (no LLM), with the stored stage results of `run` attached per sentence."""
    claims = json.loads((run / slug / f"{slug}.claims.json").read_text(encoding="utf-8"))
    graph = yaml.safe_load((run / slug / f"{slug}.camo.yaml").read_text(encoding="utf-8"))
    table = DocTable.load(ROOT / "out" / "docids.json")
    table.register_corpus(corpus.load_index(corpus.DEFAULT_CORPUS))
    cache_file = ROOT / "out" / "ncbitaxon_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.is_file() else {}
    ctx = pipeline.extraction_pipeline(table, lookup=lambda name: cache.get(name.lower())).run(corpus.load(slug))
    stored = {s["id"]: s for s in claims["sentences"]}
    for s in ctx.sentences:
        for stage in ("causal", "filter", "extract", "details"):
            if stored.get(s.id, {}).get(stage) is not None:
                s.annotations[stage] = stored[s.id][stage]
    for key in ("card",):
        if key in claims["pipeline"]:
            ctx.info[key] = claims["pipeline"][key]
    return ctx, claims, graph


def pick_example(ctx: pipeline.Context) -> pipeline.Sentence:
    """A Results/Discussion sentence with several this_study claims and a mediator, else the richest one."""
    def score(s: pipeline.Sentence) -> tuple:
        own = pipeline.study_claims(s)
        dets = (s.annotations.get("details") or {}).get("details") or []
        return (any(d.get("mediator") for d in dets), s.citations == [], 2 <= len(own) <= 4, len(own))
    candidates = [s for s in ctx.sentences if pipeline.study_claims(s)]
    return max(candidates, key=score)


def batch_of(items: list, target: Any, size: int) -> list:
    i = items.index(target)
    return items[i - i % size: i - i % size + size]


# ------------------------------------------------------------------ html helpers
def pre(text: str, cls: str = "") -> str:
    return f'<pre class="{cls}">{escape(text)}</pre>'


def fold(title: str, body: str, open_: bool = False, note: str = "") -> str:
    note = f' <span class="note">{escape(note)}</span>' if note else ""
    return f'<details{" open" if open_ else ""}><summary>{escape(title)}{note}</summary>{body}</details>'


def bullets(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def facts(rows: list[tuple[str, str]]) -> str:
    return '<dl class="facts">' + "".join(f"<dt>{escape(k)}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>"


def code(path: str) -> str:
    return f"<code>{escape(path)}</code>"


def tokens(text: str) -> str:
    return f"{len(text):,} chars, about {len(text) // 4:,} tokens"


# ------------------------------------------------------------------ stages
def stages(ctx: pipeline.Context, claims: dict[str, Any], graph: dict[str, Any], run: Path) -> list[dict[str, Any]]:
    ex = pick_example(ctx)
    info = claims["pipeline"]
    sents = ctx.sentences
    slug = ctx.paper.slug
    sections = ctx.cleaned.sections if ctx.cleaned else []
    verdicts = {v: sum(1 for s in sents if llm.verdict_of(s.annotations.get("causal")) == v)
                for v in ("yes", "maybe", "no")}
    extracted = [s for s in sents if s.annotations.get("extract")]
    all_claims = pipeline.sentence_claims(sents)
    by_source: dict[str, int] = {}
    for c in all_claims:
        by_source[c.get("source") or "?"] = by_source.get(c.get("source") or "?", 0) + 1
    ex_edges = [e for e in graph["edges"] if e.get("original_sentence") == ex.text]
    model = (info.get("extract") or {}).get("model", "?")
    run_name = run.name
    out: list[dict[str, Any]] = []

    def add(key, group, title, kind, what, why, body, numbers=None):
        out.append({"key": key, "group": group, "title": title, "kind": kind, "what": what, "why": why,
                    "body": body, "numbers": numbers or []})

    # --- overview
    flow = "".join(
        f'<li class="{s["kind"]}"><a href="#{s["key"]}">{escape(s["title"])}</a></li>' for s in [
            {"key": k, "title": t, "kind": kd} for k, t, kd in (
                ("register", "register", "code"), ("clean", "clean", "code"), ("cite", "cite", "code"),
                ("segment", "segment", "code"), ("species", "species", "code"), ("causal", "causal", "llm"),
                ("filter", "filter (parked)", "parked"), ("extract", "extract", "llm"), ("card", "card", "llm"),
                ("details", "details", "llm"), ("ground", "ground", "code"), ("build", "build", "code"))])
    add("overview", "", "Overview", "info",
        "ecolink turns restoration-ecology papers into causal knowledge graphs in the Causal Mosaic (CAMO) "
        "schema: nodes are ecological variables, edges are the causal claims the authors make, each with "
        "its source sentence.",
        ["Cheap deterministic steps first; a language model only where reading the language is needed.",
         "Each LLM stage has one job, so a rejection or a wrong answer is visible with its stage and reason, "
         "and each prompt can be changed and measured on its own.",
         "Everything the model says is stored per sentence in <code>&lt;slug&gt;.claims.json</code>, the "
         "audit trail; the CAMO graph is a projection of it made by code.",
         "Recall first: stage 1 and extract are generous; precision is meant to come later (the parked "
         "filter can only remove claims).",
         "Prompt examples are invented, never taken from an evaluation paper, so scores on the gold paper "
         "are not inflated by leaked wording."],
        f'<ol class="flow">{flow}</ol>'
        f'<p class="legend"><span class="k code">no LLM</span><span class="k llm">LLM</span>'
        f'<span class="k parked">parked</span></p>'
        + facts([("Example paper", f"{escape(slug)}: {escape(ctx.paper.metadata.get('title') or '')}"),
                 ("Stored run", f"{code(str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run))} "
                                f"(model {escape(model)})"),
                 ("Followed sentence", f"{code(ex.id)} {escape(ex.text)}")])
        + '<p class="muted">Prompts on every tab are the current code. Stored replies come from the run above '
          'and may predate the latest prompt edits; tabs say where that matters.</p>')

    # --- register
    add("register", "Preprocessing", "register", "code",
        "Gives the paper a stable document ID and records it in the shared ID table.",
        ["IDs are derived from the DOI or slug and stored in <code>out/docids.json</code>, so the same paper "
         "keeps the same ID across runs and citations to corpus papers resolve to it.",
         "Every sentence ID starts with this document ID, which is what lets any edge be traced back."],
        facts([("Code", code("doctable.py") + ", " + code("pipeline.Register")),
               ("This paper", code(ctx.doc_id or "?"))]))

    # --- clean
    kinds: dict[str, int] = {}
    for sec in sections:
        kinds[sec.kind or "untyped"] = kinds.get(sec.kind or "untyped", 0) + 1
    add("clean", "Preprocessing", "clean", "code",
        "Turns the PDF-converted markdown into numbered sections of prose and splits off the reference list.",
        ["The corpus was converted from PDF, so it carries page breaks, figure and table text and split "
         "citations; those are removed or rejoined here, before any model sees the text.",
         "Sections are numbered in file order and typed (abstract, methods, results, discussion...), which "
         "later stages use as context and the card uses to find the methods.",
         "The reference list is kept raw for the cite stage and excluded from species finding."],
        facts([("Code", code("textclean.py")),
               ("Sections", f"{len(sections)} ({', '.join(f'{v} {k}' for k, v in kinds.items())})")]))

    # --- cite
    add("cite", "Preprocessing", "cite", "code",
        "Parses the reference list and rewrites in-text citations as <code>doc:&lt;id&gt;</code>.",
        ["Citations stay in the sentence text on purpose: they are the extract model's main clue that a "
         "claim belongs to cited work rather than this study.",
         "Resolved IDs let cited claims be linked to the cited paper's own graph later."],
        facts([("Code", code("citations.py")),
               ("References parsed", str(info.get("references", "?"))),
               ("Unresolved citations", str(len(info.get("unresolved_citations") or [])))]))

    # --- segment
    add("segment", "Preprocessing", "segment", "code",
        "Splits each section into sentences with IDs <code>&lt;doc-id&gt;-&lt;section&gt;-&lt;n&gt;</code>.",
        ["The sentence is the unit every later stage reads and every edge points back to; the human gold and "
         "the hand-annotation form use the same IDs, so scoring can align exactly."],
        facts([("Code", code("segment.py")), ("Sentences", str(len(sents))),
               ("Followed sentence", f"{code(ex.id)} section {ex.section} ({escape(ex.section_title)})")]))

    # --- species
    sp_rows = "".join(f"<tr><td><i>{escape(s['name'])}</i></td><td>{escape(s.get('abbrev') or '')}</td>"
                      f"<td>{escape(s.get('curie') or 'not found')}</td></tr>" for s in ctx.species)
    add("species", "Preprocessing", "species", "code",
        "Finds the species the paper names and looks each up in NCBITaxon. Runs before any LLM stage.",
        ["Runs early so the extract and details prompts can list the species: the model then writes every "
         "species by its full name, so one species does not become several nodes ('S. canadensis', "
         "'Sanguinaria canadensis', 'bloodroot'). On Murphy this cut abbreviated entities from 182 to 0 and "
         "species spellings from 11 to 6.",
         "Only an exact, unique label match in NCBITaxon (via EBI's OLS4) gives an ID: a wrong ID is worse "
         "than none. Answers are cached.",
         "Italics closed mid-word by the PDF conversion ('*Claytonia vir*ginica') are joined only when the "
         "full name is spelled out elsewhere in the paper; otherwise a missing space ('*Cytisus "
         "scoparius*in') would be glued onto the name."],
        facts([("Code", code("taxa.py") + ", " + code("pipeline.Species"))])
        + f'<table><tr><th>species</th><th>abbreviation</th><th>NCBITaxon</th></tr>{sp_rows}</table>'
        + fold("What the details prompt receives", pre(llm.species_block(ctx.species).strip())))

    # --- causal
    yes_or_no = sents
    cbatch = batch_of(yes_or_no, ex, 12)
    cprompt = llm.causal_prompt([s.text for s in cbatch])
    creply = {"results": [{"n": i + 1, **(s.annotations.get("causal") or {})} for i, s in enumerate(cbatch)]}
    exc = ex.annotations.get("causal") or {}
    add("causal", "LLM stages", "causal (stage 1)", "llm",
        "Reads every sentence and answers yes, maybe or no: does it state a causal claim? Gives the words "
        "that carry the claim as cues.",
        ["Deliberately simple and generous (recall first): it decides only whether a sentence is worth "
         "extracting from. Cause and effect are left to extract, so this prompt stays short and cheap.",
         "<b>maybe</b> exists for sentences careful annotators could disagree on (co-occurrence without "
         "stated influence, a method's intended purpose).",
         "One filtering rule beyond that: claims about the study itself (design, sampling, statistical power) "
         "are no.",
         "The cues are its reasoning made visible: they show which words it read as causal, which helps "
         "judge a verdict without rerunning it.",
         "Batches of 12 sentences; the reply is forced to a JSON schema, so it always parses."],
        facts([("Code", code("llm.CAUSAL_SYSTEM") + ", " + code("pipeline.DetectCausal")),
               ("On this paper", f"{verdicts['yes']} yes, {verdicts['maybe']} maybe, {verdicts['no']} no "
                                 f"of {len(sents)} sentences"),
               ("Followed sentence", f"<b>{escape(str(exc.get('verdict')))}</b>, cues: "
                                     f"{escape(', '.join(exc.get('cues') or []) or '-')}")])
        + fold("System prompt", pre(llm.CAUSAL_SYSTEM, "prompt"), True, tokens(llm.CAUSAL_SYSTEM))
        + fold("JSON schema", pre(json.dumps(llm.CAUSAL_SCHEMA, indent=1)))
        + fold(f"User message: the batch holding the followed sentence ({len(cbatch)} sentences)",
               pre(cprompt), note=tokens(cprompt))
        + fold("Stored result for that batch (parsed)", pre(json.dumps(creply, indent=1, ensure_ascii=False)),
               note=f"from {run_name}"))

    # --- filter
    add("filter", "LLM stages", "filter (parked)", "parked",
        "Would check each yes/maybe sentence's claim against CAMO's node test and label its source. "
        "Off by default; runs only with <code>ecolink run --filter</code>.",
        ["Parked because its prompt was revised after reading the gold paper's misses, so its gain on that "
         "paper says little about the corpus (overfitting).",
         "A first version also re-decided stage 1's question and rejected null results and treatment "
         "contrasts that stage 1 rightly counts; a later stage must not re-judge an earlier one without its "
         "definition.",
         "It can only remove sentences, so it can raise precision but never recall; it comes back once "
         "recall stops improving. A failed filter batch keeps its sentences.",
         "The tuned prompt edits are kept in <code>notes/tuned-prompts.patch</code>."],
        facts([("Code", code("llm.FILTER_SYSTEM") + ", " + code("pipeline.FilterClaims"))])
        + fold("System prompt (untuned version in the code)", pre(llm.FILTER_SYSTEM, "prompt"),
               note=tokens(llm.FILTER_SYSTEM))
        + fold("JSON schema", pre(json.dumps(llm.FILTER_SCHEMA, indent=1))))

    # --- extract
    xsel = [s for s in sents if s.annotations.get("extract") is not None]
    xbatch = batch_of(xsel, ex, 6)
    xprompt = llm.extract_prompt(pipeline.context_items(ctx, xbatch))
    xreply = {"results": [{"n": i + 1, "claims": [{k: v for k, v in c.items() if k != "id"}
                                                  for c in (s.annotations["extract"].get("claims") or [])]}
                          for i, s in enumerate(xbatch)]}
    add("extract", "LLM stages", "extract (stage 3)", "llm",
        "For every yes/maybe sentence, writes each causal claim as structured data: cause and effect (entity, "
        "type, measured attribute, change), predicate, negation, causal language, hedge, amount, levels, "
        "condition, compared_to and source (this_study, cited_work, background).",
        ["One job: the arrows. Evidence, statistics and mechanism belong to the details stage.",
         "Context per sentence is its section title and the sentence before, labelled as context only, so "
         "pronouns resolve without claims being taken from the neighbour.",
         "Source is labelled per claim instead of dropping cited sentences beforehand: one sentence can mix "
         "the authors' result with a cited one. Only this_study claims reach the graph.",
         "Amount, condition and comparison have their own fields; before they existed the model folded them "
         "into entity names ('S. canadensis at high density'), which split one variable into many nodes.",
         "Attribute rule: an attribute is given only if the sentence names it. Without the rule the model "
         "invented generic attributes ('abundance') for about half of all claims.",
         "Dose splitting is code, not prompt: the model lists the levels the sentence names (<code>levels"
         "</code>) and <code>llm.split_levels</code> makes one claim per level. Asking the model to split "
         "made it split every listed number (Murphy precision .89 to .52).",
         "No species list here: it cost Qwen about 8 Murphy gold edges, and the ground stage writes "
         "abbreviated species out in code. The details stage still gets the list."],
        facts([("Code", code("llm.EXTRACT_SYSTEM") + ", " + code("pipeline.ExtractClaims")),
               ("On this paper", f"{len(all_claims)} claims from {len(extracted)} sentences: "
                                 + ", ".join(f"{v} {k}" for k, v in sorted(by_source.items()))),
               ("Followed sentence", f"{len(ex.annotations['extract'].get('claims') or [])} claims")])
        + fold("System prompt", pre(llm.EXTRACT_SYSTEM, "prompt"), True, tokens(llm.EXTRACT_SYSTEM))
        + fold("JSON schema", pre(json.dumps(llm.EXTRACT_SCHEMA, indent=1)))
        + fold(f"User message: the batch holding the followed sentence ({len(xbatch)} sentences)",
               pre(xprompt), note=tokens(xprompt))
        + fold("Stored reply for that batch (parsed)", pre(json.dumps(xreply, indent=1, ensure_ascii=False)),
               note=f"from {run_name}"))

    # --- card
    card_info = ctx.info.get("card") or {}
    ctext = pipeline.card_text(sents)
    cardprompt = llm.card_prompt(ctx.paper.title, ctext)
    shown = cardprompt if len(cardprompt) < 3000 else cardprompt[:3000] + "\n[... cut here on this page ...]"
    add("card", "LLM stages", "card (once per paper)", "llm",
        "Reads the title, abstract and methods once and gives the study design (a CAMO evidence type), a "
        "one-line design summary and the ecosystem (IUCN Global Ecosystem Typology).",
        ["A claim's evidence type is usually stated in the Methods, pages away from the claim, so the design "
         "is read once per paper and handed to every details call instead of being guessed per sentence.",
         "The design is also the fallback evidence type for claims whose details give none.",
         "The ecosystem is a property of the study, not of a sentence, so it is asked here once and written "
         "to every edge's ecosystem_context."],
        facts([("Code", code("llm.CARD_SYSTEM") + ", " + code("pipeline.StudyCard")),
               ("Stored card", pre(json.dumps(card_info.get("card"), indent=1, ensure_ascii=False))
                if card_info else "none in this run")])
        + fold("System prompt", pre(llm.CARD_SYSTEM, "prompt"), True, tokens(llm.CARD_SYSTEM))
        + fold("JSON schema", pre(json.dumps(llm.CARD_SCHEMA, indent=1)))
        + fold("User message (title, abstract and methods)", pre(shown), note=tokens(cardprompt)))

    # --- details
    dsel = [s for s in sents if pipeline.study_claims(s)]
    dbatch = batch_of(dsel, ex, 4)
    dcard = (ctx.info.get("card") or {}).get("card")
    dprompt = llm.details_prompt(dcard, [(*item, pipeline.study_claims(s)) for item, s in
                                         zip(pipeline.context_items(ctx, dbatch), dbatch)], ctx.species)
    dreply = {"results": [{"n": i + 1, "details": (s.annotations.get("details") or {}).get("details")}
                          for i, s in enumerate(dbatch)]}
    with_med = sum(1 for c in all_claims if (c.get("details") or {}).get("mediator"))
    add("details", "LLM stages", "details (stage 4)", "llm",
        "For every this_study claim, fills the rest of CAMO's edge slots: mechanism (mediator, pathway), "
        "evidence type, comparator, dose level, significance, analysis method, scope and philosophical "
        "accounts, plus, only when the sentence states them, dose numbers, P value, effect size, "
        "dose-response shape, timing, moderator, geographic and temporal scope, and how the cause is framed "
        "(sole or contributing, proximate or distal, necessity, sufficiency, reversibility...).",
        ["Runs after extract and never adds or changes claims: the claims are listed and numbered, the model "
         "only describes them. So extract's recall is not touched by this stage.",
         "Only this_study claims are sent; the others never reach the graph.",
         "Rarely stated slots are optional keys left out when the sentence is silent. Required nulls for "
         "every one would roughly double the reply length, and long replies are the main cost and the main "
         "cause of cut-off batches.",
         "'Never guess' is explicit for the mechanism: a mediator only when the sentence names one.",
         "The model picks from the schema's own vocabularies; code (<code>camo.detail_slots</code>) turns "
         "the answers into CAMO, so a schema change is a code change, not a prompt rewrite.",
         "Deliberately not asked: certainty_grade (a GRADE judgement over a body of evidence, not one "
         "sentence) and fcm_weight (derived for rendering)."],
        facts([("Code", code("llm.DETAILS_SYSTEM") + ", " + code("pipeline.Details") + ", "
                + code("camo.detail_slots")),
               ("On this paper", f"{(info.get('details') or {}).get('claims_with_details', '?')} of "
                                 f"{(info.get('details') or {}).get('claims', '?')} this_study claims got details, "
                                 f"{with_med} with a mediator")])
        + fold("System prompt", pre(llm.DETAILS_SYSTEM, "prompt"), True, tokens(llm.DETAILS_SYSTEM))
        + fold("JSON schema", pre(json.dumps(llm.DETAILS_SCHEMA, indent=1)))
        + fold(f"User message: the batch holding the followed sentence ({len(dbatch)} sentences)",
               pre(dprompt), note=tokens(dprompt))
        + fold("Stored reply for that batch (parsed)", pre(json.dumps(dreply, indent=1, ensure_ascii=False)),
               note=f"from {run_name}; may predate the optional keys"))

    # --- ground
    onto = info.get("ontology") or {}
    ents = onto.get("entities") or {}
    changed = [(raw, e) for raw, e in ents.items() if e.get("term") or e.get("name") != raw][:15]
    rows = "".join(f"<tr><td>{escape(raw)}</td><td>{escape(e['name'])}</td><td>{escape(e.get('term') or '')}"
                   f"</td></tr>" for raw, e in changed)
    add("ground", "After the model", "ground", "code",
        "Writes abbreviated species out in full in every entity, mediator and moderator, and gives an entity "
        "that is exactly a listed species its NCBITaxon ID.",
        ["Strict on purpose: 'competition with S. canadensis' keeps its text; only an entity that is the "
         "species gets the species' ID. Tagging every mention would merge different variables into one node.",
         "Plain code, re-run every time (it reads the species stage's list), so <code>--reuse "
         "causal,extract</code> rebuilds names and IDs with no model calls.",
         "Other entity types (soil properties, interventions) keep their text for now."],
        facts([("Code", code("pipeline.Ground") + ", " + code("taxa.expand / taxa.ground")),
               ("On this paper", f"{onto.get('grounded', '?')} of {len(ents)} entity names got an ID")])
        + (f'<table><tr><th>as extracted</th><th>name in graph</th><th>ID</th></tr>{rows}</table>'
           if rows else ""))

    # --- build
    b = info.get("build") or {}
    add("build", "After the model", "build", "code",
        "Projects the this_study claims into the CAMO graph: nodes merged per paper, one edge per claim with "
        "its source sentence, details mapped to edge slots.",
        ["Nodes merge on entity + attribute + change + type, so the same variable from different sentences "
         "is one node.",
         "Schema rules the model sometimes breaks are fixed here, toward the weaker claim, and noted on the "
         "edge (e.g. 'associated_with' cannot carry direct causal language).",
         "Mediators and moderators become their own nodes, referenced from the edge.",
         "The output validates against CAMO 0.10.0 with linkml-validate."],
        facts([("Code", code("camo.build_graph")),
               ("On this paper", f"{b.get('this_study', '?')} this_study claims, {b.get('nodes', '?')} nodes, "
                                 f"{b.get('edges', '?')} edges; skipped {escape(json.dumps(b.get('skipped')))}")])
        + fold(f"CAMO edges from the followed sentence ({len(ex_edges)})",
               pre(yaml.safe_dump(ex_edges, sort_keys=False, allow_unicode=True)), True, f"from {run_name}"))
    out.append(score_tab(slug, run))
    return out


# ------------------------------------------------------------------ score tab
def pct(n: int, d: int) -> str:
    return f"{n}/{d} = {n / d:.2f}" if d else "-"


def bop_summary(ref: Path, graph_path: Path, slug: str) -> dict[str, Any] | None:
    return bop.summary(bop.score_files(ref, graph_path, slug)) if bop else None


def score_tab(slug: str, run: Path) -> dict[str, Any]:
    found = annotations.find_reference(slug)
    claims_path = run / slug / f"{slug}.claims.json"
    graph_path = run / slug / f"{slug}.camo.yaml"
    why = [
        "<b>Our scorer</b> (<code>ecolink score</code>, <code>score.py</code>): each reference finding is "
        "aligned to one run sentence by word overlap, and only that sentence's this_study claims can match "
        "it. An edge matches when the causes share a content word and the effects share at least half of "
        "the smaller side's content words, after expanding abbreviations, mapping chemical names to formulas "
        "and stripping suffixes. Greedy one-to-one pairing. Precision counts run edges on reference "
        "sentences only, because the reference does not annotate every claim in the paper.",
        "<b>birdOfPray's scorer</b> (<code>tools/scorer_birdofpray.py</code>, copied unchanged): the whole "
        "paper at once, no sentence alignment. <i>Loose</i>: cause and effect entities agree and both or "
        "neither are null results. <i>Standard</i>: loose plus the effect's measured attribute is similar "
        "and directions are not opposite. <i>Strict</i>: standard plus the same direction. One-to-one "
        "Hungarian pairing; precision counts every edge in the graph. <i>Collapse</i> merges repeated arrows "
        "(dose splits) first.",
        "The two answer different questions: ours asks whether we found what the annotator found in the "
        "same sentence; theirs also asks whether we named the measured attribute their way, and penalises "
        "claims the annotator left out.",
        "Murphy (YKQQZV93) is the only human annotation. Silver files were written by Claude: a score "
        "against them is agreement, not accuracy.",
        "Word matching makes our numbers approximate: use them for before/after comparisons on the same "
        "paper, and look at the missed and extra edges below before trusting a change of 1-3 edges "
        "(normal run-to-run variation).",
    ]
    if not found or not claims_path.is_file():
        return {"key": "score", "group": "Evaluation", "title": "score", "kind": "eval",
                "what": "Compares the run with the paper's reference annotation.", "why": why,
                "body": '<p class="muted">No reference annotation or no run for this paper.</p>'}
    kind, ref = found
    sc = score.score(slug, claims_path)
    assert sc is not None  # a reference exists, checked above
    s = sc.summary()
    rows = [("Reference", f"{code(str(ref))} ({escape(kind)}: "
                          f"{'human' if kind == 'gold' else 'machine-made, not human'}), {s['findings']} findings, "
                          f"{s['reference_edges']} edges"),
            ("Stage 1 on reference sentences", f"{s['sentences_yes']} yes, {s['sentences_maybe']} maybe of "
                                               f"{s['findings']}"),
            ("Recall (ours)", f"<b>{pct(s['matched'], s['reference_edges'])}</b>"),
            ("Precision (ours)", f"<b>{pct(s['matched'], s['run_edges_on_reference_sentences'])}</b> "
                                 "<span class=muted>run edges on reference sentences</span>"),
            ("Agreement on matched edges", f"change {s['change_agreement']}, negation {s['negation_agreement']}")]
    body = facts(rows)
    slots = sc.slots()
    if any(v["total"] for v in slots.values()):
        srows = "".join(f"<tr><td>{escape(k)}</td><td>{v['agree']}/{v['total']}</td><td>"
                        f"{escape(', '.join(f'{a} x{n}' for a, n in v['confusions'].items()))}</td></tr>"
                        for k, v in slots.items())
        body += ("<h4>Details on matched edges</h4><table><tr><th>slot</th><th>agree</th>"
                 f"<th>common disagreements (reference -> run)</th></tr>{srows}</table>")
    b = bop_summary(ref, graph_path, slug)
    if b:
        brows = "".join(
            f"<tr><td>{mode}</td><td>{lv}</td><td>{pct(b[mode][lv]['tp'], b[mode]['gold_edges'])}</td>"
            f"<td>{pct(b[mode][lv]['tp'], b[mode]['pred_edges'])}</td><td>{b[mode][lv]['f1']:.2f}</td></tr>"
            for mode in ("raw", "collapse") for lv in ("loose", "standard", "strict"))
        body += ("<h4>birdOfPray scorer</h4><table><tr><th>mode</th><th>level</th><th>recall</th>"
                 f"<th>precision</th><th>F1</th></tr>{brows}</table>")
    else:
        body += '<p class="muted">birdOfPray scorer skipped: run this script with --with numpy --with scipy.</p>'
    frows = "".join(
        f"<tr><td>{escape(f.finding_id)}</td><td>{code(str(f.sentence_id).split('-', 1)[-1])}</td>"
        f"<td>{escape(str(f.verdict))}</td><td>{len(f.reference)}</td><td>{len(f.pairs)}</td><td>{len(f.run)}</td>"
        "</tr>" for f in sc.findings)
    body += ("<h4>Per finding</h4><table><tr><th>finding</th><th>sentence</th><th>stage 1</th>"
             f"<th>reference edges</th><th>matched</th><th>run edges</th></tr>{frows}</table>")
    short = len(score.report(sc).split("\n"))  # summary lines; the verbose part comes after them
    verbose = "\n".join(score.report(sc, verbose=True).split("\n")[short:])
    body += fold("Every reference and run edge (+ matched, - missed, ? extra run edge)", pre(verbose))
    body += compare_designs(slug, ref, run)
    return {"key": "score", "group": "Evaluation", "title": "score", "kind": "eval",
            "what": "Compares this run's graph with the paper's reference annotation, with two scorers, "
                    "and lists every matched, missed and extra edge.",
            "why": why, "body": body}


def compare_designs(slug: str, ref: Path, current: Path) -> str:
    """Every stored design in results/runs that has this paper, scored the same way."""
    rows = []
    paths = sorted({p.parent.parent for p in (ROOT / "results" / "runs").glob(f"*/{slug}/{slug}.claims.json")}
                   | {current})
    for d in paths:
        cp, gp = d / slug / f"{slug}.claims.json", d / slug / f"{slug}.camo.yaml"
        if not (cp.is_file() and gp.is_file()):
            continue
        try:
            sc = score.score(slug, cp)
            if sc is None:
                continue
            s = sc.summary()
            b = bop_summary(ref, gp, slug)
        except Exception as exc:  # noqa: BLE001  (an old run format should not break the page)
            rows.append(f"<tr><td>{escape(d.name)}</td><td colspan=4>not scored: {escape(str(exc))}</td></tr>")
            continue
        mark = " class=cur" if d.resolve() == current.resolve() else ""
        std = (f"{b['raw']['standard']['recall']:.2f} / {b['raw']['standard']['precision']:.2f} / "
               f"{b['raw']['standard']['f1']:.2f}") if b else "-"
        rows.append(f"<tr{mark}><td>{escape(d.name)}</td><td>{s['matched']}/{s['reference_edges']}</td>"
                    f"<td>{s['recall']:.2f}</td><td>{s['precision']:.2f}</td><td>{std}</td></tr>")
    return ("<h4>All stored designs on this paper</h4><p class=muted>results/runs/&lt;design&gt;; the highlighted "
            "row is this page's run. Designs differ in model, provider and prompt: see results/&lt;design&gt;.md "
            "before comparing.</p><table><tr><th>design</th><th>matched</th><th>recall</th><th>precision</th>"
            f"<th>birdOfPray standard R / P / F1</th></tr>{''.join(rows)}</table>")


# ------------------------------------------------------------------ page
CSS = """
:root{--ink:#1f2421;--muted:#66706a;--line:#e3e6e3;--bg:#fbfbf9;--side:#f2f3ef;--accent:#2f6b4f;
--llm:#2f6b4f;--code:#5b6470;--parked:#a26b1d;--mono:ui-monospace,"JetBrains Mono","SFMono-Regular",Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;font:15px/1.55 "Source Sans 3","Segoe UI",system-ui,sans-serif;color:var(--ink);background:var(--bg)}
.wrap{display:grid;grid-template-columns:240px 1fr;min-height:100vh}
nav{background:var(--side);border-right:1px solid var(--line);padding:22px 0;position:sticky;top:0;height:100vh;
overflow:auto}
nav h1{font-size:17px;margin:0 20px 2px;letter-spacing:.01em}
nav .sub{font-size:12px;color:var(--muted);margin:0 20px 18px}
nav h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:16px 20px 4px;
font-weight:600}
nav a{display:flex;align-items:center;gap:8px;padding:7px 20px;color:var(--ink);text-decoration:none;
font-size:14px;min-height:34px}
nav a:hover{background:#e7e9e3}
nav a[aria-selected=true]{background:#fff;font-weight:600;box-shadow:inset 3px 0 0 var(--accent)}
nav a:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.dot{width:8px;height:8px;border-radius:50%;flex:none;background:var(--code)}
.dot.llm{background:var(--llm)}.dot.parked{background:var(--parked)}.dot.info{background:transparent;border:1px solid var(--muted)}
.dot.eval{background:#7a5c99}.kind.eval{color:#7a5c99}
h4{font-size:15px;margin:22px 0 6px}
tr.cur td{background:#eef5f0;font-weight:600}
main{padding:34px 48px 80px;max-width:1080px}
section{display:none}section.on{display:block}
.kind{display:inline-block;font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:600;
color:var(--code);margin-bottom:6px}
.kind.llm{color:var(--llm)}.kind.parked{color:var(--parked)}
h2.title{font-size:28px;margin:0 0 10px;font-weight:650;letter-spacing:-.01em}
.what{font-size:17px;max-width:70ch;margin:0 0 22px;text-wrap:pretty}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin:28px 0 8px}
ul{padding-left:20px;margin:0;max-width:78ch}li{margin:5px 0}
.facts{display:grid;grid-template-columns:170px 1fr;gap:6px 16px;margin:8px 0 14px}
.facts dt{color:var(--muted);font-size:13px;padding-top:2px}.facts dd{margin:0}
.facts dd pre{margin:0}
details{border:1px solid var(--line);border-radius:6px;background:#fff;margin:10px 0}
summary{cursor:pointer;padding:9px 14px;font-weight:600;font-size:14px}
summary .note{font-weight:400;color:var(--muted);margin-left:8px;font-size:12px}
details pre{margin:0;border-top:1px solid var(--line);border-radius:0 0 6px 6px}
pre{font:12.5px/1.5 var(--mono);background:#f6f7f4;padding:12px 14px;overflow:auto;white-space:pre-wrap;
word-break:break-word;max-height:560px;border-radius:6px}
pre.prompt{background:#f3f6f2}
code{font:13px var(--mono);background:#eef0ec;padding:1px 4px;border-radius:3px}
table{border-collapse:collapse;margin:8px 0;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:5px 14px 5px 0;text-align:left;vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600}
.muted{color:var(--muted);font-size:13px}
ol.flow{display:flex;flex-wrap:wrap;gap:6px;list-style:none;padding:0;margin:8px 0 4px;counter-reset:s}
ol.flow li{counter-increment:s}
ol.flow a{display:block;padding:6px 10px;border:1px solid var(--line);border-radius:5px;background:#fff;
color:var(--ink);text-decoration:none;font-size:13px}
ol.flow a::before{content:counter(s) ". ";color:var(--muted)}
ol.flow li.llm a{border-color:#b9d2c3;background:#eef5f0}
ol.flow li.parked a{border-style:dashed;border-color:#d9bf98;color:var(--parked)}
ol.flow li:not(:last-child)::after{content:"→";color:var(--muted);margin-left:6px}
ol.flow li{display:flex;align-items:center}
.legend{font-size:12px;color:var(--muted)}.legend .k{margin-right:14px}
.legend .k::before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;
vertical-align:-1px;border:1px solid var(--line);background:#fff}
.legend .k.llm::before{background:#eef5f0;border-color:#b9d2c3}.legend .k.parked::before{border:1px dashed #d9bf98}
@media (max-width:820px){.wrap{grid-template-columns:1fr}nav{position:static;height:auto}main{padding:24px 18px}
.facts{grid-template-columns:1fr}}
"""

JS = """
const tabs=[...document.querySelectorAll('nav a[data-k]')];
function show(k){if(!document.getElementById(k))k='overview';
 document.querySelectorAll('main section').forEach(s=>s.classList.toggle('on',s.id===k));
 tabs.forEach(a=>a.setAttribute('aria-selected',a.dataset.k===k));window.scrollTo(0,0);}
window.addEventListener('hashchange',()=>show(location.hash.slice(1)));
document.addEventListener('keydown',e=>{if(!['ArrowDown','ArrowUp'].includes(e.key)||e.target.tagName==='SUMMARY')return;
 const i=tabs.findIndex(a=>a.getAttribute('aria-selected')==='true');const j=i+(e.key==='ArrowDown'?1:-1);
 if(tabs[j]){e.preventDefault();location.hash=tabs[j].dataset.k;tabs[j].focus();}});
show(location.hash.slice(1));
"""


def render(items: list[dict[str, Any]], slug: str) -> str:
    nav, groups = [], {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    for group, its in groups.items():
        if group:
            nav.append(f"<h2>{escape(group)}</h2>")
        for it in its:
            nav.append(f'<a href="#{it["key"]}" data-k="{it["key"]}" role="tab"><span class="dot {it["kind"]}">'
                       f'</span>{escape(it["title"])}</a>')
    label = {"llm": "LLM stage", "code": "No LLM", "parked": "LLM stage, parked", "info": "Pipeline",
             "eval": "Evaluation"}
    secs = []
    for it in items:
        secs.append(f'<section id="{it["key"]}" role="tabpanel"><div class="kind {it["kind"]}">'
                    f'{label[it["kind"]]}</div><h2 class="title">{escape(it["title"])}</h2>'
                    f'<p class="what">{it["what"]}</p><h3>Why it works this way</h3>{bullets(it["why"])}'
                    f'<h3>{ {"overview": "Stages", "score": "Scores for this run"}.get(it["key"], "In the code and on the example paper")}</h3>'
                    f'{it["body"]}</section>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>ecolink pipeline</title><style>{CSS}</style>'
            f'</head><body><div class="wrap"><nav role="tablist"><h1>ecolink pipeline</h1><p class="sub">'
            f'example paper {escape(slug)}</p>{"".join(nav)}</nav><main>{"".join(secs)}</main></div>'
            f'<script>{JS}</script></body></html>')


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--slug", default="YKQQZV93")
    ap.add_argument("--run", type=Path, default=ROOT / "results" / "runs" / "details-qwen")
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "out" / "pipeline.html")
    a = ap.parse_args()
    run = a.run.resolve()
    ctx, claims, graph = load_context(a.slug, run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(stages(ctx, claims, graph, run), a.slug), encoding="utf-8")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
