"""Paper -> CAMO graph pipeline.

A pipeline is an ordered list of stages. Each stage reads the shared
`Context` (the paper, the document table, the sentences and the graph built
so far) and adds to it. The graph starts as an empty CAMO CausalGraph seeded
with the paper's bibliographic metadata.

`extraction_pipeline()` is what `ecolink run` uses:

    register     give the paper a document ID in the shared document table
    clean        markdown -> numbered sections of prose; split off the references
    cite         parse the reference list, rewrite in-text citations as doc IDs
    segment      split into sentences with IDs <doc-id>-<section>-<sentence>
    species      no LLM: the species the paper names, with their abbreviations and
                 NCBITaxon IDs (see `taxa`). Runs before the LLM stages so the details
                 prompt can list them; ground uses them to write species out in full
    causal       LLM pass 1: does each sentence contain a causal claim? (yes / maybe / no)
    filter       (parked, TODO; only with filter=True) LLM pass 2 on the yes/maybe
                 sentences: keep the claim if both ends name an identifiable thing
    extract      LLM pass 3, on the yes/maybe sentences (minus any the filter
                 rejected): every claim as cause -> effect, with entity type,
                 measured attribute, change, predicate, negation, hedging and
                 source (this_study / cited_work / background)
    card         LLM, one call per paper: the study design (evidence type) from the
                 abstract and methods
    details      LLM pass 4, on the sentences with this_study claims: per claim the
                 mechanism (mediator, pathway), evidence type, comparator type, dose
                 level, statistics, scope and philosophical accounts
    ground       no LLM: each extracted entity (and mediator, moderator) gets a display name with abbreviated
                 species written out, and a CURIE when it is exactly a species
    build        no LLM: project the this_study claims into CAMO nodes and edges
                 (see `camo.build_graph`)

LLM stages can reuse results stored in an earlier claims file (`Context.prior`)
for the stages named in `Context.reuse`, so a prompt change in one stage only
re-runs that stage.

Still to come: ontology IDs for non-taxon entities (entity_term holds the entity
text until then). `default_pipeline()` (used by `ecolink graph`) has no
stages, so it yields an empty graph.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from ecolink import camo, llm, taxa, textclean
from ecolink.citations import Citations, parse_references
from ecolink.corpus import Paper
from ecolink.doctable import DocTable
from ecolink.segment import Sentence, segment


@dataclass
class Context:
    paper: Paper
    graph: camo.Graph
    log: list[str] = field(default_factory=list)
    doc_id: str | None = None
    table: DocTable | None = None
    cleaned: textclean.CleanDoc | None = None
    citations: Citations | None = None
    sentences: list[Sentence] = field(default_factory=list)
    species: list[dict[str, Any]] = field(default_factory=list)  # {name, abbrev, curie}, from the species stage
    info: dict[str, Any] = field(default_factory=dict)  # stage settings/stats for the intermediate file
    prior: dict[str, dict[str, Any]] = field(default_factory=dict)  # sentence id -> earlier claims-file entry
    reuse: frozenset[str] = frozenset()  # LLM stages whose results may be taken from `prior`
    prior_info: dict[str, Any] = field(default_factory=dict)  # earlier claims file's "pipeline" (paper-level stages)


class Stage(Protocol):
    name: str

    def run(self, ctx: Context) -> None: ...


@dataclass
class Pipeline:
    stages: list[Stage] = field(default_factory=list)
    table: DocTable | None = None
    prior: dict[str, dict[str, Any]] = field(default_factory=dict)
    reuse: frozenset[str] = frozenset()
    prior_info: dict[str, Any] = field(default_factory=dict)

    def run(self, paper: Paper) -> Context:
        ctx = Context(paper=paper, graph=camo.empty_graph(paper), table=self.table,
                      prior=self.prior, reuse=self.reuse, prior_info=self.prior_info)
        for stage in self.stages:
            stage.run(ctx)
            ctx.log.append(stage.name)
        return ctx


def default_pipeline() -> Pipeline:
    return Pipeline(stages=[])


# --- stages -------------------------------------------------------------------

class Register:
    name = "register"

    def run(self, ctx: Context) -> None:
        if ctx.table is None:
            ctx.table = DocTable()
        ctx.doc_id = ctx.table.register_paper(ctx.paper.slug, ctx.paper.metadata)
        ctx.graph["source_document"]["document_id"] = ctx.doc_id
        ctx.graph["source_documents"][0]["document_id"] = ctx.doc_id


class Clean:
    name = "clean"

    def run(self, ctx: Context) -> None:
        ctx.cleaned = textclean.clean(ctx.paper.text)


class Cite:
    name = "cite"

    def run(self, ctx: Context) -> None:
        assert ctx.cleaned is not None and ctx.table is not None and ctx.doc_id
        refs = parse_references(ctx.cleaned.references_raw)
        ctx.citations = Citations(ctx.table, ctx.doc_id, refs)
        for sec in ctx.cleaned.sections:
            sec.paragraphs = [ctx.citations.replace(p)[0] for p in sec.paragraphs]
        ctx.info["references"] = len(refs)
        ctx.info["unresolved_citations"] = sorted(set(ctx.citations.unresolved))


class Segment:
    name = "segment"

    def run(self, ctx: Context) -> None:
        assert ctx.cleaned is not None and ctx.doc_id
        ctx.sentences = segment(ctx.doc_id, ctx.cleaned.sections)


@dataclass
class Species:
    """No LLM: the species the paper names (body only), with NCBITaxon IDs.

    Runs before the LLM stages so the extract prompt can list them. Stored in
    ``ctx.species`` and ``ctx.info["ontology"] = {lookup, species: [{name, abbrev, curie}]}``;
    the ground stage adds the per-entity names and terms.
    """

    lookup: taxa.Lookup | None = None
    name: str = "species"

    def run(self, ctx: Context) -> None:
        text = ctx.paper.text
        refs = ctx.cleaned.references_raw if ctx.cleaned else ""
        if refs:
            text = text.replace(refs, "")  # species in reference titles are not the paper's
        ctx.species = taxa.legend(text, self.lookup, spelling=ctx.paper.text)  # refs count as spelling evidence
        ctx.info["ontology"] = {
            "lookup": "NCBITaxon via OLS4, exact unique label" if self.lookup else None,
            "species": ctx.species,
        }


Progress = Callable[[str, int, int], None]  # (stage name, batches done, batches total)


def batches(items: list, size: int) -> list[list]:
    return [items[i: i + size] for i in range(0, len(items), size)]


@dataclass
class LLMStage:
    """Shared machinery for per-sentence LLM stages.

    Sentences are sent `batch_size` at a time; `workers` batches run
    concurrently. A batch whose reply can't be parsed, or whose request times out
    or hits a server error, is retried once, then its sentences get
    `failed_result(error)` rather than a guess. Auth errors stop the run.
    Subclasses set `name`, `system`, `schema` and implement `select`, `prompt`,
    `parse`, `failed_result` and `succeeded`.
    """

    client: llm.ChatClient
    batch_size: int = 12
    workers: int = 4
    progress: Progress | None = None
    name: str = ""
    system: str = ""
    schema: dict[str, Any] | None = None

    def select(self, ctx: Context) -> list[Sentence]:
        return ctx.sentences

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        raise NotImplementedError

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def failed_result(self, error: str | None) -> dict[str, Any]:
        raise NotImplementedError

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        raise NotImplementedError

    def _call(self, prompt: str, n: int) -> list[dict[str, Any]]:
        error = None
        for _ in range(2):
            try:
                reply = self.client.complete(self.system, prompt, schema=self.schema)
                return self.parse(reply, n)
            except (ValueError, llm.LLMUnavailable) as exc:
                error = str(exc)
        return [self.failed_result(error) for _ in range(n)]

    def _reused(self, ctx: Context, sentence: Sentence) -> dict[str, Any] | None:
        if self.name not in ctx.reuse:
            return None
        old = ctx.prior.get(sentence.id)
        if old and old.get("text") == sentence.text and self.succeeded(old.get(self.name)):
            return old[self.name]
        return None

    def run(self, ctx: Context) -> None:
        todo, reused = [], 0
        for sentence in self.select(ctx):
            old = self._reused(ctx, sentence)
            if old is not None:
                sentence.annotations[self.name] = old
                reused += 1
            else:
                todo.append(sentence)
        groups = batches(todo, self.batch_size)
        prompts = [self.prompt(ctx, g) for g in groups]
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            for batch, results in zip(groups, pool.map(self._call, prompts, [len(g) for g in groups])):
                for sentence, result in zip(batch, results):
                    sentence.annotations[self.name] = result
                done += 1
                if self.progress:
                    self.progress(self.name, done, len(groups))
        ctx.info[self.name] = {"model": self.client.model, "sentence_batch_size": self.batch_size,
                               "batches": len(groups), "sentences": len(todo) + reused,
                               "reused": reused}
        if getattr(self.client, "base_url", None):  # which endpoint served it (Brine vs Regolo)
            ctx.info[self.name]["endpoint"] = self.client.base_url


@dataclass
class DetectCausal(LLMStage):
    """LLM pass 1: does each sentence contain a causal claim? Verdict yes / maybe / no.

    "maybe" marks sentences where human annotators could reasonably disagree.
    Failed batches get ``verdict: null`` with the error.
    """

    name: str = "causal"
    system: str = llm.CAUSAL_SYSTEM
    schema: dict[str, Any] | None = field(default_factory=lambda: llm.CAUSAL_SCHEMA)

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        return llm.causal_prompt([s.text for s in batch])

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        return llm.parse_causal_reply(reply, n)

    def failed_result(self, error: str | None) -> dict[str, Any]:
        return {"verdict": None, "cues": [], "error": error}

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        return llm.verdict_of(result) is not None


@dataclass
class FilterClaims(LLMStage):
    """LLM pass 2 on the yes/maybe sentences: is the claim specific enough for the graph?

    Each judged sentence gets ``filter: {keep, reason, source, cause, effect}``;
    ``reason`` is null when kept, else vague_cause / vague_effect /
    about_the_study (files from earlier prompt versions may also hold no_claim).
    It never re-judges whether there is a claim: that is stage 1's call. The section title and the previous sentence go in
    as context. Failed batches get ``keep: null`` with the error.
    """

    name: str = "filter"
    system: str = llm.FILTER_SYSTEM
    schema: dict[str, Any] | None = field(default_factory=lambda: llm.FILTER_SCHEMA)
    source_stage: str = "causal"

    def select(self, ctx: Context) -> list[Sentence]:
        return [s for s in ctx.sentences
                if llm.verdict_of(s.annotations.get(self.source_stage)) in ("yes", "maybe")]

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        return llm.filter_prompt(context_items(ctx, batch))

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        return llm.parse_filter_reply(reply, n)

    def failed_result(self, error: str | None) -> dict[str, Any]:
        return {"keep": None, "reason": None, "source": None, "cause": "", "effect": "", "error": error}

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        return bool(result) and isinstance(result.get("keep"), bool)


@dataclass
class ExtractClaims(LLMStage):
    """LLM pass 3 on the yes/maybe sentences: the claims, as cause -> effect.

    Each sentence gets ``extract: {claims: [...], dropped: k}``; ``dropped`` counts
    claims in the reply that had no cause or effect. Claim IDs are
    ``<sentence id>-c<k>``. Sentences the (optional) filter rejected are skipped.
    Failed batches get ``claims: null`` with the error.
    """

    name: str = "extract"
    system: str = llm.EXTRACT_SYSTEM
    schema: dict[str, Any] | None = field(default_factory=lambda: llm.EXTRACT_SCHEMA)
    source_stage: str = "causal"

    def select(self, ctx: Context) -> list[Sentence]:
        return [s for s in ctx.sentences
                if llm.verdict_of(s.annotations.get(self.source_stage)) in ("yes", "maybe")
                and (s.annotations.get("filter") or {}).get("keep") is not False]

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        return llm.extract_prompt(context_items(ctx, batch))

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        return llm.parse_extract_reply(reply, n)

    def failed_result(self, error: str | None) -> dict[str, Any]:
        return {"claims": None, "dropped": 0, "error": error}

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        return bool(result) and isinstance(result.get("claims"), list)

    def run(self, ctx: Context) -> None:
        super().run(ctx)
        for s in self.select(ctx):
            for k, claim in enumerate((s.annotations.get(self.name) or {}).get("claims") or [], 1):
                claim["id"] = f"{s.id}-c{k}"


def card_text(sentences: list[Sentence]) -> str:
    """Abstract and methods, for the study card: abstract and methods sections, plus untyped
    sections ("Variables measured", "Analyses") between the first methods section and the
    first results or discussion section."""
    keep, in_methods = [], False
    for s in sentences:
        kind = s.section_kind
        if kind == "methods":
            in_methods = True
        elif kind in ("results", "discussion", "conclusion"):
            in_methods = False
        if kind in ("abstract", "methods") or (kind is None and in_methods):
            keep.append(s.text)
    return " ".join(keep)


@dataclass
class StudyCard:
    """LLM, once per paper: the study design (a CAMO evidence type) and a one-line summary.

    ``ctx.info["card"] = {model, card: {study_design, design_summary}, reused}``; a failed call
    gives ``card: null`` with the error, and the details stage then runs without a design.
    The details stage shows the card to the model, and the builder uses its design as the
    evidence type of claims whose details give none.
    """

    client: llm.ChatClient
    name: str = "card"

    def run(self, ctx: Context) -> None:
        old = (ctx.prior_info.get(self.name) or {}).get("card")
        if self.name in ctx.reuse and isinstance(old, dict):
            ctx.info[self.name] = {**ctx.prior_info[self.name], "reused": 1}
            return
        prompt = llm.card_prompt(ctx.paper.title, card_text(ctx.sentences))
        card, error = None, None
        for _ in range(2):
            try:
                card = llm.parse_card_reply(self.client.complete(llm.CARD_SYSTEM, prompt, schema=llm.CARD_SCHEMA))
                break
            except (ValueError, llm.LLMUnavailable) as exc:
                error = str(exc)
        ctx.info[self.name] = {"model": self.client.model, "card": card, "reused": 0}
        if card is None:
            ctx.info[self.name]["error"] = error


def study_claims(sentence: Sentence) -> list[tuple[int, dict[str, Any]]]:
    """(claim number within the sentence, claim) for the sentence's this_study claims."""
    claims = (sentence.annotations.get("extract") or {}).get("claims") or []
    return [(k, c) for k, c in enumerate(claims, 1) if c.get("source") == "this_study"]


def _claim_keys(sentence: Sentence) -> list[str]:
    return [f"{k}|{c['cause']['entity']}|{c['predicate']}|{c['effect']['entity']}|{c.get('amount')}"
            for k, c in study_claims(sentence)]


@dataclass
class Details(LLMStage):
    """LLM pass 4 on the sentences with this_study claims: mechanism, evidence and the rest.

    Each such sentence gets ``details: {details: [{claim, mediator, mediator_change, pathway,
    evidence_type, comparator_type, dose_level, significance, analysis_method, scope,
    accounts}], claims: [...]}``, where ``claim`` is the claim's number in the sentence's
    extract result and ``claims`` records which claims were asked about, so a reused result is
    only taken while extract's claims are unchanged. Only this_study claims are asked about:
    the others never reach the graph. Failed batches get ``details: null`` with the error.
    """

    name: str = "details"
    system: str = llm.DETAILS_SYSTEM
    schema: dict[str, Any] | None = field(default_factory=lambda: llm.DETAILS_SCHEMA)

    def select(self, ctx: Context) -> list[Sentence]:
        return [s for s in ctx.sentences if study_claims(s)]

    def prompt(self, ctx: Context, batch: list[Sentence]) -> str:
        card = (ctx.info.get("card") or {}).get("card")
        items = [(*item, study_claims(s)) for item, s in zip(context_items(ctx, batch), batch)]
        return llm.details_prompt(card, items, ctx.species)

    def parse(self, reply: str, n: int) -> list[dict[str, Any]]:
        return llm.parse_details_reply(reply, n)

    def failed_result(self, error: str | None) -> dict[str, Any]:
        return {"details": None, "error": error}

    def succeeded(self, result: dict[str, Any] | None) -> bool:
        return bool(result) and isinstance(result.get("details"), list)

    def _reused(self, ctx: Context, sentence: Sentence) -> dict[str, Any] | None:
        old = super()._reused(ctx, sentence)
        return old if old is not None and old.get("claims") == _claim_keys(sentence) else None

    def run(self, ctx: Context) -> None:
        super().run(ctx)
        asked = answered = 0
        for s in self.select(ctx):
            result = s.annotations.get(self.name) or {}
            numbers = {k for k, _ in study_claims(s)}
            if isinstance(result.get("details"), list):  # drop answers about claims that weren't asked
                result["details"] = [d for d in result["details"] if d["claim"] in numbers]
                answered += len(result["details"])
            result["claims"] = _claim_keys(s)
            asked += len(numbers)
        ctx.info[self.name].update({"claims": asked, "claims_with_details": answered})


class Ground:
    """No LLM: per extracted entity its display name and term, from the species stage's list.

    Adds ``entities: {raw entity: {name, term}}`` and ``grounded`` to ``ctx.info["ontology"]``.
    The extract results themselves are left as the model wrote them. Runs every time, so
    ``--reuse causal,extract`` re-runs only this and the build.
    """

    name = "ground"

    def run(self, ctx: Context) -> None:
        entities: dict[str, dict[str, Any]] = {}
        for claim in sentence_claims(ctx.sentences):
            details = claim.get("details") or {}
            extra = [{"entity": details[k]} for k in ("mediator", "moderator") if details.get(k)]
            for var in (claim["cause"], claim["effect"], *extra):
                raw = var["entity"]
                if raw not in entities:
                    entities[raw] = {"name": taxa.expand(raw, ctx.species), "term": taxa.ground(raw, ctx.species)}
        onto = ctx.info.setdefault("ontology", {"lookup": None, "species": ctx.species})
        onto["entities"] = entities
        onto["grounded"] = sum(1 for e in entities.values() if e["term"])


class BuildGraph:
    """No LLM: project the extracted this_study claims into the CAMO graph."""

    name = "build"

    def run(self, ctx: Context) -> None:
        claims = sentence_claims(ctx.sentences)
        entities = (ctx.info.get("ontology") or {}).get("entities")
        card = (ctx.info.get("card") or {}).get("card")
        stats = camo.build_graph(ctx.graph, claims, annotator=ctx.info.get("extract", {}).get("model"),
                                 entities=entities, card=card)
        ctx.info["build"] = stats


def sentence_claims(sentences: list[Sentence]) -> list[dict[str, Any]]:
    """All extracted claims, flat, each with its sentence ID and text, and its ``details``
    (details stage, without the claim number) when it has them."""
    out = []
    for s in sentences:
        details = {d["claim"]: d for d in (s.annotations.get("details") or {}).get("details") or []}
        for k, claim in enumerate((s.annotations.get("extract") or {}).get("claims") or [], 1):
            flat = {**claim, "sentence_id": s.id, "sentence": s.text}
            if k in details:
                flat["details"] = {f: v for f, v in details[k].items() if f != "claim"}
            out.append(flat)
    return out


def context_items(ctx: Context, batch: list[Sentence]) -> list[tuple[str, str | None, str]]:
    """(section title, previous sentence in the same section or None, sentence) per sentence."""
    titles = {sec.number: sec.title for sec in (ctx.cleaned.sections if ctx.cleaned else [])}
    position = {s.id: i for i, s in enumerate(ctx.sentences)}
    items = []
    for s in batch:
        i = position[s.id]
        prev = ctx.sentences[i - 1] if i > 0 else None
        before = prev.text if prev is not None and prev.section == s.section else None
        items.append((titles.get(s.section, ""), before, s.text))
    return items


def stderr_progress(label: str) -> Progress:
    def report(stage: str, done: int, total: int) -> None:
        print(f"\r  {label} {stage}: batch {done}/{total}", end="\n" if done == total else "",
              file=sys.stderr, flush=True)
    return report


def extraction_pipeline(
    table: DocTable, client: llm.ChatClient | None = None, *, sentence_batch_size: int = 12,
    workers: int = 4, progress: Progress | None = None,
    prior: dict[str, dict[str, Any]] | None = None, reuse: frozenset[str] = frozenset(),
    filter: bool = False, extract_batch_size: int = 6, lookup: taxa.Lookup | None = None,
    details: bool = True, details_batch_size: int = 4, prior_info: dict[str, Any] | None = None,
) -> Pipeline:
    """Preprocessing + LLM stages. Without a client the LLM stages are skipped.

    ``details=False`` leaves out the study card and the details stage (CAMO then gets the
    placeholder accounts and no mechanism or evidence), e.g. to measure what they add.

    TODO: the stage-2 filter is parked (its prompt was shaped on the one gold paper,
    so it risks overfitting). It only runs when ``filter=True`` (``ecolink run --filter``).
    """
    stages: list[Stage] = [Register(), Clean(), Cite(), Segment(), Species(lookup)]
    if client is not None:
        kw = dict(batch_size=sentence_batch_size, workers=workers, progress=progress)
        stages.append(DetectCausal(client, **kw))
        if filter:
            stages.append(FilterClaims(client, **kw))
        stages.append(ExtractClaims(client, **{**kw, "batch_size": extract_batch_size}))
        if details:
            stages.append(StudyCard(client))
            stages.append(Details(client, **{**kw, "batch_size": details_batch_size}))
        stages.append(Ground())
        stages.append(BuildGraph())
    return Pipeline(stages=stages, table=table, prior=prior or {}, reuse=reuse, prior_info=prior_info or {})
