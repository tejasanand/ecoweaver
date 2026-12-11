"""ecoweaver's scorer, copied into one file so ecolink runs can be scored the same way.

Copied (at the user's request) from ../ecoweaver/pipeline/camo_pipeline/evaluate/
load.py, similarity.py and score.py. Their code below is unchanged except for the
three things it imported from the rest of ecoweaver, replaced by small adapters:

    config.env("CAMO_SAME_SENTENCE")   -> os.environ.get(...)
    taxa.table()                       -> out/ncbitaxon_cache.json (same name -> ID map)
    llm.EmbeddingStore (qwen3-embed)   -> the same model on Brine through ecolink's
                                          BrineClient, cached in out/embeddings_cache.json

ecoweaver's published numbers use embeddings; `--no-embeddings` gives the word-overlap-
only variant. Needs numpy and scipy, which ecolink doesn't depend on, so run it with

    uv run --with numpy --with scipy python tools/scorer_ecoweaver.py \\
        annotations/gold/YKQQZV93.yaml out/YKQQZV93/YKQQZV93.camo.yaml

The prediction is a run's <slug>.camo.yaml (this_study claims only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

TAXA_CACHE = Path(os.environ.get("ECOLINK_TAXA_CACHE", "out/ncbitaxon_cache.json"))
EMBED_CACHE = Path(os.environ.get("ECOLINK_EMBED_CACHE", "out/embeddings_cache.json"))
EMBED_MODEL = os.environ.get("CAMO_EMBED_MODEL", "qwen3-embed")


# ------------------------------------------------------------------ adapters (ecolink, not ecoweaver)
class taxa:  # noqa: N801  (stands in for ecoweaver's taxa module)
    @staticmethod
    def table() -> Dict[str, str]:
        """Lower-case species name -> NCBITaxon CURIE, from ecolink's ontology cache."""
        if not TAXA_CACHE.is_file():
            return {}
        return {k: v for k, v in json.loads(TAXA_CACHE.read_text()).items() if v}


class EmbeddingStore:
    """qwen3-embed vectors from Brine (OpenAI-compatible /v1/embeddings), normalised, cached as JSON."""

    def __init__(self, model: Optional[str] = None):
        from ecolink.llm import BrineClient
        self.model = model or EMBED_MODEL
        self.client = BrineClient.from_env()._client
        self.cache: Dict[str, List[float]] = json.loads(EMBED_CACHE.read_text()) if EMBED_CACHE.is_file() else {}
        self.mem: Dict[str, np.ndarray] = {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{text}".encode()).hexdigest()

    def get(self, texts: Sequence[str]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        missing = []
        for t in dict.fromkeys(texts):
            if t in self.mem:
                out[t] = self.mem[t]
            elif self._key(t) in self.cache:
                self.mem[t] = out[t] = np.asarray(self.cache[self._key(t)], dtype=np.float32)
            else:
                missing.append(t)
        for i in range(0, len(missing), 64):
            batch = missing[i:i + 64]
            raw = self.client.embeddings.create(model=self.model, input=batch)
            for t, item in zip(batch, raw.data):
                v = np.asarray(item.embedding, dtype=np.float32)
                v = v / (np.linalg.norm(v) or 1.0)
                self.cache[self._key(t)] = [round(float(x), 6) for x in v]
                self.mem[t] = out[t] = v
        if missing:
            EMBED_CACHE.parent.mkdir(parents=True, exist_ok=True)
            EMBED_CACHE.write_text(json.dumps(self.cache))
        return out


# ================================================================== load.py (ecoweaver)
# Load CAMO files (interstitial per-finding graphs or a single CausalGraph) into flat edge records.




@dataclass
class EdgeRec:
    doc: str
    edge: Dict
    subj: Dict
    obj: Dict
    sentence: str = ""
    finding: str = ""
    mediators: List[Dict] = field(default_factory=list)

    @property
    def null(self) -> bool:
        return bool(self.edge.get("negated")) or self.edge.get("causal_language") == "no_relationship"


def _graphs(data: Dict):
    """Yield (finding_id, sentence, graph) whatever the layout."""
    if isinstance(data, dict) and "graphs" in data:
        for g in data["graphs"]:
            yield g.get("finding_id", ""), g.get("sentence", ""), g["graph"]
    elif isinstance(data, dict) and "edges" in data:
        yield "", "", data
    else:
        raise ValueError("not a CAMO file: expected 'graphs' or 'edges'")


def load_file(path: Path, doc: Optional[str] = None) -> List[EdgeRec]:
    data = yaml.safe_load(Path(path).read_text())
    doc = doc or Path(path).name.split(".")[0]
    out: List[EdgeRec] = []
    for fid, sentence, g in _graphs(data):
        nodes = {n["id"]: n for n in g.get("nodes") or []}
        for e in g.get("edges") or []:
            s, o = nodes.get(e.get("subject")), nodes.get(e.get("object"))
            if s is None or o is None:
                continue
            meds = [nodes[m] for m in (e.get("mediation") or {}).get("mediator_node_ids", []) if m in nodes]
            sent = sentence or e.get("original_sentence") or " ".join(
                sp.get("text", "") for sp in (e.get("source_spans") or []))
            out.append(EdgeRec(doc, e, s, o, sent, fid, meds))
    return out


def load_dir(path: Path, pattern: str = "*.yaml") -> Dict[str, List[EdgeRec]]:
    """One entry per document. Prediction dirs hold ``<slug>.yaml``; merged graphs (``*.graph.yaml``) are skipped."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.glob(pattern) if not p.name.endswith(".graph.yaml"))
    return {f.name.split(".")[0]: load_file(f) for f in files}


# ================================================================== similarity.py (ecoweaver)
# How alike are two CAMO nodes?
#
# Two signals, take the stronger:
#   * lexical: token overlap after lower-casing, dropping stop words and plurals;
#   * semantic: cosine similarity of qwen3-embed vectors, rescaled so that unrelated
#     ecology phrases score ~0 and paraphrases score ~1 (calibrated on the gold file's own
#     node names, see ``calibrate``). This catches "garlic mustard" vs "Alliaria petiolata".
# Shared NCBITaxon IDs settle entity identity outright.




STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "by", "with", "from", "as", "is", "are",
        "was", "were", "be", "per", "between", "among", "than", "that", "this", "these", "those", "its", "it", "over",
        "under", "after", "before", "during", "relative", "compared", "number", "count", "numbers", "counts", "total",
        "initial", "level", "levels", "rate", "rates", "measured"}
UP = {"increased", "introduced", "initiated"}
DOWN = {"decreased", "removed", "terminated", "interrupted", "aborted"}
OCCUR = {"present", "occurred", "ongoing"}

# cosine below LOW counts as unrelated, above HIGH as the same thing (set by ``calibrate``)
EMB_LOW, EMB_HIGH = 0.55, 0.85


def token_list(text: str) -> List[str]:
    """Normalised words in reading order, each once. Use this, not ``tokens``, wherever the
    words are joined back into text: a set's order changes with Python's hash seed."""
    out = []
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return list(dict.fromkeys(out))


def tokens(text: str) -> FrozenSet[str]:
    return frozenset(token_list(text))


def jaccard(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def direction(node: Dict, null: bool = False) -> str:
    if null:
        return "NONE"
    q = (node.get("state_or_change_qualifier") or "").lower()
    if q in UP:
        return "UP"
    if q in DOWN:
        return "DOWN"
    if q in OCCUR:
        return "OCCUR"
    if q == "absent":
        return "ABSENT"
    return "NONE"


@lru_cache(maxsize=1)
def _taxon_labels() -> Dict[str, str]:
    return {v: k for k, v in taxa.table().items()}


def taxa_of(node: Dict) -> FrozenSet[str]:
    ids = set()
    for v in [node.get("entity_term")] + [a.get("entity_term") for a in node.get("applied_to") or []]:
        if isinstance(v, str) and v.startswith("NCBITaxon:"):
            ids.add(v)
    return frozenset(ids)


def entity_text(node: Dict) -> str:
    term = node.get("entity_term") or ""
    if term.startswith("NCBITaxon:"):
        return _taxon_labels().get(term, "") or node.get("name", "")
    if re.match(r"^[A-Za-z]+:\S+$", term) or term.startswith("http"):
        return node.get("name", "")
    return term or node.get("name", "")


def attribute_text(node: Dict) -> str:
    a = node.get("measured_attribute") or ""
    if re.match(r"^[A-Za-z]+:\S+$", a) or a.startswith("http"):
        # an ontology ID without a label we know: fall back to what the name adds beyond the entity
        ent = tokens(entity_text(node))
        return " ".join(t for t in token_list(node.get("name", "")) if t not in ent)
    return a


class Similarity:
    def __init__(self, use_embeddings: bool = True):
        self.store = EmbeddingStore() if use_embeddings else None

    def prime(self, texts: Iterable[str]) -> None:
        if self.store:
            self.store.get([t for t in set(texts) if t])

    def text(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        lex = jaccard(tokens(a), tokens(b))
        if a.strip().lower() == b.strip().lower():
            return 1.0
        if not self.store:
            return lex
        v = self.store.get([a, b])
        cos = float(np.dot(v[a], v[b]))
        sem = min(1.0, max(0.0, (cos - EMB_LOW) / (EMB_HIGH - EMB_LOW)))
        return max(lex, sem)

    def entity(self, x: Dict, y: Dict) -> float:
        tx, ty = taxa_of(x), taxa_of(y)
        if tx and ty:
            return 1.0 if tx & ty else 0.0
        ent = self.text(entity_text(x), entity_text(y))
        if bool(tx) != bool(ty):
            # One side split the variable as species + property ("Picea glauca" / "frost ring
            # frequency"), the other as a phenomenon ("frost rings"). Compare whole names too,
            # slightly discounted, so a different split does not erase a correct claim.
            ent = max(ent, 0.9 * self.text(x.get("name", ""), y.get("name", "")))
        return ent

    def attribute(self, x: Dict, y: Dict) -> Optional[float]:
        a, b = attribute_text(x), attribute_text(y)
        if not a and not b:
            return None
        if not a or not b:
            # one side has no attribute: compare whole names instead
            return self.text(x.get("name", ""), y.get("name", ""))
        return self.text(a, b)

    def node(self, x: Dict, y: Dict) -> Tuple[float, float, Optional[float]]:
        """(combined, entity, attribute)."""
        ent = self.entity(x, y)
        att = self.attribute(x, y)
        whole = self.text(x.get("name", ""), y.get("name", ""))
        combined = max(whole, 0.6 * ent + 0.4 * att) if att is not None else max(whole, ent)
        return combined, ent, att


# ================================================================== score.py (ecoweaver)
# Score predicted CAMO edges against a reference (gold or silver).
#
# 1. Align: each predicted edge is paired with at most one reference edge (Hungarian
#    assignment on cause and effect similarity, a little sentence overlap as tie-breaker).
#    An aligned pair is a found claim. This gives claim precision, recall and F1.
# 2. Field-level partial credit (RQ1): each aligned pair is scored field by field, so a
#    claim that keeps the arrow but drops the hedge loses credit for the hedge only.
#    Exact-match F1 (every field right) is reported next to it to show the difference.
# 3. Nuance retention (RQ2): fields are grouped into the four kinds of nuance from the
#    poster (confidence, mechanism, context, evidence) plus the core arrow. Retention is
#    the share of reference values the prediction kept.
# 4. Compatibility levels: loose / standard / strict, following the definitions in the
#    BirdOfPray Evidence Jam 2026 scorer (MIT), so numbers can be set beside theirs.
# 5. Same-sentence view: the alignment in 1 leans on entities, so a claim can pair with a
#    reference claim from another sentence when a paper keeps linking the same species. The
#    ``same_sentence`` block keeps only predictions on sentences the reference annotated and
#    pairs a claim only with reference claims from its own sentence. Everything in 1 to 4 is
#    computed exactly as before.




TAU = 0.5            # minimum alignment score for a pair to count as the same claim
ENTITY_GATE = 0.5    # cause and effect entities must each be at least this similar
# token containment at which two sentences count as the same (see "sentence matching" below)
SAME_SENTENCE = float(os.environ.get("CAMO_SAME_SENTENCE", "0.7"))


# ------------------------------------------------------------------------------------- fields
def _lang_score(a: str, b: str) -> float:
    if a == b:
        return 1.0
    near = {frozenset(("direct_causal", "uncertain_causal")), frozenset(("uncertain_causal", "associational"))}
    return 0.5 if frozenset((a, b)) in near else 0.0


def _pred_score(a: str, b: str) -> float:
    if a == b:
        return 1.0
    fams = [{"causes", "contributes_to", "enables"}, {"associated_with", "correlated_with"}, {"prevents", "disrupts"}]
    return 0.5 if any(a in f and b in f for f in fams) else 0.0


def _dir_score(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if {a, b} == {"UP", "DOWN"}:
        return 0.0
    return 0.5


def _set_score(a, b) -> float:
    a, b = set(a or []), set(b or [])
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _nums(q: Dict) -> set:
    return {round(float(q[k]), 3) for k in ("numeric_value", "minimum_value", "maximum_value") if q.get(k) is not None}


@dataclass
class Field:
    name: str
    group: str
    weight: float
    gold: Callable[[EdgeRec], object]          # value or None when absent
    score: Callable[[object, object, "Ctx"], float]
    always: bool = False                       # core fields always apply


@dataclass
class Ctx:
    sim: Similarity


def _comparators(r: EdgeRec):
    vals = [c.get("comparator_type") for c in r.edge.get("comparator") or []
            if c.get("comparator_type") not in (None, "not_reported", "not_applicable")]
    return vals or None


def _context(r: EdgeRec):
    c = r.edge.get("context_dependence") or {}
    if c.get("status") in ("explicitly_asserted", "implicitly_assumed") and (
            c.get("scope_conditions") or c.get("geographic_scope") or c.get("temporal_scope")):
        return " ".join(c.get("scope_conditions") or []) or c.get("geographic_scope") or c.get("temporal_scope")
    return None


def _mediation(r: EdgeRec):
    m = r.edge.get("mediation") or {}
    if m.get("status") in (None, "not_addressed", "explicitly_denied") and not r.mediators:
        return None
    names = [n.get("name", "") for n in r.mediators] or ([m.get("pathway_description")] if m.get("pathway_description") else [])
    return names or None


def _dose_score(g: Dict, p: Dict, ctx: Ctx) -> float:
    gn, pn = _nums(g), _nums(p)
    if gn and pn:
        num = len(gn & pn) / len(gn | pn)
        unit = 1.0 if tokens(g.get("unit_text", "")) & tokens(p.get("unit_text", "")) or not g.get("unit_text") else 0.0
        return 0.75 * num + 0.25 * unit
    return ctx.sim.text(g.get("verbatim", ""), p.get("verbatim", ""))


FIELDS: List[Field] = [
    # core arrow
    Field("effect_direction", "core", 1.0, lambda r: direction(r.obj, r.null),
          lambda g, p, c: _dir_score(g, p), always=True),
    Field("cause_direction", "core", 0.5, lambda r: direction(r.subj),
          lambda g, p, c: _dir_score(g, p), always=True),
    Field("predicate", "core", 1.0, lambda r: r.edge.get("predicate"),
          lambda g, p, c: _pred_score(g, p), always=True),
    Field("null_result", "core", 1.0, lambda r: r.null, lambda g, p, c: float(g == p), always=True),
    # confidence
    Field("causal_language", "confidence", 1.0, lambda r: r.edge.get("causal_language"),
          lambda g, p, c: _lang_score(g, p), always=True),
    Field("significance", "confidence", 0.5, lambda r: (r.edge.get("strength") or {}).get("significance"),
          lambda g, p, c: float(g == p)),
    # mechanism
    Field("mediation", "mechanism", 1.0, _mediation,
          lambda g, p, c: max(c.sim.text(a, b) for a in g for b in p)),
    # context
    Field("dose", "context", 0.5, lambda r: r.edge.get("dose"), lambda g, p, c: _dose_score(g, p, c)),
    Field("dose_level", "context", 0.5, lambda r: r.edge.get("dose_level"), lambda g, p, c: float(g == p)),
    Field("comparator", "context", 0.5, _comparators, lambda g, p, c: _set_score(g, p)),
    Field("conditions", "context", 0.5, _context, lambda g, p, c: 0.5 + 0.5 * c.sim.text(g, p)),
    Field("time", "context", 0.5, lambda r: r.edge.get("temporal_extent") or None, lambda g, p, c: 1.0),
    Field("scope", "context", 0.5, lambda r: r.edge.get("scope"), lambda g, p, c: float(g == p)),
    # evidence
    Field("evidence_type", "evidence", 1.0, lambda r: (r.edge.get("evidential_basis") or {}).get("evidence_types") or None,
          lambda g, p, c: _set_score(g, p)),
    Field("analysis_method", "evidence", 0.5, lambda r: (r.edge.get("strength") or {}).get("analysis_method"),
          lambda g, p, c: float(g == p)),
    Field("accounts", "evidence", 0.5, lambda r: r.edge.get("philosophical_accounts") or None,
          lambda g, p, c: _set_score(g, p)),
]
GROUPS = ["core", "confidence", "mechanism", "context", "evidence"]


# ---------------------------------------------------------------------------------- alignment
@dataclass
class Pair:
    i: int
    j: int
    score: float
    subj_ent: float
    obj_ent: float
    obj_attr: Optional[float]
    fields: Dict[str, Tuple[object, object, Optional[float]]] = field(default_factory=dict)
    credit: float = 0.0


@dataclass
class SameSentence:
    n_on_reference: int          # predicted edges on a sentence the reference annotated
    n_elsewhere: int             # predicted edges on any other sentence (not scored here)
    pairs: List[Pair]            # aligned within the same sentence only
    cross_sentence_pairs: int    # pairs in the standard alignment whose sentences differ


@dataclass
class DocResult:
    doc: str
    n_gold: int
    n_pred: int
    pairs: List[Pair]
    compat: Dict[str, int]
    unmatched_gold: List[int]
    unmatched_pred: List[int]
    same: Optional[SameSentence] = None


# ------------------------------------------------------------------------- sentence matching
# Reference sentences are not always verbatim: Tim's gold file spells out "A. petiolata" as
# "Alliaria petiolata" and sometimes reorders a clause. So two sentences count as the same when
# most words of the shorter one appear in the longer one (token containment), after abbreviated
# binomials are expanded. SAME_SENTENCE = 0.7 was set by looking at Murphy (2005) and the silver
# papers, not tuned: most predicted edges sit at 0.8 or more against their nearest reference
# sentence (the same sentence, lightly edited) or below 0.6 (a different sentence), and few fall
# between. The call is uncertain in that band, mostly because Tim sometimes merged two source
# sentences into one gold sentence. CAMO_SAME_SENTENCE overrides it for a sensitivity check: at
# 0.6 or 0.8, same-sentence partial-credit F1 for Qwen design A (p3) and Claude moves by 0.02 or
# less and claim F1 by 0.03 or less, on gold and on silver.
_ABBR = re.compile(r"\b([A-Z])\.\s*([a-z]{3,})\b")
_FULL = re.compile(r"\b([A-Z][a-z]+)\s+([a-z]{3,})\b")


def genus_map(texts: Iterable[str]) -> Dict[Tuple[str, str], str]:
    """(initial, epithet) -> genus, for every "A. petiolata" whose full binomial the document also
    spells out with exactly one genus of that initial."""
    texts = [t or "" for t in texts]
    abbr = {(m.group(1), m.group(2)) for t in texts for m in _ABBR.finditer(t)}
    full: Dict[Tuple[str, str], set] = {}
    for t in texts:
        for m in _FULL.finditer(t):
            genus, epithet = m.group(1), m.group(2)
            if (genus[0], epithet) in abbr:
                full.setdefault((genus[0], epithet), set()).add(genus)
    return {k: next(iter(v)) for k, v in full.items() if len(v) == 1}


def expand_binomials(text: str, genera: Dict[Tuple[str, str], str]) -> str:
    def sub(m: "re.Match") -> str:
        genus = genera.get((m.group(1), m.group(2)))
        return f"{genus} {m.group(2)}" if genus else m.group(0)
    return _ABBR.sub(sub, text or "")


def containment(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    """Share of the shorter token set found in the longer one."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


class SentenceMatcher:
    """Decides whether two sentences of one document are the same sentence."""

    def __init__(self, texts: Iterable[str], threshold: float = SAME_SENTENCE):
        texts = list(texts)
        self.genera = genus_map(texts)
        self.threshold = threshold
        self._tok: Dict[str, FrozenSet[str]] = {}

    def tokens(self, text: str) -> FrozenSet[str]:
        if text not in self._tok:
            self._tok[text] = tokens(expand_binomials(text, self.genera))
        return self._tok[text]

    def same(self, a: str, b: str) -> bool:
        return containment(self.tokens(a), self.tokens(b)) >= self.threshold


def align(G: List[EdgeRec], P: List[EdgeRec], sim: Similarity,
          allowed: Optional[np.ndarray] = None) -> Tuple[List[Pair], np.ndarray]:
    """``allowed`` (n x m booleans), when given, rules out every pair it marks False."""
    n, m = len(G), len(P)
    S = np.zeros((n, m))
    info = {}
    for i, g in enumerate(G):
        gs = tokens(g.sentence)
        for j, p in enumerate(P):
            if allowed is not None and not allowed[i, j]:
                continue
            s_sub, e_sub, _ = sim.node(g.subj, p.subj)
            s_obj, e_obj, a_obj = sim.node(g.obj, p.obj)
            if e_sub < ENTITY_GATE or e_obj < ENTITY_GATE:
                continue
            sent = jaccard(gs, tokens(p.sentence))
            S[i, j] = 0.45 * s_sub + 0.45 * s_obj + 0.10 * sent
            info[i, j] = (e_sub, e_obj, a_obj)
    pairs = []
    if n and m:
        rows, cols = linear_sum_assignment(-S)
        for i, j in zip(rows, cols):
            if S[i, j] >= TAU:
                e_sub, e_obj, a_obj = info[i, j]
                pairs.append(Pair(int(i), int(j), float(S[i, j]), e_sub, e_obj, a_obj))
    return pairs, S


def compat_counts(G: List[EdgeRec], P: List[EdgeRec], sim: Similarity) -> Dict[str, int]:
    """BirdOfPray-style levels: assignment only over pairs whose entities agree and whose null flags agree."""
    n, m = len(G), len(P)
    if not n or not m:
        return {"loose": 0, "standard": 0, "strict": 0}
    W = np.zeros((n, m))
    meta = {}
    for i, g in enumerate(G):
        for j, p in enumerate(P):
            if g.null != p.null:
                continue
            if sim.entity(g.subj, p.subj) < ENTITY_GATE or sim.entity(g.obj, p.obj) < ENTITY_GATE:
                continue
            att = sim.attribute(g.obj, p.obj)
            att = sim.text(g.obj.get("name", ""), p.obj.get("name", "")) if att is None else att
            sub = sim.node(g.subj, p.subj)[0]
            gd, pd = direction(g.obj, g.null), direction(p.obj, p.null)
            W[i, j] = 1e-6 + 0.6 * att + 0.2 * sub + 0.2 * _dir_score(gd, pd)
            meta[i, j] = (att, gd, pd)
    rows, cols = linear_sum_assignment(-W)
    loose = standard = strict = 0
    for i, j in zip(rows, cols):
        if W[i, j] <= 0:
            continue
        loose += 1
        att, gd, pd = meta[i, j]
        if att >= 0.5 and {gd, pd} != {"UP", "DOWN"}:
            standard += 1
            if gd == pd:
                strict += 1
    return {"loose": loose, "standard": standard, "strict": strict}


def score_pair(pair: Pair, g: EdgeRec, p: EdgeRec, ctx: Ctx) -> None:
    num = den = 0.0
    for f in FIELDS:
        gv, pv = f.gold(g), f.gold(p)
        g_has = gv is not None and gv != [] and gv != ""
        p_has = pv is not None and pv != [] and pv != ""
        s = None
        if g_has and p_has:
            s = float(f.score(gv, pv, ctx))
        elif g_has:
            s = 0.0
        pair.fields[f.name] = (gv if g_has else None, pv if p_has else None, s)
        if s is not None:
            num += f.weight * s
            den += f.weight
    pair.credit = num / den if den else 1.0


def score_doc(doc: str, G: List[EdgeRec], P: List[EdgeRec], sim: Similarity) -> DocResult:
    sim.prime([x for r in G + P for x in (r.subj.get("name"), r.obj.get("name"), r.subj.get("entity_term"),
                                          r.obj.get("entity_term"), r.subj.get("measured_attribute"),
                                          r.obj.get("measured_attribute"))
               if isinstance(x, str)])
    pairs, _ = align(G, P, sim)
    ctx = Ctx(sim)
    for pr in pairs:
        score_pair(pr, G[pr.i], P[pr.j], ctx)
    mg = {p.i for p in pairs}
    mp = {p.j for p in pairs}
    return DocResult(doc, len(G), len(P), pairs, compat_counts(G, P, sim),
                     [i for i in range(len(G)) if i not in mg], [j for j in range(len(P)) if j not in mp],
                     same_sentence(G, P, pairs, sim, ctx))


def same_sentence(G: List[EdgeRec], P: List[EdgeRec], pairs: List[Pair], sim: Similarity, ctx: Ctx) -> SameSentence:
    match = SentenceMatcher([r.sentence for r in G + P])
    same = np.array([[match.same(g.sentence, p.sentence) for p in P] for g in G], dtype=bool).reshape(len(G), len(P))
    keep = [j for j in range(len(P)) if same[:, j].any()]
    PK = [P[j] for j in keep]
    pairs_s, _ = align(G, PK, sim, allowed=same[:, keep])
    for pr in pairs_s:
        score_pair(pr, G[pr.i], PK[pr.j], ctx)
    return SameSentence(len(keep), len(P) - len(keep), pairs_s,
                        sum(1 for pr in pairs if not same[pr.i, pr.j]))


# ------------------------------------------------------------------------------------ summary
def _prf(tp: float, n_pred: int, n_gold: int) -> Dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def summarise(results: List[DocResult]) -> Dict:
    n_gold = sum(r.n_gold for r in results)
    n_pred = sum(r.n_pred for r in results)
    pairs = [p for r in results for p in r.pairs]
    out: Dict = {"documents": len(results), "gold_edges": n_gold, "pred_edges": n_pred,
                 "aligned_pairs": len(pairs)}
    out["claim_match"] = _prf(len(pairs), n_pred, n_gold)
    out["partial_credit"] = _prf(sum(p.credit for p in pairs), n_pred, n_gold)
    out["exact_match"] = _prf(sum(1 for p in pairs if p.credit >= 0.999), n_pred, n_gold)
    out["core_exact"] = _prf(_core_exact(pairs), n_pred, n_gold)
    out["mean_pair_credit"] = round(float(np.mean([p.credit for p in pairs])), 3) if pairs else 0.0
    for level in ("loose", "standard", "strict"):
        out[f"compat_{level}"] = _prf(sum(r.compat[level] for r in results), n_pred, n_gold)

    fields = {}
    for f in FIELDS:
        g_present = [p.fields[f.name] for p in pairs if p.fields[f.name][0] is not None]
        p_present = [p.fields[f.name] for p in pairs if p.fields[f.name][1] is not None]
        both = [x for x in g_present if x[1] is not None]
        fields[f.name] = {
            "group": f.group,
            "gold_present": len(g_present),
            "kept": len(both),
            "retention": round(sum(x[2] for x in g_present) / len(g_present), 3) if g_present else None,
            "accuracy_when_kept": round(sum(x[2] for x in both) / len(both), 3) if both else None,
            "added_not_in_reference": len(p_present) - len(both),
        }
    out["fields"] = fields
    out["nuance_retention"] = _retention(pairs)

    same = [r.same for r in results if r.same is not None]
    if same:
        sp = [p for s in same for p in s.pairs]
        n_on = sum(s.n_on_reference for s in same)
        out["same_sentence"] = {
            "threshold": SAME_SENTENCE,
            "pred_edges_on_reference_sentences": n_on,
            "pred_edges_elsewhere": sum(s.n_elsewhere for s in same),
            "aligned_pairs": len(sp),
            "cross_sentence_pairs": sum(s.cross_sentence_pairs for s in same),
            "claim_match": _prf(len(sp), n_on, n_gold),
            "partial_credit": _prf(sum(p.credit for p in sp), n_on, n_gold),
            "core_exact": _prf(_core_exact(sp), n_on, n_gold),
            "nuance_retention": _retention(sp),
        }
    return out


CORE = ("effect_direction", "cause_direction", "predicate", "null_result", "causal_language")


def _core_exact(pairs: List[Pair]) -> int:
    return sum(1 for p in pairs if all((p.fields[f][2] or 0) >= 0.999 for f in CORE))


def _retention(pairs: List[Pair]) -> Dict[str, Optional[float]]:
    groups = {}
    for gname in GROUPS:
        fs = [f for f in FIELDS if f.group == gname]
        num = sum(f.weight * sum(p.fields[f.name][2] for p in pairs if p.fields[f.name][0] is not None) for f in fs)
        den = sum(f.weight * sum(1 for p in pairs if p.fields[f.name][0] is not None) for f in fs)
        groups[gname] = round(num / den, 3) if den else None
    return groups


# ------------------------------------------------------------------ command line (ecolink)
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="score a run's CAMO graph with ecoweaver's scorer")
    ap.add_argument("reference", help="gold or silver YAML")
    ap.add_argument("prediction", help="the run's <slug>.camo.yaml")
    ap.add_argument("--no-embeddings", action="store_true", help="word overlap only (no Brine calls)")
    ap.add_argument("--json", default=None, help="write the full summary here")
    a = ap.parse_args(argv)
    doc = Path(a.prediction).name.split(".")[0]
    G, P = load_file(Path(a.reference), doc), load_file(Path(a.prediction), doc)
    summ = summarise([score_doc(doc, G, P, Similarity(use_embeddings=not a.no_embeddings))])
    ss = summ["same_sentence"]
    print(f"{doc}: reference {summ['gold_edges']} edges, prediction {summ['pred_edges']} edges "
          f"({ss['pred_edges_on_reference_sentences']} on reference sentences)"
          + ("  [no embeddings]" if a.no_embeddings else ""))
    for label, block in (("standard", summ), ("same-sentence", ss)):
        cm, pc = block["claim_match"], block["partial_credit"]
        print(f"  {label:14s} claim P {cm['precision']:.2f} R {cm['recall']:.2f} F1 {cm['f1']:.2f}   "
              f"partial-credit F1 {pc['f1']:.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps(summ, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
