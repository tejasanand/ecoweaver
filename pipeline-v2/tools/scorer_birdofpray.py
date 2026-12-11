"""birdOfPray's scorer (Evidence Jam 2026, Lane 1), copied into one file so ecolink runs can be scored the same way.

Copied (at the user's request) from ../evidencejam2026-birdOfPray/dev/score/ at commit 6354485:
normalise.py, load.py, match.py, report.py, metrics.py, in that order, each under a banner below.
Their code is unchanged except for these adapters (each marked "[adapter]" in place):

    import lines                       -> collected at the top of this file (relative imports dropped)
    dev/score/synonyms.tsv,            -> copied unchanged to tools/scorer_birdofpray_data/
      data/ncbitaxon_names.tsv,           (DATA_DIR); normalise.py's HERE/ROOT point there
      data/terms.tsv
    schema/causalmosaic.yaml           -> ../causalmosaic/causalmosaic.yaml (same v0.10.0 prefixes;
                                          only used by the validity checks)
    report.py's LANGS                  -> renamed REPORT_LANGS (metrics.py has its own LANGS)

Not copied: cli.py (their command line; replaced by main() below, which does what their
dev/eval_murphy.py `murphy_score` does: one gold file vs one prediction, all edges of each
counted as one document) and weaken.py (a test utility).

How it matches (document level, NOT same sentence): every reference edge of the paper can pair with
every predicted edge of the paper. Gates: loose = subject and object entities agree (shared NCBITaxon
ID / known binomial, else entity-word Jaccard >= 0.5) and null flags agree; standard = loose + object
attribute similarity >= 0.5 (after the synonyms.tsv groups) and object directions not opposite;
strict = standard + same object direction. One-to-one Hungarian pairing over loose pairs. Precision
counts every predicted edge of the paper (ours counts only edges on reference sentences). "collapse"
mode first merges edges with the same subject, predicate, object and null flag (e.g. dose splits).

    uv run --with numpy --with scipy python tools/scorer_birdofpray.py \\
        annotations/gold/YKQQZV93.yaml out/YKQQZV93/YKQQZV93.camo.yaml [--out DIR] [--json F]

--out writes their full report (score.md: missed / unmatched edges with reasons; score.json).
The prediction is a run's <slug>.camo.yaml (this_study claims only).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

# [adapter] where the copied data files and the schema live
DATA_DIR = Path(__file__).resolve().parent / "scorer_birdofpray_data"
SCHEMA = Path(__file__).resolve().parent.parent.parent / "causalmosaic" / "causalmosaic.yaml"


# ====================================================================================================
# dev/score/normalise.py
# Text normalisation, synonym groups, change-direction groups and node signatures.
# ====================================================================================================
# [adapter] paths: data files copied next to this script, schema from ../causalmosaic
HERE = DATA_DIR
ROOT = DATA_DIR
SYN_PATH = HERE / "synonyms.tsv"
TAXON_TABLE = ROOT / "ncbitaxon_names.tsv"

STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "by", "with", "from", "as", "is", "are",
        "was", "were", "be", "per", "between", "among", "than", "that", "this", "these", "those", "its", "it", "over",
        "under", "after", "before", "during", "relative", "compared", "number", "count"}

# --- change direction -----------------------------------------------------------------------------
UP = {"increased", "introduced", "initiated"}
DOWN = {"decreased", "removed", "terminated", "interrupted", "aborted"}
OCCUR = {"present", "occurred", "ongoing"}
ABSENT = {"absent"}
CHANGE_WORDS = UP | DOWN | OCCUR | ABSENT | {"unchanged", "higher", "lower", "reduced", "suppressed", "affected", "remained",
                                             "increase", "decrease", "high", "low", "stable", "persisted"}


def direction_group(qualifier: Optional[str], null_object: bool = False) -> str:
    if null_object:
        return "NONE"          # a null result's object has no direction ("unchanged" / missing both mean "none")
    q = (qualifier or "").strip().lower()
    if q in UP:
        return "UP"
    if q in DOWN:
        return "DOWN"
    if q in OCCUR:
        return "OCCUR"
    if q in ABSENT:
        return "ABSENT"
    return "NONE"


# --- labels for ontology IDs used as measured_attribute --------------------------------------------
# Labels are what the gold nodes using that ID are about (checked against the node names in the gold files).
ATTR_LABELS: Dict[str, str] = {
    "pato:0000070": "abundance", "ncit:c53338": "density", "ncit:c25681": "size",
    "pato:0000122": "length", "pato:0000146": "temperature", "pato:0000011": "age", "pato:0001334": "diameter",
    "pato:0000915": "thickness", "pato:0000044": "frequency", "pato:0000049": "intensity", "pato:0001019": "density",
    "pato:0000082": "persistence",
    "http://purl.obolibrary.org/obo/to_0000241": "number of leaves",
    "http://purl.obolibrary.org/obo/to_0002637": "leaf size",
    "http://purl.obolibrary.org/obo/soy_0001740": "number of flowers",
    "http://purl.obolibrary.org/obo/gsso_011861": "reproductive allocation",
    "https://kos.lifewatch.eu/thesauri/traits/c_ddc0028f": "density",
    "https://kos.lifewatch.eu/thesauri/traits/c_bb852c2c": "size",
    "https://kos.lifewatch.eu/thesauri/alienspecies/c_6": "spread",
    "https://cropontology.org/rdf/co_357:1000408": "number of seedlings",
    "http://top-thesaurus.org/trait#top25": "leaf area",
    "http://www.fao.org/aims/aos/cwr.owl#populationsize": "population size",
}

def _load_term_labels() -> None:
    """Add labels for every ID in data/terms.tsv (verified or not: labelling only, never used to emit IDs).  The label column
    wins, with any parenthetical note removed; the hand-checked labels above take priority."""
    p = ROOT / "terms.tsv"  # [adapter] was ROOT / "data" / "terms.tsv"
    if not p.exists():
        return
    import csv
    with open(p, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            curie = (row.get("curie") or "").strip().lower()
            if not curie or curie in ATTR_LABELS:
                continue
            label = re.sub(r"\s*\(.*$", "", row.get("label") or "").strip() or (row.get("synonym") or "").strip()
            if label:
                ATTR_LABELS[curie] = label


_load_term_labels()
_ID_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_.\-]*:\S+|https?://\S+)$")


def is_id(s: Optional[str]) -> bool:
    return bool(s) and bool(_ID_RE.match(str(s).strip()))


# --- lemmatiser and tokeniser --------------------------------------------------------------------------
def lemma(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("sses"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith(("shes", "ches", "xes", "zes")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 6 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 5 and w.endswith("ed"):
        w = w[:-2]
    return w


def _raw_tokens(text: str) -> List[str]:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return [lemma(t) for t in re.findall(r"[a-z0-9]+", text)]


@lru_cache(maxsize=4)
def load_synonyms(path: str = str(SYN_PATH)) -> Tuple[Dict[Tuple[str, ...], str], int]:
    table: Dict[Tuple[str, ...], str] = {}
    longest = 1
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "\t" not in line:
                continue
            group, terms = line.split("\t", 1)
            for term in terms.split("|"):
                toks = tuple(_raw_tokens(term))
                if toks:
                    table[toks] = group.strip()
                    longest = max(longest, len(toks))
    return table, longest


def norm_tokens(text: Optional[str], syn_path: str = str(SYN_PATH)) -> Tuple[str, ...]:
    """Lower-case, lemmatise, replace synonym phrases by '@group', drop stop words."""
    if not text:
        return ()
    syn, longest = load_synonyms(syn_path)
    toks = _raw_tokens(text)
    out: List[str] = []
    i = 0
    while i < len(toks):
        for n in range(min(longest, len(toks) - i), 0, -1):
            g = syn.get(tuple(toks[i:i + n]))
            if g:
                out.append("@" + g)
                i += n
                break
        else:
            out.append(toks[i])
            i += 1
    return tuple(t for t in out if t.startswith("@") or t not in STOP)


def jaccard(a: Iterable, b: Iterable) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def overlap_coef(a: Iterable, b: Iterable) -> float:
    a, b = set(a), set(b)
    if not a or not b:
        return 1.0
    return len(a & b) / min(len(a), len(b))


# --- taxa ---------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def taxon_tables() -> Tuple[Dict[str, FrozenSet[Tuple[str, str]]], FrozenSet[Tuple[str, str]], FrozenSet[str]]:
    """(taxid -> binomial keys, all known binomial keys, known full lower-case binomials)."""
    by_id: Dict[str, set] = {}
    keys, full = set(), set()
    if TAXON_TABLE.exists():
        for line in TAXON_TABLE.read_text(encoding="utf-8").splitlines()[1:]:
            a = line.split("\t")
            if len(a) == 2 and len(a[0].split()) == 2:
                g, e = a[0].lower().split()
                keys.add((g[0], e))
                full.add(a[0].lower())
                by_id.setdefault("NCBITaxon:" + a[1], set()).add((g[0], e))
    return {k: frozenset(v) for k, v in by_id.items()}, frozenset(keys), frozenset(full)


_BINOM = re.compile(r"\b([A-Z][a-z]{2,})\s+(?:×\s*)?([a-z]{3,})\b")
_ABBR = re.compile(r"\b([A-Z])\.\s?([a-z]{3,})\b")
_PLAIN_BINOM = re.compile(r"^[A-Z][a-z]{2,}\s+[a-z]{3,}$")


def find_binomials(text: str) -> Tuple[FrozenSet[Tuple[str, str]], str]:
    """Binomial keys (genus initial, epithet) found in `text`, and `text` with them removed."""
    _, keys, full = taxon_tables()
    found = set()
    spans = []
    for m in _BINOM.finditer(text):
        if f"{m.group(1)} {m.group(2)}".lower() in full:
            found.add((m.group(1)[0].lower(), m.group(2)))
            spans.append(m.span())
    for m in _ABBR.finditer(text):
        k = (m.group(1).lower(), m.group(2))
        if k in keys:
            found.add(k)
            spans.append(m.span())
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + " " + text[b:]
    return frozenset(found), text


def taxon_ids_in(term: Optional[str]) -> FrozenSet[str]:
    if term and str(term).startswith("NCBITaxon:"):
        return frozenset([str(term).strip()])
    return frozenset()


# --- node signature ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NodeSig:
    id: str
    name: str
    taxa_ids: FrozenSet[str]
    primary_taxon: Optional[str]
    taxa_text: FrozenSet[Tuple[str, str]]
    entity_text: FrozenSet[str]
    attribute: Optional[str]                  # raw measured_attribute
    attr_id: Optional[str]                    # lower-cased ID when measured_attribute is an ID
    attr_label: Optional[str]                 # label for a known ID, or the text itself
    attr_tokens: FrozenSet[str]               # tokens of the attribute label/text only (empty for an unlabelled ID)
    attr_groups: FrozenSet[str]
    name_tokens: FrozenSet[str]               # node name minus taxa / change words (descriptor fallback)
    attr_known: bool
    life_stage: Optional[str]
    direction: str
    qualifier: Optional[str]
    entity_type: Optional[str]

    @property
    def has_taxon(self) -> bool:
        return bool(self.taxa_ids or self.taxa_text)

    @property
    def descriptor(self) -> FrozenSet[str]:
        """Everything the node says about its variable: attribute + entity text (+ name when the attribute ID is unlabelled)."""
        d = self.attr_tokens | self.entity_text
        return d | self.name_tokens if (self.attr_id and not self.attr_known) else d

    def key(self) -> tuple:
        return (self.taxa_ids, self.taxa_text, self.entity_text, self.attr_id or self.attr_tokens, self.direction)


def _collect_taxa(node: dict) -> Tuple[FrozenSet[str], Optional[str]]:
    ids: List[str] = []
    prim = None
    et = node.get("entity_term")
    if taxon_ids_in(et):
        ids.append(str(et).strip())
        prim = str(et).strip()
    for a in node.get("applied_to") or []:
        t = a.get("entity_term") if isinstance(a, dict) else None
        if taxon_ids_in(t):
            ids.append(str(t).strip())
            prim = prim or str(t).strip()
    return frozenset(ids), prim


def node_sig(node: dict, null_object: bool = False, extra_taxa: Iterable[str] = ()) -> NodeSig:
    """`extra_taxa`: NCBITaxon IDs from the owning edge's dose.counted_entity."""
    ids, prim = _collect_taxa(node)
    extra = frozenset(extra_taxa)
    ids = ids | extra
    prim = prim or (sorted(extra)[0] if extra else None)
    by_id, _, _ = taxon_tables()
    name = str(node.get("name") or "")
    et = node.get("entity_term")
    et_text = None if (et is None or is_id(str(et))) else str(et).strip()
    keys = set()
    for i in ids:
        keys |= set(by_id.get(i, ()))
    # entity_text: the free-text entity_term, or the node name; taxon names and change words removed
    base = et_text if et_text and not _PLAIN_BINOM.match(et_text) else name
    if et_text and _PLAIN_BINOM.match(et_text):
        keys.add((et_text.split()[0][0].lower(), et_text.split()[1].lower()))   # entity_term is exactly a binomial
    found, rest = find_binomials(base)
    keys |= set(found)
    found_n, _ = find_binomials(name)
    keys |= set(found_n)
    rest = re.sub(r"\(.*?\)", " ", rest)
    rest_tokens = [t for t in re.findall(r"[A-Za-z0-9\-]+", rest) if t.lower() not in CHANGE_WORDS]
    entity_text = frozenset(norm_tokens(" ".join(rest_tokens)))
    # name without taxa / change words, used when a measured_attribute ID has no known label
    _, name_rest = find_binomials(name)
    name_tokens = frozenset(norm_tokens(" ".join(t for t in re.findall(r"[A-Za-z0-9\-]+", re.sub(r"\(.*?\)", " ", name_rest))
                                                 if t.lower() not in CHANGE_WORDS)))
    attr = node.get("measured_attribute")
    attr = None if attr in (None, "") else str(attr).strip()
    attr_id = attr.lower() if is_id(attr) else None
    label = ATTR_LABELS.get(attr_id) if attr_id else attr
    known = not (attr_id and not label)
    toks = frozenset(norm_tokens(label)) if label else frozenset()   # an unlabelled ID has no tokens of its own
    groups = frozenset(t for t in toks if t.startswith("@"))
    q = node.get("state_or_change_qualifier")
    return NodeSig(id=str(node.get("id")), name=name, taxa_ids=ids, primary_taxon=prim, taxa_text=frozenset(keys),
                   entity_text=entity_text, attribute=attr, attr_id=attr_id, attr_label=label, attr_tokens=frozenset(toks),
                   attr_groups=groups, name_tokens=name_tokens, attr_known=known, life_stage=node.get("life_stage"), direction=direction_group(q, null_object),
                   qualifier=q, entity_type=node.get("entity_type"))


# ====================================================================================================
# dev/score/load.py
# Load gold / predicted graphs (wrapper or plain CausalGraph) into flat, normalised edge records.
# ====================================================================================================
@dataclass(frozen=True)
class EdgeRec:
    doc: str
    edge_id: str
    finding_id: Optional[str]
    sentence: Optional[str]
    subj: NodeSig
    obj: NodeSig
    predicate: Optional[str]
    causal_language: Optional[str]
    null: bool
    accounts: FrozenSet[str]
    significance: Optional[str]
    p_value: Optional[float]
    dose_level: Tuple[str, ...]
    has_dose: bool
    seasons: FrozenSet[str]
    mediators: Tuple[NodeSig, ...]
    spans: Tuple[Tuple[Optional[int], Optional[int], str], ...]
    finding_ids: Tuple[str, ...] = ()
    merged_ids: Tuple[str, ...] = ()
    sentences: Tuple[str, ...] = ()


@dataclass
class LoadedGraphs:
    """Everything read from one file."""
    path: str
    fmt: str                                  # 'wrapper' | 'graph'
    edges_by_doc: Dict[str, List[EdgeRec]] = field(default_factory=dict)
    findings_by_doc: Dict[str, List[str]] = field(default_factory=dict)     # wrapper only
    raw_graphs: List[dict] = field(default_factory=list)                    # for validity checks


def is_null(edge: dict) -> bool:
    """A null result is `negated: true` OR `causal_language == no_relationship` (the Murphy gold mixes both)."""
    return bool(edge.get("negated")) or edge.get("causal_language") == "no_relationship"


def _as_tuple(v) -> Tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, (list, tuple, set)):
        return tuple(str(x) for x in v)
    return (str(v),)


def edge_record(edge: dict, nodes: Dict[str, dict], doc: str, finding_id: Optional[str] = None,
                wrapper_sentence: Optional[str] = None) -> Optional[EdgeRec]:
    s, o = nodes.get(edge.get("subject")), nodes.get(edge.get("object"))
    if s is None or o is None:
        return None                                              # dangling: reported by the validity checks
    null = is_null(edge)
    dose = edge.get("dose") or {}
    counted = taxon_ids_in((dose.get("counted_entity") or {}).get("entity_term")) if isinstance(dose, dict) else frozenset()
    # the dose's counted entity names the taxon of an intervention node ("5 ramets/m2 of S. canadensis")
    subj = node_sig(s, False, counted)
    obj = node_sig(o, null)
    strength = edge.get("strength") or {}
    te = edge.get("temporal_extent") or {}
    mediators = []
    for mid in (edge.get("mediation") or {}).get("mediator_node_ids") or []:
        if mid in nodes:
            mediators.append(node_sig(nodes[mid]))
    spans = tuple((sp.get("start_char"), sp.get("end_char"), sp.get("text", "")) for sp in edge.get("source_spans") or []
                  if isinstance(sp, dict))
    sentence = edge.get("original_sentence") or wrapper_sentence
    p = strength.get("p_value")
    try:
        p = float(p) if p is not None else None
    except (TypeError, ValueError):
        p = None
    return EdgeRec(doc=doc, edge_id=str(edge.get("id")), finding_id=finding_id, sentence=sentence, subj=subj, obj=obj,
                   predicate=edge.get("predicate"), causal_language=edge.get("causal_language"), null=null,
                   accounts=frozenset(edge.get("philosophical_accounts") or []), significance=strength.get("significance"),
                   p_value=p, dose_level=_as_tuple(edge.get("dose_level")), has_dose=bool(dose),
                   seasons=frozenset(te.get("observation_seasons") or []), mediators=tuple(mediators), spans=spans,
                   finding_ids=(finding_id,) if finding_id else (), merged_ids=(str(edge.get("id")),),
                   sentences=(sentence,) if sentence else ())


def _doc_of(edge: dict, g: dict, fallback: str) -> str:
    sd = edge.get("source_document")
    if isinstance(sd, dict):
        sd = sd.get("document_id")
    if sd:
        return str(sd)
    one = (g.get("source_document") or {}).get("document_id") if isinstance(g.get("source_document"), dict) else None
    if one:
        return str(one)
    docs = g.get("source_documents") or []
    if docs and isinstance(docs[0], dict) and docs[0].get("document_id"):
        return str(docs[0]["document_id"])
    return fallback


def load_graph(path, doc_id: Optional[str] = None) -> LoadedGraphs:
    """Load either format.  `doc_id` names the document for a wrapper file (default: the file stem)."""
    p = Path(path)
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    stem = p.name.split(".")[0]
    if isinstance(d, dict) and str(d.get("format", "")).startswith("interstitial-camo-graphs") and "graphs" in d:
        doc = doc_id or stem
        out = LoadedGraphs(str(p), "wrapper")
        for item in d["graphs"]:
            g = item.get("graph") or {}
            nodes = {n["id"]: n for n in g.get("nodes", [])}
            fid = str(item.get("finding_id"))
            out.findings_by_doc.setdefault(doc, []).append(fid)
            out.raw_graphs.append(g)
            for e in g.get("edges", []):
                rec = edge_record(e, nodes, doc, fid, item.get("sentence"))
                if rec:
                    out.edges_by_doc.setdefault(doc, []).append(rec)
        out.edges_by_doc.setdefault(doc, [])
        return out
    if not isinstance(d, dict) or "edges" not in d:
        raise ValueError(f"{path}: neither a CausalGraph nor an interstitial-camo-graphs wrapper")
    out = LoadedGraphs(str(p), "graph", raw_graphs=[d])
    nodes = {n["id"]: n for n in d.get("nodes", [])}
    for e in d.get("edges", []):
        doc = doc_id or _doc_of(e, d, stem)
        rec = edge_record(e, nodes, doc)
        if rec:
            out.edges_by_doc.setdefault(doc, []).append(rec)
    return out


def merge_loaded(items: List[LoadedGraphs]) -> Tuple[Dict[str, List[EdgeRec]], Dict[str, List[str]]]:
    edges: Dict[str, List[EdgeRec]] = {}
    findings: Dict[str, List[str]] = {}
    for it in items:
        for k, v in it.edges_by_doc.items():
            edges.setdefault(k, []).extend(v)
        for k, v in it.findings_by_doc.items():
            findings.setdefault(k, []).extend(v)
    return edges, findings


def load_doc_map(path) -> Dict[str, str]:
    m: Dict[str, str] = {}
    if not path:
        return m
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if len(row) < 2 or not row[0].strip():
                continue
            if i == 0 and row[0].strip().lower() in ("gold_doc", "gold", "doc"):
                continue
            m[row[0].strip()] = row[1].strip()
    return m


# ---------------------------------------------------------------------------------------------- collapse mode
def collapse(edges: List[EdgeRec]) -> List[EdgeRec]:
    """Merge edges with the same subject, predicate, object and null flag (e.g. one claim split by dose level/season)."""
    groups: Dict[tuple, List[EdgeRec]] = {}
    for e in edges:
        groups.setdefault((e.subj.key(), e.predicate, e.obj.key(), e.null), []).append(e)
    out = []
    for members in groups.values():
        f = members[0]
        if len(members) == 1:
            out.append(f)
            continue
        sig = next((m.significance for m in members if m.significance not in (None, "not_reported", "not_tested")),
                   f.significance)
        out.append(replace(
            f, accounts=frozenset().union(*[m.accounts for m in members]),
            seasons=frozenset().union(*[m.seasons for m in members]),
            dose_level=tuple(sorted({x for m in members for x in m.dose_level})),
            has_dose=any(m.has_dose for m in members), significance=sig,
            spans=tuple(dict.fromkeys(s for m in members for s in m.spans)),
            finding_ids=tuple(dict.fromkeys(x for m in members for x in m.finding_ids)),
            merged_ids=tuple(x for m in members for x in m.merged_ids),
            sentences=tuple(dict.fromkeys(x for m in members for x in m.sentences))))
    return out


# ====================================================================================================
# dev/score/match.py
# Gated matching.
#
# Levels (each evaluated on the pairs assigned below):
#   loose    subject AND object entities agree, and the null flags agree
#   standard loose AND object-attribute similarity >= threshold AND object directions not opposite (UP vs DOWN)
#   strict   standard AND object direction groups equal
# The subject's attribute is never gated.  The one-to-one Hungarian assignment runs only over pairs that pass loose and
# maximises  0.6 * object_attr + 0.2 * subject_sim + 0.2 * direction.
# ====================================================================================================


W_ATTR, W_SUBJ, W_DIR = 0.6, 0.2, 0.2
DEFAULT_THRESHOLD = 0.5


# ----------------------------------------------------------------------------------------------- entities
def entity_agree(a: NodeSig, b: NodeSig) -> bool:
    """Same organism / entity?  entity_type is never consulted."""
    if a.has_taxon and b.has_taxon:
        return bool((a.taxa_ids & b.taxa_ids) or (a.taxa_text & b.taxa_text))
    if (not a.entity_text) != (not b.entity_text):
        return False                      # one side says nothing about the entity
    return jaccard(a.entity_text, b.entity_text) >= 0.5


def taxon_component(a: NodeSig, b: NodeSig) -> float:
    """Graded version of entity_agree (used for display and as the subject's soft similarity)."""
    if a.has_taxon and b.has_taxon:
        return 1.0 if entity_agree(a, b) else 0.0
    return jaccard(a.entity_text, b.entity_text)


# ----------------------------------------------------------------------------------------------- attribute
def attr_sim(a: NodeSig, b: NodeSig) -> float:
    """Similarity of the two measured attributes after synonym mapping (the node name is not consulted unless an
    attribute ID has no known label, or an attribute is missing)."""
    if a.attr_id and a.attr_id == b.attr_id:
        return 1.0
    if a.attr_tokens and b.attr_tokens:
        return jaccard(a.attr_tokens, b.attr_tokens)
    if a.attr_id and b.attr_id:
        return 0.0                         # two different IDs, at least one unlabelled: cannot be shown equal
    return jaccard(a.descriptor, b.descriptor)


def direction_component(a: NodeSig, b: NodeSig) -> float:
    if a.direction == b.direction:
        return 1.0
    if a.direction in ("NONE", "OCCUR") or b.direction in ("NONE", "OCCUR"):
        return 0.5
    return 0.0


def opposite(a: NodeSig, b: NodeSig) -> bool:
    return {a.direction, b.direction} == {"UP", "DOWN"}


def subject_sim(a: NodeSig, b: NodeSig) -> float:
    """Soft similarity of the subjects (attribute included but never gated)."""
    return 0.5 * taxon_component(a, b) + 0.3 * attr_sim(a, b) + 0.2 * direction_component(a, b)


def loose_pass(g: EdgeRec, p: EdgeRec) -> bool:
    return g.null == p.null and entity_agree(g.subj, p.subj) and entity_agree(g.obj, p.obj)


def near_sim(g: EdgeRec, p: EdgeRec) -> float:
    """Ungated closeness, used only to name the nearest candidate in the error lists."""
    if g.null != p.null:
        return 0.0
    return (0.45 * (0.5 * taxon_component(g.subj, p.subj) + 0.3 * attr_sim(g.subj, p.subj) + 0.2 * direction_component(g.subj, p.subj))
            + 0.45 * (0.5 * taxon_component(g.obj, p.obj) + 0.3 * attr_sim(g.obj, p.obj) + 0.2 * direction_component(g.obj, p.obj)) + 0.10)


# ----------------------------------------------------------------------------------------------- documents
@dataclass(frozen=True)
class Pair:
    i: int                  # gold index
    j: int                  # predicted index
    obj_attr: float
    subj_sim: float
    direction: float
    opposite: bool
    dir_equal: bool
    score: float            # the assignment objective


@dataclass
class DocMatch:
    G: List[EdgeRec]
    P: List[EdgeRec]
    pairs: List[Pair]                  # assigned pairs that pass loose
    near: np.ndarray                   # ungated closeness matrix (gold x pred), for the error lists
    loose_ok: np.ndarray               # boolean matrix: which pairs pass the loose gate
    threshold: float

    def level(self, name: str, threshold: float = None) -> List[Pair]:
        t = self.threshold if threshold is None else threshold
        if name == "loose":
            return list(self.pairs)
        std = [p for p in self.pairs if p.obj_attr >= t and not p.opposite]
        return std if name == "standard" else [p for p in std if p.dir_equal]


def match_document(G: Sequence[EdgeRec], P: Sequence[EdgeRec], threshold: float = DEFAULT_THRESHOLD) -> DocMatch:
    G, P = list(G), list(P)
    n, m = len(G), len(P)
    loose = np.zeros((n, m), dtype=bool)
    obj = np.zeros((n, m))
    subj = np.zeros((n, m))
    dirs = np.zeros((n, m))
    near = np.zeros((n, m))
    for i, g in enumerate(G):
        for j, p in enumerate(P):
            near[i, j] = near_sim(g, p)
            if loose_pass(g, p):
                loose[i, j] = True
                obj[i, j] = attr_sim(g.obj, p.obj)
                subj[i, j] = subject_sim(g.subj, p.subj)
                dirs[i, j] = direction_component(g.obj, p.obj)
    score = np.where(loose, W_ATTR * obj + W_SUBJ * subj + W_DIR * dirs, 0.0)
    pairs: List[Pair] = []
    if n and m:
        r, c = linear_sum_assignment(-score)
        for i, j in zip(r, c):
            if loose[i, j]:
                pairs.append(Pair(int(i), int(j), float(obj[i, j]), float(subj[i, j]), float(dirs[i, j]),
                                  opposite(G[i].obj, P[j].obj), G[i].obj.direction == P[j].obj.direction, float(score[i, j])))
    return DocMatch(G, P, pairs, near, loose, threshold)


# ====================================================================================================
# dev/score/report.py
# Markdown + JSON report.
# ====================================================================================================
REPORT_LANGS = ("direct_causal", "uncertain_causal", "associational", "no_relationship", "none")


def readable_node(n) -> str:
    name = n.name or n.id
    q = n.qualifier
    if q:
        name = re.sub(rf"^{re.escape(q)}\s+", "", name, flags=re.I)
        return f"[{q.capitalize()}] {name}"
    return name


def readable_edge(e) -> str:
    """[Increased] Sanguinaria canadensis initial planting density --causes--> [Decreased] Alliaria petiolata seedling count (NULL)"""
    s = f"{readable_node(e.subj)} --{e.predicate}--> {readable_node(e.obj)}"
    return s + (" (NULL)" if e.null else "")


def f(x, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _headline_rows(res: Dict) -> List[tuple]:
    rows = []
    for lv in ("strict", "standard", "loose"):
        for k, lab in (("precision", "P"), ("recall", "R"), ("f1", "F1")):
            rows.append((f"Edges {lv} {lab}", lambda m, lv=lv, k=k: m["micro"]["levels"][lv][k]))
    rows += [
        ("Null results precision", lambda m: m["micro"]["null"]["precision"]),
        ("Null results recall", lambda m: m["micro"]["null"]["recall"]),
        ("Finding recall", lambda m: (m["micro"]["findings"] or {}).get("recall")),
        ("causal_language accuracy", lambda m: m["micro"]["pairs"]["causal_language_accuracy"]),
        ("Taxon ID accuracy", lambda m: m["micro"]["pairs"]["taxon_id_accuracy"]),
    ]
    return rows


def _doc_table(mode: Dict) -> List[str]:
    h = ("| doc | gold | pred | strict F1 | std P | std R | std F1 | loose F1 | null P | null R | finding R | lang acc | taxon acc |\n"
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out = [h]
    for d, r in mode["docs"].items():
        L, p = r["levels"], r["pairs"]
        out.append(f"| {d} | {r['n_gold']} | {r['n_pred']} | {f(L['strict']['f1'])} | {f(L['standard']['precision'])} | "
                   f"{f(L['standard']['recall'])} | {f(L['standard']['f1'])} | {f(L['loose']['f1'])} | {f(r['null']['precision'])} | "
                   f"{f(r['null']['recall'])} | {f((r['findings'] or {}).get('recall'))} | {f(p['causal_language_accuracy'])} | "
                   f"{f(p['taxon_id_accuracy'])} |" + (" ⚠ no predicted edges" if r.get("warning") else ""))
    return out


def _trunc(s: Optional[str], n: int = 170) -> str:
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def to_markdown(res: Dict, validity: Optional[Dict], validate: Optional[Dict], primary: str, max_errors: int = 25,
                meta: Optional[Dict] = None) -> str:
    raw, col = res["modes"]["raw"], res["modes"]["collapse"]
    L: List[str] = ["# CAMO dev score", ""]
    if meta:
        L += [f"- gold: {', '.join(meta.get('gold', []))}", f"- prediction: {meta.get('pred')}"]
    L += [f"- object-attribute threshold (standard level): **{res['threshold']}**. Gates: loose = entities agree + null flags agree; "
          f"standard = loose + object attribute ≥ threshold + object directions not opposite; strict = standard + object directions equal",
          f"- documents scored: {', '.join(res['docs'])}",
          f"- raw mode: {raw['micro']['n_gold']} gold / {raw['micro']['n_pred']} predicted edges; "
          f"collapse mode (duplicate subject-predicate-object merged): {col['micro']['n_gold']} gold / {col['micro']['n_pred']} predicted",
          f"- error lists and the confusion matrix below use **{primary}** mode (`--collapse` switches to collapse)"]
    if res.get("unscored_pred_docs"):
        L.append(f"- predicted documents ignored (not in the gold): {len(res['unscored_pred_docs'])}")
    L += ["", "## 1. Headline", "", "| metric | raw | collapse |", "|---|---:|---:|"]
    for lab, fn in _headline_rows(res):
        L.append(f"| {lab} | {f(fn(raw))} | {f(fn(col))} |")
    for mode_name, m in (("raw", raw), ("collapse", col)):
        if "tokens" in m:
            t = m["tokens"]
            L.append(f"| tokens per paper ({mode_name}) | {t['mean_tokens_per_paper']:.0f} | |")
            L.append(f"| standard F1 per 1k tokens ({mode_name}) | {f(t['f1_per_1k_tokens'], 3)} | |")
    L += ["", "### Threshold sensitivity (object-attribute threshold; micro F1)", "", "| threshold | standard raw | standard collapse | strict raw | strict collapse |", "|---:|---:|---:|---:|---:|"]
    for t in res["sensitivity"]["raw"]:
        L.append(f"| {t} | {f(res['sensitivity']['raw'][t]['f1'])} | {f(res['sensitivity']['collapse'][t]['f1'])} | "
                 f"{f(res['sensitivity']['raw'][t]['strict_f1'])} | {f(res['sensitivity']['collapse'][t]['strict_f1'])} |")
    L += ["", "## 2. Per document", "", "### raw", ""] + _doc_table(raw) + ["", "### collapse", ""] + _doc_table(col)
    m = (raw if primary == "raw" else col)
    cm = m["micro"]["confusion"]
    L += ["", f"## 3. causal_language confusion ({primary}, matched pairs; rows = gold, columns = predicted)", "",
          "| gold \\ pred | " + " | ".join(REPORT_LANGS) + " |", "|---|" + "---:|" * len(REPORT_LANGS)]
    for g in REPORT_LANGS:
        L.append(f"| {g} | " + " | ".join(str(cm[g][p]) for p in REPORT_LANGS) + " |")
    p = m["micro"]["pairs"]
    L += ["", f"### Matched-pair diagnostics ({primary}, standard level, {p['matched_pairs']} pairs)", "",
          f"- predicate accuracy {f(p['predicate_accuracy'])}; causal_language accuracy {f(p['causal_language_accuracy'])}; "
          f"significance accuracy {f(p['significance_accuracy'])} (n={p['significance_n']})",
          f"- philosophical_accounts Jaccard {f(p['accounts_jaccard'])} (n={p['accounts_n']})",
          f"- taxon ID accuracy {f(p['taxon_id_accuracy'])} (n={p['taxon_id_n']} gold nodes with an NCBITaxon ID)",
          f"- attribute IDs predicted {p['attribute_ids']['predicted']}: exact {p['attribute_ids']['exact']}, wrong "
          f"{p['attribute_ids']['wrong']}, unverifiable (gold is free text) {p['attribute_ids']['unverifiable']}; precision "
          f"{f(p['attribute_ids']['precision_verifiable'])} on verifiable, {f(p['attribute_ids']['precision_all'])} on all",
          f"- grounding {f(p['grounding_rate'])} (n={p['grounding_n']} pairs with comparable spans/sentences)",
          f"- diagnostics (no score): entity_type agreement {f(p['entity_type_agreement'])}; predicted edges per gold edge "
          f"{f(m['micro']['diagnostics']['pred_edges_per_gold_edge'], 2)}; predicate share "
          + ", ".join(f"{k} {v:.0%}" for k, v in m["micro"]["diagnostics"]["predicate_share"].items())]
    fn = m["fn"]
    L += ["", f"## 4. Missed gold edges (false negatives, {primary}): {len(fn)}", ""]
    for i, x in enumerate(fn[:max_errors], 1):
        L += [f"{i}. **{x['doc']}**{' · finding ' + x['finding'] if x['finding'] else ''}",
              f"   - gold sentence: “{_trunc(x['sentence'])}”",
              f"   - gold: `{_trunc(x['gold'], 260)}`",
              f"   - why missed: {x['reason']}",
              f"   - best predicted candidate: `{_trunc(x['best_candidate'], 260) if x['best_candidate'] else '(none predicted for this document)'}`"
              + (f" (similarity {x['best_sim']:.2f})" if x["best_sim"] is not None else "")]
    if len(fn) > max_errors:
        L.append(f"\n… {len(fn) - max_errors} more in score.json")
    fp = m["fp"]
    L += ["", f"## 5. Unmatched predictions (false positives, {primary}): {len(fp)}", ""]
    for i, x in enumerate(fp[:max_errors], 1):
        L += [f"{i}. **{x['doc']}** · {x['pred_edge']}",
              f"   - predicted sentence: “{_trunc(x['sentence'])}”",
              f"   - predicted: `{_trunc(x['pred'], 260)}`",
              f"   - why unmatched: {x['reason']}",
              f"   - nearest gold: `{_trunc(x['nearest_gold'], 260) if x['nearest_gold'] else '(none)'}`"
              + (f" (similarity {x['nearest_sim']:.2f})" if x["nearest_sim"] is not None else "")]
    if len(fp) > max_errors:
        L.append(f"\n… {len(fp) - max_errors} more in score.json")
    L += ["", "## 6. Validity of the prediction file", ""]
    if validity is None:
        L.append("(not run)")
    else:
        L += ["| check | count |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in validity["counts"].items()]
        for k, ex in validity["examples"].items():
            L.append(f"\n- {k}, e.g.: " + "; ".join(ex[:3]))
        if validity.get("prefix_check", "done") != "done":
            L.append(f"\n- prefix check {validity['prefix_check']}")
    if validate is not None:
        L += ["", "### linkml-validate", "", f"- ok: **{validate.get('ok')}**" + (f" ({validate.get('n_errors')} errors)" if "n_errors" in validate else "")
              + (f" — {validate.get('error')}" if validate.get("error") else "")]
        for e in validate.get("first_errors", []):
            L.append(f"  - `{_trunc(e, 200)}`")
    return "\n".join(L) + "\n"


def write_reports(out_dir, res: Dict, validity: Optional[Dict], validate: Optional[Dict], primary: str, max_errors: int = 25,
                  meta: Optional[Dict] = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "primary_mode": primary, "score": res, "validity": validity, "linkml_validate": validate}
    (out / "score.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    (out / "score.md").write_text(to_markdown(res, validity, validate, primary, max_errors, meta), encoding="utf-8")

# [adapter] report.py's LANGS (5 entries, incl. "none") renamed REPORT_LANGS: metrics.py defines its own LANGS (4 entries).


# ====================================================================================================
# dev/score/metrics.py
# P/R/F1, per-field diagnostics and validity checks.
# ====================================================================================================
LEVELS = ("strict", "standard", "loose")
LANGS = ("direct_causal", "uncertain_causal", "associational", "no_relationship")


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def ratio(n: int, d: int) -> Optional[float]:
    return n / d if d else None


# ----------------------------------------------------------------------------------------------- pair stats
def _words(t: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w) > 3 and w not in STOP}


def grounded(g: EdgeRec, p: EdgeRec) -> Optional[bool]:
    """Character-span overlap when both sides have positions, else word overlap (>= 0.5 of the gold's content words)."""
    gs = [(a, b) for a, b, _ in g.spans if a is not None and b is not None]
    ps = [(a, b) for a, b, _ in p.spans if a is not None and b is not None]
    if gs and ps:
        return any(a1 < b2 and a2 < b1 for a1, b1 in gs for a2, b2 in ps)
    gt = " ".join(g.sentences) or " ".join(t for *_, t in g.spans)
    pt = " ".join(p.sentences) or " ".join(t for *_, t in p.spans)
    gw, pw = _words(gt), _words(pt)
    if not gw or not pw:
        return None
    return len(gw & pw) / len(gw) >= 0.5


@dataclass
class PairStats:
    n: int = 0
    predicate: int = 0
    lang: int = 0
    sig_n: int = 0
    sig: int = 0
    acc_n: int = 0
    acc_sum: float = 0.0
    taxon_n: int = 0
    taxon: int = 0
    ground_n: int = 0
    ground: int = 0
    attr_exact: int = 0
    attr_wrong: int = 0
    attr_unverifiable: int = 0
    etype_n: int = 0
    etype: int = 0
    confusion: Counter = field(default_factory=Counter)

    def add(self, o: "PairStats") -> None:
        for k, v in o.__dict__.items():
            if k == "confusion":
                self.confusion.update(v)
            else:
                setattr(self, k, getattr(self, k) + v)

    def observe(self, g: EdgeRec, p: EdgeRec) -> None:
        self.n += 1
        self.predicate += g.predicate == p.predicate
        self.lang += g.causal_language == p.causal_language
        self.confusion[(g.causal_language or "none", p.causal_language or "none")] += 1
        if g.significance is not None:
            self.sig_n += 1
            self.sig += g.significance == p.significance
        if g.accounts or p.accounts:
            self.acc_n += 1
            self.acc_sum += len(g.accounts & p.accounts) / len(g.accounts | p.accounts)
        for gn, pn in ((g.subj, p.subj), (g.obj, p.obj)):
            if gn.primary_taxon:
                self.taxon_n += 1
                self.taxon += gn.primary_taxon in pn.taxa_ids
            if pn.attr_id:
                if gn.attr_id == pn.attr_id:
                    self.attr_exact += 1
                elif gn.attr_id:
                    self.attr_wrong += 1
                else:
                    self.attr_unverifiable += 1
            if gn.entity_type is not None and pn.entity_type is not None:
                self.etype_n += 1
                self.etype += gn.entity_type == pn.entity_type
        gr = grounded(g, p)
        if gr is not None:
            self.ground_n += 1
            self.ground += gr

    def summary(self) -> Dict:
        n_attr = self.attr_exact + self.attr_wrong + self.attr_unverifiable
        return {
            "matched_pairs": self.n,
            "predicate_accuracy": ratio(self.predicate, self.n),
            "causal_language_accuracy": ratio(self.lang, self.n),
            "significance_accuracy": ratio(self.sig, self.sig_n), "significance_n": self.sig_n,
            "accounts_jaccard": (self.acc_sum / self.acc_n) if self.acc_n else None, "accounts_n": self.acc_n,
            "taxon_id_accuracy": ratio(self.taxon, self.taxon_n), "taxon_id_n": self.taxon_n,
            "attribute_ids": {"predicted": n_attr, "exact": self.attr_exact, "wrong": self.attr_wrong,
                              "unverifiable": self.attr_unverifiable,
                              "precision_all": ratio(self.attr_exact, n_attr),
                              "precision_verifiable": ratio(self.attr_exact, self.attr_exact + self.attr_wrong)},
            "grounding_rate": ratio(self.ground, self.ground_n), "grounding_n": self.ground_n,
            "entity_type_agreement": ratio(self.etype, self.etype_n), "entity_type_n": self.etype_n,
        }


# ----------------------------------------------------------------------------------------------- per document
@dataclass
class DocResult:
    doc: str
    pred_doc: str
    n_gold: int
    n_pred: int
    levels: Dict[str, Dict]
    null: Dict
    findings: Optional[Dict]
    pairs: PairStats
    predicate_usage: Counter
    fn: List[Dict]
    fp: List[Dict]
    match: DocMatch = field(repr=False, default=None)


def _reason(pair, null_mismatch: bool = False) -> Tuple[str, str]:
    """(code, human text) for an edge without a standard match."""
    if pair is None:
        if null_mismatch:
            return "null_mismatch", "right entities, but one side is a null result and the other a positive claim (null flags disagree)"
        return "no_loose_match", "no loose match (the pair of entities was not found)"
    if pair.opposite:
        return "opposite_direction", "right entities, opposite direction"
    return "attribute_differs", f"right entities, object attribute differs (similarity {pair.obj_attr:.2f})"


def _null_mismatch(g, P) -> bool:
    return any(g.null != p.null and entity_agree(g.subj, p.subj) and entity_agree(g.obj, p.obj) for p in P)


def _doc_result(doc, pred_doc, G, P, findings, threshold) -> DocResult:
    m = match_document(G, P, threshold)
    levels = {}
    for lv in LEVELS:
        tp = len(m.level(lv))
        levels[lv] = prf(tp, len(P) - tp, len(G) - tp)
    std = m.level("standard")
    gm = {p.i for p in std}
    pm = {p.j for p in std}
    gn = [i for i, g in enumerate(G) if g.null]
    pn = [j for j, p in enumerate(P) if p.null]
    null = {"gold_null": len(gn), "pred_null": len(pn), "matched": sum(1 for i in gn if i in gm),
            "recall": ratio(sum(1 for i in gn if i in gm), len(gn)),
            "precision": ratio(sum(1 for j in pn if j in pm), len(pn))}
    find = None
    if findings:
        fset = list(dict.fromkeys(findings))
        found = {f for p in std for f in G[p.i].finding_ids}
        find = {"n": len(fset), "found": sum(1 for f in fset if f in found),
                "recall": ratio(sum(1 for f in fset if f in found), len(fset)),
                "missed": [f for f in fset if f not in found]}
    ps = PairStats()
    for p in std:
        ps.observe(G[p.i], P[p.j])
    by_g = {p.i: p for p in m.pairs}
    by_p = {p.j: p for p in m.pairs}
    fn_list, fp_list = [], []
    for i, g in enumerate(G):
        if i in gm:
            continue
        lp = by_g.get(i)
        best = lp.j if lp else (int(m.near[i].argmax()) if len(P) else None)
        sim = (lp.obj_attr if lp else (float(m.near[i, best]) if best is not None else None))
        code, text = _reason(lp, _null_mismatch(g, P)) if best is not None else ("no_prediction", "no predicted edges for this document")
        fn_list.append({"doc": doc, "finding": ", ".join(g.finding_ids) or None, "gold_edge": g.edge_id,
                        "sentence": (g.sentences[0] if g.sentences else None), "gold": readable_edge(g),
                        "best_candidate": readable_edge(P[best]) if best is not None else None, "best_sim": sim,
                        "reason": text, "reason_code": code})
    for j, p in enumerate(P):
        if j in pm:
            continue
        lp = by_p.get(j)
        best = lp.i if lp else (int(m.near[:, j].argmax()) if len(G) else None)
        sim = (lp.obj_attr if lp else (float(m.near[best, j]) if best is not None else None))
        code, text = _reason(lp, any(g.null != p.null and entity_agree(g.subj, p.subj) and entity_agree(g.obj, p.obj) for g in G)) if len(G) else ("no_gold", "no gold edges")
        fp_list.append({"doc": doc, "pred_edge": p.edge_id, "sentence": (p.sentences[0] if p.sentences else None),
                        "pred": readable_edge(p), "nearest_gold": readable_edge(G[best]) if best is not None else None,
                        "nearest_sim": sim, "reason": text, "reason_code": code})
    return DocResult(doc, pred_doc, len(G), len(P), levels, null, find, ps, Counter(p.predicate for p in P), fn_list, fp_list, m)


# ----------------------------------------------------------------------------------------------- whole run
def _micro(results: List[DocResult]) -> Dict:
    out: Dict = {"n_gold": sum(r.n_gold for r in results), "n_pred": sum(r.n_pred for r in results), "levels": {}}
    for lv in LEVELS:
        out["levels"][lv] = prf(sum(r.levels[lv]["tp"] for r in results), sum(r.levels[lv]["fp"] for r in results),
                                sum(r.levels[lv]["fn"] for r in results))
    gn = sum(r.null["gold_null"] for r in results)
    pn = sum(r.null["pred_null"] for r in results)
    mm = sum(r.null["matched"] for r in results)
    # predicted nulls that matched = matched nulls (a null can only match a null)
    out["null"] = {"gold_null": gn, "pred_null": pn, "matched": mm, "recall": ratio(mm, gn), "precision": ratio(mm, pn)}
    fr = [r.findings for r in results if r.findings]
    out["findings"] = ({"n": sum(f["n"] for f in fr), "found": sum(f["found"] for f in fr),
                        "recall": ratio(sum(f["found"] for f in fr), sum(f["n"] for f in fr))} if fr else None)
    ps = PairStats()
    for r in results:
        ps.add(r.pairs)
    out["pairs"] = ps.summary()
    out["confusion"] = {g: {p: ps.confusion.get((g, p), 0) for p in LANGS + ("none",)} for g in LANGS + ("none",)}
    use = Counter()
    for r in results:
        use.update(r.predicate_usage)
    tot = sum(use.values())
    out["diagnostics"] = {"pred_edges_per_gold_edge": (out["n_pred"] / out["n_gold"]) if out["n_gold"] else None,
                          "predicate_share": {k: v / tot for k, v in use.most_common()} if tot else {},
                          "entity_type_agreement": out["pairs"]["entity_type_agreement"]}
    return out


def doc_dict(r: DocResult) -> Dict:
    d = {"doc": r.doc, "pred_doc": r.pred_doc, "n_gold": r.n_gold, "n_pred": r.n_pred, "levels": r.levels,
         "null": r.null, "findings": r.findings, "pairs": r.pairs.summary()}
    if r.n_pred == 0:
        d["warning"] = "no predicted edges for this document"
    return d


def score(gold_edges: Dict[str, List[EdgeRec]], gold_findings: Dict[str, List[str]], pred_edges: Dict[str, List[EdgeRec]],
          docmap: Optional[Dict[str, str]] = None, threshold: float = DEFAULT_THRESHOLD, tokens: Optional[Dict[str, Tuple[int, int]]] = None,
          sensitivity: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)) -> Dict:
    docmap = docmap or {}
    out: Dict = {"threshold": threshold, "docs": sorted(gold_edges), "modes": {}, "sensitivity": {}}
    out["unscored_pred_docs"] = sorted(set(pred_edges) - {docmap.get(d, d) for d in gold_edges})
    for mode in ("raw", "collapse"):
        results: List[DocResult] = []
        for doc in sorted(gold_edges):
            pdoc = docmap.get(doc, doc)
            G, P = gold_edges[doc], pred_edges.get(pdoc, [])
            if mode == "collapse":
                G, P = collapse(G), collapse(P)
            results.append(_doc_result(doc, pdoc, G, P, gold_findings.get(doc), threshold))
        micro = _micro(results)
        out["modes"][mode] = {"docs": {r.doc: doc_dict(r) for r in results}, "micro": micro,
                              "fn": [x for r in results for x in r.fn], "fp": [x for r in results for x in r.fp]}
        sens = {}
        for t in sorted(set(list(sensitivity) + [threshold])):
            tp = sum(len(r.match.level('standard', t)) for r in results)
            tps = {lv: sum(len(r.match.level(lv, t)) for r in results) for lv in LEVELS}
            sens[f"{t:g}"] = {**prf(tp, micro["n_pred"] - tp, micro["n_gold"] - tp),
                              "strict_f1": prf(tps["strict"], micro["n_pred"] - tps["strict"], micro["n_gold"] - tps["strict"])["f1"]}
        out["sensitivity"][mode] = sens
        if tokens:
            per = []
            for r in results:
                tk = tokens.get(r.pred_doc) or tokens.get(r.doc)
                if tk:
                    per.append(tk[0] + tk[1])
            if per:
                mean = sum(per) / len(per)
                f1 = micro["levels"]["standard"]["f1"]
                out["modes"][mode]["tokens"] = {"papers_with_tokens": len(per), "mean_tokens_per_paper": mean,
                                                "standard_f1": f1, "f1_per_1k_tokens": f1 / (mean / 1000) if mean else None}
    return out


def load_tokens(path) -> Dict[str, Tuple[int, int]]:
    import csv
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["doc"]] = (int(float(row.get("prompt_tokens") or 0)), int(float(row.get("completion_tokens") or 0)))
    return out


# ----------------------------------------------------------------------------------------------- validity
@lru_cache(maxsize=1)
def schema_prefixes() -> Optional[set]:
    p = SCHEMA  # [adapter] was ROOT / "schema" / "causalmosaic.yaml"
    if not p.exists():
        return None
    return set((yaml.safe_load(p.read_text(encoding="utf-8")).get("prefixes") or {}).keys())


_CURIE = re.compile(r"^([A-Za-z][A-Za-z0-9_.\-]*):[^\s/].*$")


def validity_checks(graphs: Iterable[dict]) -> Dict:
    """Counts of structural problems in a prediction.  `graphs` = CausalGraph dicts."""
    prefixes = schema_prefixes()
    c = Counter()
    examples: Dict[str, List[str]] = {}

    def hit(key: str, what: str) -> None:
        c[key] += 1
        examples.setdefault(key, [])
        if len(examples[key]) < 5:
            examples[key].append(what)

    for g in graphs:
        nodes = g.get("nodes") or []
        edges = g.get("edges") or []
        ids = Counter(n.get("id") for n in nodes)
        for k, v in ids.items():
            if v > 1:
                hit("duplicate_node_ids", str(k))
        for k, v in Counter(e.get("id") for e in edges).items():
            if v > 1:
                hit("duplicate_edge_ids", str(k))
        node_ids = set(ids)
        docs = {d.get("document_id") for d in (g.get("source_documents") or []) if isinstance(d, dict)}
        by_id = {n.get("id"): n for n in nodes}
        for e in edges:
            for side in ("subject", "object"):
                if e.get(side) not in node_ids:
                    hit(f"dangling_{side}", f"{e.get('id')} -> {e.get(side)}")
            for m in (e.get("mediation") or {}).get("mediator_node_ids") or []:
                if m not in node_ids:
                    hit("dangling_mediator", f"{e.get('id')} -> {m}")
            for m in (e.get("moderation") or {}).get("moderator_node_ids") or []:
                if m not in node_ids:
                    hit("dangling_moderator", f"{e.get('id')} -> {m}")
            sd = e.get("source_document")
            if isinstance(sd, str) and docs and sd not in docs:
                hit("dangling_source_document", f"{e.get('id')} -> {sd}")
            if e.get("negated") and e.get("causal_language") != "no_relationship":
                hit("negated_without_no_relationship", str(e.get("id")))
            if e.get("causal_language") == "no_relationship" and not e.get("negated"):
                hit("no_relationship_without_negated", str(e.get("id")))
            if e.get("negated") or e.get("causal_language") == "no_relationship":
                o = by_id.get(e.get("object")) or {}
                if o.get("state_or_change_qualifier") == "unchanged":
                    hit("unchanged_on_null_object", str(e.get("id")))
            unit = (e.get("dose") or {}).get("unit")
            if unit is not None and not re.match(r"^(unit|UO):", str(unit)):
                hit("bad_dose_unit", f"{e.get('id')}: {unit}")
        if prefixes is not None:
            vals = []
            for n in nodes:
                vals += [n.get("entity_term"), n.get("measured_attribute")]
                vals += [a.get("entity_term") for a in n.get("applied_to") or [] if isinstance(a, dict)]
            for e in edges:
                vals.append((e.get("dose") or {}).get("unit"))
                vals.append(((e.get("dose") or {}).get("counted_entity") or {}).get("entity_term"))
            for v in vals:
                m = _CURIE.match(str(v)) if v else None
                if m and not str(v).startswith(("http://", "https://")) and m.group(1) not in prefixes:
                    hit("undeclared_prefix", str(v))
    keys = ["dangling_subject", "dangling_object", "dangling_mediator", "dangling_moderator", "dangling_source_document",
            "duplicate_node_ids", "duplicate_edge_ids", "undeclared_prefix", "negated_without_no_relationship",
            "no_relationship_without_negated", "unchanged_on_null_object", "bad_dose_unit"]
    return {"counts": {k: c.get(k, 0) for k in keys}, "examples": examples, "total": sum(c.values()),
            "prefix_check": "skipped (schema not found)" if prefixes is None else "done"}


def linkml_validate(pred_path: str) -> Dict:
    schema = SCHEMA  # [adapter] was ROOT / "schema" / "causalmosaic.yaml"
    try:
        r = subprocess.run(["linkml-validate", "-s", str(schema), "-C", "CausalGraph", pred_path], capture_output=True,
                           text=True, timeout=1800)
        lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip() and "Warning" not in ln and "warn" not in ln.lower()]
        errors = [ln for ln in lines if "[ERROR]" in ln]
        return {"ok": r.returncode == 0 and not errors, "returncode": r.returncode, "n_errors": len(errors),
                "first_errors": errors[:10], "output_tail": lines[-3:]}
    except FileNotFoundError:
        return {"ok": None, "error": "linkml-validate not installed (pip install -r requirements-dev.txt)"}
    except subprocess.TimeoutExpired:
        return {"ok": None, "error": "linkml-validate timed out"}



# ====================================================================================================
# ecolink driver (not birdOfPray code): mirrors dev/eval_murphy.py's murphy_score for one paper
# ====================================================================================================
def score_files(ref, pred, slug: Optional[str] = None, threshold: float = DEFAULT_THRESHOLD) -> Dict:
    """Score one prediction file against one reference file; all edges of each file count as one document."""
    slug = slug or Path(ref).name.split(".")[0]
    gold = load_graph(ref, slug)
    p = load_graph(pred)
    G = [e for v in gold.edges_by_doc.values() for e in v]
    P = [e for v in p.edges_by_doc.values() for e in v]
    findings = [f for v in gold.findings_by_doc.values() for f in v]
    return score({slug: G}, {slug: findings} if findings else {}, {slug: P}, None, threshold)


def summary(res: Dict) -> Dict:
    """The headline numbers for both modes (raw = edges as annotated, collapse = repeats merged)."""
    out = {}
    for mode in ("raw", "collapse"):
        m = res["modes"][mode]["micro"]
        pairs = m["pairs"]
        out[mode] = {"gold_edges": m["n_gold"], "pred_edges": m["n_pred"],
                     **{lv: {k: m["levels"][lv][k] for k in ("tp", "precision", "recall", "f1")} for lv in LEVELS},
                     "null": m["null"], "finding_recall": (m["findings"] or {}).get("recall"),
                     "causal_language_accuracy": pairs["causal_language_accuracy"],
                     "predicate_accuracy": pairs["predicate_accuracy"]}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="birdOfPray's scorer on one ecolink run")
    ap.add_argument("reference", help="annotations/gold|silver/<slug>.yaml")
    ap.add_argument("prediction", help="<out>/<slug>/<slug>.camo.yaml")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--out", help="also write their score.md / score.json report here")
    ap.add_argument("--json", help="write the summary numbers here")
    a = ap.parse_args(argv)
    res = score_files(a.reference, a.prediction, threshold=a.threshold)
    s = summary(res)
    print(f"reference  {a.reference}\nprediction {a.prediction}")
    for mode, r in s.items():
        print(f"{mode:8} gold {r['gold_edges']}  pred {r['pred_edges']}")
        for lv in ("loose", "standard", "strict"):
            x = r[lv]
            print(f"  {lv:9} R {x['tp']}/{r['gold_edges']} = {x['recall']:.2f}  P {x['tp']}/{r['pred_edges']} = {x['precision']:.2f}"
                  f"  F1 {x['f1']:.2f}")
        n = r["null"]
        print(f"  null results: {n['matched']} of {n['gold_null']} found, {n['pred_null']} predicted;"
              f" finding recall {f(r['finding_recall'], 2)}; causal_language acc {f(r['causal_language_accuracy'], 2)};"
              f" predicate acc {f(r['predicate_accuracy'], 2)}")
    if a.out:
        p = load_graph(a.prediction)
        write_reports(a.out, res, validity_checks(p.raw_graphs), None, "raw", 25,
                      {"gold": [a.reference], "pred": a.prediction, "threshold": a.threshold})
        print(f"report: {a.out}/score.md")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
