"""Checks that need no gold annotation, so they run on every paper in the corpus.

    schema      each finding graph and the merged graph pass LinkML validation (closed world)
    spans       every source span is the exact text at its character offsets in the paper
    ids         entity terms that look like ontology IDs use known prefixes; taxa are in the table
    consistency null results are negated; associational claims use associational predicates;
                mediator IDs point at nodes; no self-loops or duplicate edges
    lint        the sentence's own wording disagrees with the annotation: a hedge word but
                "direct_causal", a null-result phrase but no negation, or the reverse
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import yaml

from .. import config, corpus, taxa

HEDGE = re.compile(r"\bmay\b|(?i:\b(might|could|likely|possibl[ey]|probabl[ey]|perhaps|presumabl[ey]|potentially|"
                   r"suggest(s|ed|ing)?|appears?|appeared|seem(s|ed)?|indicat(e|es|ed|ing)|apparent(ly)?|"
                   r"tend(s|ed)? to|plausibl[ey]|recommend\w*|would|should)\b)")
NULLCUE = re.compile(r"(?i)\b(no|not) (significant(ly)?|statistically|effect|difference|evidence)|\bnon-?significant|"
                     r"\bdid not (significantly )?\w+|\bno (significant )?(effects?|differences?|relationships?|"
                     r"responses?|influence|impacts?|increase|decrease|change)\b|\b(was|were) not\b|\bunaffected\b|"
                     r"\bneither\b|\bnor\b")
KNOWN_PREFIXES = {"NCBITaxon", "ENVO", "PATO", "PO", "UBERON", "CHEBI", "GO", "NCIT", "ELMO", "ecoskos", "OBI",
                  "STATO", "UO", "unit", "TO", "FOODON", "AGRO", "BFO", "RO", "IAO", "PCO", "OBA"}
CURIE = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]*):(\S+)$")


@lru_cache(maxsize=1)
def _validator():
    warnings.filterwarnings("ignore")
    from linkml.validator import Validator
    from linkml.validator.plugins import JsonschemaValidationPlugin
    return Validator(str(config.SCHEMA_PATH), validation_plugins=[JsonschemaValidationPlugin(closed=True)])


def schema_errors(graph: Dict) -> List[str]:
    return [r.message for r in _validator().validate(graph, "CausalGraph").results]


def check_file(path: Path, slug: str = None) -> Dict:
    path = Path(path)
    slug = slug or path.name.split(".")[0]
    data = yaml.safe_load(path.read_text())
    findings = data.get("graphs") if "graphs" in data else [{"graph": data}]
    paper = None
    try:
        paper = corpus.load_paper(slug)
    except FileNotFoundError:
        pass
    known_taxa = set(taxa.table().values())

    out = Counter()
    issues: List[Dict] = []
    seen = set()
    for f in findings:
        g = f["graph"]
        out["findings"] += 1
        errs = schema_errors(g)
        if errs:
            out["findings_schema_invalid"] += 1
            issues.append({"type": "schema", "finding": f.get("finding_id"), "detail": errs[0][:200]})
        nodes = {n["id"]: n for n in g.get("nodes") or []}
        for n in nodes.values():
            out["nodes"] += 1
            term = n.get("entity_term") or ""
            m = CURIE.match(term)
            if m and not term.startswith("http"):
                out["nodes_with_id"] += 1
                if m.group(1) not in KNOWN_PREFIXES:
                    out["ids_unknown_prefix"] += 1
                    issues.append({"type": "id_prefix", "node": n["id"], "detail": term})
                if m.group(1) == "NCBITaxon":
                    out["taxon_ids"] += 1
                    if term not in known_taxa:
                        out["taxon_ids_not_in_table"] += 1
            if n.get("entity_type") == "taxon":
                out["taxon_nodes"] += 1
                if term.startswith("NCBITaxon:"):
                    out["taxon_nodes_grounded"] += 1
        for e in g.get("edges") or []:
            out["edges"] += 1
            lang = e.get("causal_language")
            neg = bool(e.get("negated"))
            if e.get("subject") not in nodes or e.get("object") not in nodes:
                out["dangling_refs"] += 1
            if e.get("subject") == e.get("object"):
                out["self_loops"] += 1
            key = (slug, e.get("subject"), e.get("predicate"), e.get("object"), neg, e.get("original_sentence"))
            if key in seen:
                out["duplicates"] += 1
            seen.add(key)
            if (lang == "no_relationship") != neg:
                out["null_flag_mismatch"] += 1
                issues.append({"type": "null_flag", "edge": e.get("id")})
            if lang == "associational" and e.get("predicate") not in ("associated_with", "correlated_with", "precedes"):
                out["assoc_predicate_mismatch"] += 1
            for mid in (e.get("mediation") or {}).get("mediator_node_ids", []):
                if mid not in nodes:
                    out["dangling_mediators"] += 1
            spans = e.get("source_spans") or []
            if spans:
                out["edges_with_spans"] += 1
            for sp in spans:
                out["spans"] += 1
                if paper is not None and sp.get("start_char") is not None:
                    if paper.raw[sp["start_char"]:sp["end_char"]] == sp.get("text"):
                        out["spans_exact"] += 1
                    else:
                        issues.append({"type": "span", "edge": e.get("id"), "detail": sp.get("text", "")[:80]})
            sentence = e.get("original_sentence") or " ".join(s.get("text", "") for s in spans)
            if sentence:
                out["edges_with_sentence"] += 1
                hedged = bool(HEDGE.search(sentence))
                nullish = bool(NULLCUE.search(sentence))
                if hedged and lang == "direct_causal":
                    out["lint_hedge_but_direct"] += 1
                    issues.append({"type": "lint_hedge", "edge": e.get("id"), "detail": sentence[:160]})
                if nullish and not neg and lang != "associational":
                    out["lint_nullcue_not_negated"] += 1
                if neg and not nullish:
                    out["lint_negated_without_cue"] += 1
                    issues.append({"type": "lint_null", "edge": e.get("id"), "detail": sentence[:160]})

    # merged graph (if written next to the per-finding file)
    merged = path.with_name(f"{slug}.graph.yaml")
    if merged.exists():
        errs = schema_errors(yaml.safe_load(merged.read_text()))
        out["merged_schema_valid"] = int(not errs)
    return {"slug": slug, "counts": dict(out), "issues": issues[:200]}


def rates(counts: Dict[str, int]) -> Dict[str, float]:
    c = Counter(counts)
    def r(a, b):
        return round(c[a] / c[b], 3) if c[b] else None
    return {
        "schema_valid_findings": round(1 - c["findings_schema_invalid"] / c["findings"], 3) if c["findings"] else None,
        "edges_with_exact_spans": r("spans_exact", "spans"),
        "taxon_nodes_grounded": r("taxon_nodes_grounded", "taxon_nodes"),
        "ids_unknown_prefix": c["ids_unknown_prefix"],
        "null_flag_mismatch": c["null_flag_mismatch"],
        "dangling_refs": c["dangling_refs"] + c["dangling_mediators"],
        "duplicates": c["duplicates"],
        "lint_hedge_but_direct": r("lint_hedge_but_direct", "edges_with_sentence"),
        "lint_nullcue_not_negated": r("lint_nullcue_not_negated", "edges_with_sentence"),
        "lint_negated_without_cue": r("lint_negated_without_cue", "edges_with_sentence"),
    }
