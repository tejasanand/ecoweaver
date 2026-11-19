"""How alike are two CAMO nodes?

Two signals, take the stronger:
  * lexical: token overlap after lower-casing, dropping stop words and plurals;
  * semantic: cosine similarity of qwen3-embed vectors, rescaled so that unrelated
    ecology phrases score ~0 and paraphrases score ~1 (calibrated on the gold file's own
    node names, see ``calibrate``). This catches "garlic mustard" vs "Alliaria petiolata".
Shared NCBITaxon IDs settle entity identity outright.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np

from .. import taxa
from ..llm import EmbeddingStore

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
