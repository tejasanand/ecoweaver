"""Species legend and NCBITaxon grounding.

Names come from ``data/taxa/ncbitaxon_names.tsv`` (1,938 names; from the BirdOfPray
Evidence Jam 2026 repository, MIT licence, see third_party/birdofpray). Italicised
binomials missing from the table are looked up in EBI's Ontology Lookup Service (OLS4)
and accepted only on an exact, unique label match. A wrong ID is worse than none.
"""
from __future__ import annotations

import csv
import json
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

import httpx

from . import config

BINOMIAL = re.compile(r"\b([A-Z][a-z]{2,})\s+(×\s*)?([a-z]{3,}(?:-[a-z]+)?)\b")
ITALIC_BINOMIAL = re.compile(r"[*_]([A-Z][a-z]{2,}\s+[a-z]{3,}(?:-[a-z]+)?)[*_]")
ABBREV = re.compile(r"\b([A-Z])\.\s*([a-z]{3,}(?:-[a-z]+)?)\b")
ONLINE = os.environ.get("CAMO_ONLINE_GROUNDING", "1") == "1"
_ols_lock = threading.Lock()


@lru_cache(maxsize=1)
def table() -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(config.DATA_DIR / "taxa" / "ncbitaxon_names.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out[row["name"].strip().lower()] = f"NCBITaxon:{row['taxid'].strip()}"
    return out


def _ols_cache_path():
    p = config.CACHE_DIR / "ols_ncbitaxon.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=1)
def _ols_cache() -> Dict[str, Optional[str]]:
    p = _ols_cache_path()
    return json.loads(p.read_text()) if p.exists() else {}


def ols_ncbitaxon(name: str) -> Optional[str]:
    """Exact-label lookup in OLS4. Returns a CURIE or None (cached, including misses)."""
    key = name.lower()
    cache = _ols_cache()
    if key in cache:
        return cache[key]
    if not ONLINE:
        return None
    curie = None
    try:
        r = httpx.get("https://www.ebi.ac.uk/ols4/api/search",
                      params={"q": name, "ontology": "ncbitaxon", "exact": "true", "rows": 5,
                              "fieldList": "obo_id,label"}, timeout=20)
        docs = r.json().get("response", {}).get("docs", []) if r.status_code == 200 else []
        hits = {d["obo_id"] for d in docs if d.get("label", "").lower() == key and d.get("obo_id")}
        curie = hits.pop() if len(hits) == 1 else None
    except Exception:
        return None                      # network trouble: leave as text, do not cache
    with _ols_lock:
        cache[key] = curie
        _ols_cache_path().write_text(json.dumps(cache, indent=0, sort_keys=True))
    return curie


@dataclass
class Taxon:
    code: str
    name: str
    curie: Optional[str]
    abbrev: Optional[str]


def legend(raw_text: str) -> List[Taxon]:
    """Species named in a paper, in order of first mention."""
    tab = table()
    seen: Dict[str, Optional[str]] = {}
    for m in BINOMIAL.finditer(raw_text):
        name = f"{m.group(1)} {m.group(3)}"
        if name.lower() in tab and name not in seen:
            seen[name] = tab[name.lower()]
    for m in ITALIC_BINOMIAL.finditer(raw_text):
        name = re.sub(r"\s+", " ", m.group(1))
        if name not in seen and name.split()[1] not in {"and", "the", "for", "with", "spp", "sp"}:
            seen[name] = tab.get(name.lower()) or ols_ncbitaxon(name)
    out = []
    for i, (name, curie) in enumerate(seen.items(), 1):
        g, sp = name.split(" ", 1)
        ab = f"{g[0]}. {sp}"
        out.append(Taxon(f"T{i}", name, curie, ab if re.search(re.escape(ab), raw_text) else None))
        if len(out) >= 40:
            break
    return out


def render_legend(taxa: List[Taxon]) -> str:
    if not taxa:
        return "(no species names found)"
    return "\n".join(f"- {t.name}" + (f" (also written {t.abbrev})" if t.abbrev else "") for t in taxa)


def ground(entity: str, taxa: List[Taxon]) -> Optional[str]:
    """NCBITaxon CURIE for a node's entity text, if it names exactly one legend species."""
    e = entity.lower()
    hits = {t.curie for t in taxa if t.curie and (t.name.lower() in e or (t.abbrev and t.abbrev.lower() in e))}
    if len(hits) == 1:
        return hits.pop()
    if len(hits) == 0:
        m = BINOMIAL.search(entity)
        if m:
            name = f"{m.group(1)} {m.group(3)}"
            return table().get(name.lower())
    return None


def canonical_name(entity: str, taxa: List[Taxon]) -> str:
    """Expand abbreviations ("S. canadensis" -> "Sanguinaria canadensis") so names line up."""
    out = entity
    for t in taxa:
        if t.abbrev and t.abbrev in out:
            out = out.replace(t.abbrev, t.name)
    return out
