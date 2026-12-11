"""Species names in a paper and their NCBITaxon IDs (the ontology step, taxa only).

Same idea as ecoweaver's species legend, written for ecolink:

1. Find the species a paper names: italicised binomials (*Genus species*) in the
   body, plus plain binomials whose abbreviation ("G. species") also appears.
2. Look each one up in NCBITaxon through EBI's Ontology Lookup Service (OLS4).
   Only an exact label match with a single ID is accepted; a wrong ID is worse
   than none. Answers, misses included, are cached in a JSON file.
3. For extracted entities: expand abbreviations to the full name, and give the
   CURIE only when the entity *is* the species (stricter than ecoweaver, which
   grounds any entity that mentions one). "competition with S. canadensis" keeps
   its text.

Other entity types (environmental variables, processes, interventions) are not
grounded yet.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

Lookup = Callable[[str], "str | None"]

_EPITHET = r"[a-z]{3,}(?:-[a-z]+)?"
# The trailing group catches letters right after the closing marker: either italics that close
# mid-word in the PDF conversion ("*Claytonia vir*ginica") or a missing space ("*Cytisus
# scoparius*in Australia"); `find_species` tells them apart.
ITALIC_RE = re.compile(r"(?<![*_\w])[*_]{1,2}([A-Z][a-z]{2,})\s+(" + _EPITHET + r")[*_]{1,2}([a-z]*)")
PLAIN_RE = re.compile(r"\b([A-Z][a-z]{2,})\s+(" + _EPITHET + r")\b")
ABBREV_RE = re.compile(r"\b([A-Z])\.\s*(" + _EPITHET + r")\b")
NOT_EPITHETS = {"spp", "sp", "and", "the", "for", "with", "were", "was", "are", "var", "ssp"}
OLS_URL = "https://www.ebi.ac.uk/ols4/api/search"


class OLSLookup:
    """NCBITaxon CURIE for an exact scientific name, via OLS4, cached on disk.

    Network errors return None without caching, so a later run retries.
    """

    def __init__(self, cache_path: Path | None = None, timeout: float = 20):
        self.cache_path = cache_path
        self.timeout = timeout
        self.cache: dict[str, str | None] = {}
        if cache_path and cache_path.is_file():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.failed: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, name: str) -> str | None:
        key = name.lower()
        if key in self.cache:
            return self.cache[key]
        query = urllib.parse.urlencode({"q": name, "ontology": "ncbitaxon", "exact": "true", "rows": 5,
                                        "fieldList": "obo_id,label"})
        try:
            with urllib.request.urlopen(f"{OLS_URL}?{query}", timeout=self.timeout) as r:
                docs = json.load(r).get("response", {}).get("docs", [])
        except (OSError, ValueError):
            self.failed.append(name)
            return None
        ids = {d["obo_id"] for d in docs if d.get("obo_id") and (d.get("label") or "").lower() == key}
        curie = ids.pop() if len(ids) == 1 else None
        with self._lock:
            self.cache[key] = curie
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache, indent=1, sort_keys=True), encoding="utf-8")
        return curie


def find_species(text: str, spelling: str | None = None) -> list[dict[str, Any]]:
    """Species named in `text`, in order of first mention: {name, abbrev}.

    `abbrev` ("S. canadensis") is set when it appears in the text and no other
    species found shares it. Letters glued to the end of an italic name
    ("*Claytonia vir*ginica") join the epithet only when the joined epithet is
    written out somewhere in `spelling` (default `text`; pass the whole paper,
    reference list included, for more evidence); otherwise they are a missing space.
    """
    spelling = text if spelling is None else spelling
    abbrevs = {(g, sp) for g, sp in ABBREV_RE.findall(text)}
    names: dict[str, None] = {}
    for m in sorted([*ITALIC_RE.finditer(text), *(m for m in PLAIN_RE.finditer(text)
                                                  if (m.group(1)[0], m.group(2)) in abbrevs)],
                    key=lambda m: m.start()):
        genus, epithet = m.group(1), m.group(2)
        tail = m.group(3) if m.re is ITALIC_RE else ""
        if tail and re.search(rf"\b{re.escape(epithet + tail)}\b", spelling):
            epithet += tail
        if epithet not in NOT_EPITHETS:
            names.setdefault(f"{genus} {epithet}", None)
    short: dict[str, list[str]] = {}
    for name in names:
        genus, epithet = name.split(" ", 1)
        short.setdefault(f"{genus[0]}. {epithet}", []).append(name)
    out = []
    for name in names:
        genus, epithet = name.split(" ", 1)
        ab = f"{genus[0]}. {epithet}"
        usable = (genus[0], epithet) in abbrevs and len(short[ab]) == 1
        out.append({"name": name, "abbrev": ab if usable else None})
    return out


def legend(text: str, lookup: Lookup | None, spelling: str | None = None) -> list[dict[str, Any]]:
    """`find_species` plus each name's NCBITaxon CURIE (None if not found or no lookup)."""
    return [{**sp, "curie": lookup(sp["name"]) if lookup else None} for sp in find_species(text, spelling)]


def expand(entity: str, species: list[dict[str, Any]]) -> str:
    """Write abbreviated species names out in full: "S. canadensis" -> "Sanguinaria canadensis"."""
    full = {sp["abbrev"]: sp["name"] for sp in species if sp.get("abbrev")}
    if not full:
        return entity

    def sub(m: re.Match) -> str:
        return full.get(f"{m.group(1)}. {m.group(2)}", m.group(0))

    return ABBREV_RE.sub(sub, entity)


def ground(entity: str, species: list[dict[str, Any]]) -> str | None:
    """The CURIE when the (expanded) entity is exactly one species name, else None."""
    e = re.sub(r"\s+", " ", re.sub(r"^the\s+", "", expand(entity, species).strip(), flags=re.I)).lower()
    for sp in species:
        if sp.get("curie") and e == sp["name"].lower():
            return sp["curie"]
    return None
