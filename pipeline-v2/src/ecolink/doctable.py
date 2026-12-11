"""Document-ID lookup table.

Every document (a corpus paper, or any work cited by one) gets a short, stable
ID. The table is a hash table from *match keys* to document IDs, so the same
work cited in two papers resolves to one ID even when the two reference lists
format it differently. A document usually has several keys:

    doi:<doi>                          exact, when a DOI is known
    t:<surname>|<year>|<title words>   first-author surname + year + title
    raw:<normalised citation>          fallback when the title can't be parsed
    c:<citing id>|<surname>|<year>     in-text citation with no reference-list
                                       entry; scoped to the citing paper

Lookup tries every key of a reference; a hit on any key returns the existing
ID and the missing keys are added as aliases. A miss creates a new ID: the
first 10 hex characters of sha1(first key).

The table is persisted as JSON (`docs` = id -> record, `keys` = key -> id).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ID_LEN = 10
TITLE_WORDS = 12
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>\])]+(?:\([^\s()]*\)[^\s\"<>\])]*)*", re.I)


def fold(text: str) -> str:
    """Lowercase ASCII letters/digits/spaces only: accents and punctuation dropped."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def surname_key(name: str) -> str:
    return fold(name).replace(" ", "")


def normalise_doi(doi: str) -> str:
    return doi.strip().rstrip(".,;").lower()


def find_doi(text: str) -> str | None:
    m = DOI_RE.search(text)
    return normalise_doi(m.group(0)) if m else None


def keys_for(
    *, doi: str | None = None, surname: str | None = None, year: str | None = None,
    title: str | None = None, raw: str | None = None,
) -> list[str]:
    """Match keys for a document, most specific first."""
    keys = []
    if doi:
        keys.append(f"doi:{normalise_doi(doi)}")
    year4 = (year or "")[:4]
    title_words = fold(title or "").split()[:TITLE_WORDS]
    if surname and year4 and len(title_words) >= 3:
        keys.append(f"t:{surname_key(surname)}|{year4}|{' '.join(title_words)}")
    if raw and not keys:
        keys.append(f"raw:{fold(raw)}")
    return keys


@dataclass
class DocTable:
    docs: dict[str, dict[str, Any]] = field(default_factory=dict)
    keys: dict[str, str] = field(default_factory=dict)
    path: Path | None = None

    # --- persistence ---------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> DocTable:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(docs=data.get("docs", {}), keys=data.get("keys", {}), path=path)
        return cls(path=path)

    def save(self, path: Path | None = None) -> None:
        path = path or self.path
        if path is None:
            raise ValueError("no path to save the document table to")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps({"docs": self.docs, "keys": self.keys}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)

    # --- lookup / insert -----------------------------------------------------

    def lookup(self, keys: list[str]) -> str | None:
        for k in keys:
            if k in self.keys:
                return self.keys[k]
        return None

    def resolve(self, keys: list[str], record: dict[str, Any]) -> str:
        """Return the ID for `keys`, creating a document if none matches."""
        if not keys:
            raise ValueError("a document needs at least one match key")
        doc_id = self.lookup(keys)
        if doc_id is None:
            doc_id = self._new_id(keys[0])
            self.docs[doc_id] = {k: v for k, v in record.items() if v not in (None, "", [])}
        else:  # fill in fields we didn't know before (e.g. a DOI)
            doc = self.docs.setdefault(doc_id, {})
            for k, v in record.items():
                if v not in (None, "", []) and not doc.get(k):
                    doc[k] = v
        for k in keys:
            self.keys.setdefault(k, doc_id)
        return doc_id

    def _new_id(self, key: str) -> str:
        salt = 0
        while True:
            digest = hashlib.sha1(f"{key}#{salt}".encode() if salt else key.encode()).hexdigest()[:ID_LEN]
            if digest not in self.docs:
                return digest
            salt += 1

    # --- corpus --------------------------------------------------------------

    def register_paper(self, slug: str, meta: dict[str, str]) -> str:
        """Register a corpus paper from its index.csv row; returns its doc ID."""
        authors = [a.strip() for a in (meta.get("authors") or "").split(";") if a.strip()]
        surname = authors[0].split(",")[0] if authors else None
        keys = keys_for(doi=meta.get("doi"), surname=surname, year=meta.get("year"), title=meta.get("title"))
        keys.append(f"slug:{slug}")
        return self.resolve(keys, {
            "slug": slug, "doi": meta.get("doi"), "title": meta.get("title"),
            "authors": authors, "year": meta.get("year"), "journal": meta.get("journal"),
            "in_corpus": True,
        })

    def register_corpus(self, index: dict[str, dict[str, str]]) -> None:
        for slug, meta in index.items():
            self.register_paper(slug, meta)
