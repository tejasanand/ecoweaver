"""Locate papers in the corpus and load their text and index metadata."""

from __future__ import annotations

import csv
import difflib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CORPUS = Path("corpus")
INDEX_NAME = "index.csv"


class PaperNotFound(LookupError):
    pass


@dataclass
class Paper:
    """One input paper: its slug (filename stem), path, full text and index row."""

    slug: str
    path: Path
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return self.metadata.get("title") or self.slug


def resolve(name: str, corpus_dir: Path = DEFAULT_CORPUS) -> Path:
    """Resolve a paper argument to a file.

    Accepts a path (``corpus/2F76GVEE.md``), a filename (``2F76GVEE.md``) or a
    bare slug (``2F76GVEE``, case-insensitive).
    """
    direct = Path(name)
    if direct.is_file():
        return direct

    candidates = [corpus_dir / name, corpus_dir / f"{name}.md"]
    for c in candidates:
        if c.is_file():
            return c

    papers = sorted(p for p in corpus_dir.glob("*.md")) if corpus_dir.is_dir() else []
    by_stem = {p.stem.lower(): p for p in papers}
    stem = Path(name).stem.lower()
    if stem in by_stem:
        return by_stem[stem]

    msg = f"paper {name!r} not found in {corpus_dir}/"
    close = difflib.get_close_matches(stem, by_stem, n=3, cutoff=0.6)
    if close:
        msg += "; did you mean: " + ", ".join(by_stem[c].name for c in close) + "?"
    raise PaperNotFound(msg)


def load_index(corpus_dir: Path = DEFAULT_CORPUS) -> dict[str, dict[str, str]]:
    """Read corpus/index.csv keyed by slug. Missing index -> empty mapping."""
    index_path = corpus_dir / INDEX_NAME
    if not index_path.is_file():
        return {}
    with index_path.open(newline="", encoding="utf-8-sig") as fh:
        return {row["slug"]: row for row in csv.DictReader(fh) if row.get("slug")}


def load(name: str, corpus_dir: Path = DEFAULT_CORPUS) -> Paper:
    path = resolve(name, corpus_dir)
    slug = path.stem
    meta = load_index(path.parent).get(slug, {})
    return Paper(slug=slug, path=path, text=path.read_text(encoding="utf-8"), metadata=meta)
