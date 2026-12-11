"""Reference lists and in-text citations.

`parse_references` turns a paper's reference section into `Reference`s
(first-author surname, year, title, DOI, list number). `Citations` registers
every reference in the document table and rewrites in-text citations in a
paragraph to document IDs:

    (Vasander and Kettunen, 2006; Vitt, 2006)  ->  (doc:1a2b3c4d5e; doc:6f7a8b9c0d)
    Anand et al. (2005) found                  ->  Anand et al. (doc:...) found
    ... blue carbon [2, 3].                    ->  ... blue carbon (doc:...; doc:...).

Author-year citations are matched on first-author surname + year (+ second
author for "X and Y" when several entries share a surname and year).
Bracketed numeric citations are matched on the reference number. An
author-year citation with no matching entry still gets an ID, scoped to the
citing paper (see doctable). Superscript numeric citations are not handled
yet: they are indistinguishable from units and footnote marks without more
context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ecolink.doctable import DocTable, find_doi, fold, keys_for, surname_key
from ecolink.textclean import URL_RE, inline_normalise

YEAR = r"(?:1[89]\d\d|20\d\d)"
YEAR_RE = re.compile(rf"\b({YEAR})([a-z])?\b")
CITE_TOKEN_RE = re.compile(r"doc:[0-9a-f]+")

NAME = r"(?:(?:van|von|de|der|den|du|da|di|le|la|del|dos|ter)\s+)*[A-Z][\w'’\-‐]*"
AUTHORS = rf"{NAME}(?:\s+(?:et\s+al\.?|(?:and|&)\s+{NAME})|\s+[A-Z][\w'’\-‐]*)*?"
YEARS = rf"{YEAR}[a-z]?(?:\s*,\s*(?:{YEAR}[a-z]?|[a-z]\b))*"
# inside parentheses: "Vitt, 2006", "Wang and Mulligan 2006a, b", "Houben et al. 2016"
PAREN_CITE_RE = re.compile(rf"(?P<auth>{AUTHORS})\s*,?\s+(?P<years>{YEARS})(?![\w\-–])")
# narrative: "Anand et al. (2005)", "Schelske et al. (1994, 1996)"
NARRATIVE_CITE_RE = re.compile(rf"(?P<auth>{AUTHORS})\s+\((?P<years>{YEARS})\)")
PAREN_GROUP_RE = re.compile(r"\(([^()]*)\)")
NUMERIC_CITE_RE = re.compile(r"\[(\d{1,3}(?:\s*[,–\-]\s*\d{1,3})*)\]")

NAME_PARTICLES = {"and", "van", "von", "der", "den", "del", "dos", "ter", "des", "eds", "editors"}
NOT_NAMES = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "spring", "summer", "autumn", "fall", "winter", "in", "since",
    "from", "until", "during", "before", "after", "between", "and", "the", "table", "fig", "figure",
    "see", "eg", "ie", "cf", "also", "reviewed", "but", "by", "of", "for", "to", "on", "at", "both",
}


@dataclass
class Reference:
    text: str  # cleaned entry text
    surname: str | None = None
    authors_text: str = ""  # everything before the year (author-year) or title
    year: str | None = None  # 4 digits
    suffix: str = ""  # "a" in 2013a
    title: str | None = None
    doi: str | None = None
    number: int | None = None  # numbered lists

    @property
    def year_key(self) -> str:
        return (self.year or "") + self.suffix


# --- reference-list parsing ---------------------------------------------------

def split_entries(raw: str) -> list[str]:
    """One string per reference: bullets, numbered items or blank-line paragraphs."""
    entries: list[list[str]] = []
    new_entry = True
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            new_entry = True
            continue
        starts_item = re.match(r"^(?:[-*•]\s+|\[?\d{1,3}[.)\]]\s+|\(\d{1,3}\)\s+|\*\*\d{1,3}\.?\*\*)", s)
        if new_entry or starts_item or not entries:
            entries.append([s])
        else:
            entries[-1].append(s)
        new_entry = False
    return [" ".join(e) for e in entries]


def _first_surname(authors: str) -> str | None:
    head = re.split(r"[,;(]|\s+(?:and|&)\s+", authors.strip(), maxsplit=1)[0].strip()
    # Vancouver "Chmura GL" / "Smith J.R." -> drop trailing initials
    head = re.sub(r"(?:\s+(?:[A-Z]{1,3}|(?:[A-Z]\.-?)+))+$", "", head).strip(" .")
    return head or None


def _title_after(text: str) -> str | None:
    """First sentence-like span of `text`: up to a '.', '?' or '!' that ends a word."""
    text = text.lstrip(" .,:;)")
    m = re.search(r"(?<!\b[A-Z])[.?!](?=\s|$)", text)
    title = (text[: m.end()] if m else text).strip(" .")
    return title if len(title.split()) >= 2 else None


AUTHOR_START_RE = re.compile(
    r"^(?:(?:van|von|de|der|den|du|da|di|le|la|del|dos|ter)\s+)*[A-Z][\w'’\-‐]+(?:[ -][A-Z][\w'’\-‐]+){0,4}"
    rf"(?:,|\s+[A-Z]{{1,3}}\b|\.?\s+\(?{YEAR})"  # "Smith," / Vancouver "Smith JR" / "IPCC 2007"
)


def looks_like_reference(text: str) -> bool:
    m = AUTHOR_START_RE.match(text)
    first = fold(text.split()[0])  # "The Weather Network, 2013." is fine; "In 2006 we ..." is prose
    return bool(m) and (first == "the" or first not in NOT_NAMES) and bool(YEAR_RE.search(text))


def parse_reference(entry: str) -> Reference | None:
    doi = find_doi(entry)
    text = re.sub(r"<span[^>]*>\s*</span>", "", entry)
    text = inline_normalise(text)
    text = URL_RE.sub("", text)
    text = re.sub(r"\[(?:CrossRef|PubMed|Google Scholar|Green Version|CAS|Web of Science)\]", "", text, flags=re.I)
    text = re.sub(r"\bdoi:\s*\S+", "", text, flags=re.I)
    text = re.sub(r"^\s*[-*•]\s+", "", text)
    number = None
    m = re.match(r"^(?:\[(\d{1,3})\]|\((\d{1,3})\)|(\d{1,3})[.)]?)\s+", text)  # [1] / (1) / 1.
    if m:
        number, text = int(next(g for g in m.groups() if g)), text[m.end():]
    # PDF conversion sometimes glues the previous entry's page range on: "587–606. Waddington, J.M."
    text = re.sub(r"^(?:[\d–\-]+[.,;]?\s+)+(?=[A-Z])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 15 or len(text) > 2000:
        return None
    if number is None and not looks_like_reference(text):
        return None  # prose or a fragment caught in the reference region

    ref = Reference(text=text, doi=doi, number=number)
    ym = YEAR_RE.search(text)
    if ym:
        ref.year, ref.suffix = ym.group(1), ym.group(2) or ""
    prefix = text[: ym.start()] if ym else text
    # Year-first styles have only names before the year; Vancouver has the title there too.
    title_words = [w for w in re.findall(r"\b[a-z]{3,}\b", prefix) if w not in NAME_PARTICLES]
    year_first = bool(ym) and len(prefix) < 600 and len(title_words) <= 2
    if year_first:  # Elsevier / APA / Harvard: authors, year, title
        ref.authors_text = prefix
        ref.title = _title_after(re.sub(r"^[a-z]?\)?", "", text[ym.end():]))
    else:  # Vancouver / MDPI: authors. Title. Journal year
        # authors end at "Smith JR. " / "Kemp, D. " / "et al. ", not at "J. P.; Jobling"
        am = re.search(r"(?:\bet al|\b[A-Z]{1,3}|\b[A-Z]\.)\.\s+(?=[^\s.;,][^.;,]{2})", text)
        ref.authors_text = text[: am.end()] if am else ""
        ref.title = _title_after(text[am.end():]) if am else None
    ref.surname = _first_surname(ref.authors_text or text)
    return ref


def parse_references(raw: str) -> list[Reference]:
    refs = [r for r in (parse_reference(e) for e in split_entries(raw)) if r]
    if refs and sum(r.number is not None for r in refs) < len(refs) / 2:
        for r in refs:  # unnumbered list: a stray leading number isn't a label
            r.number = None
    return refs


# --- in-text citation resolution ---------------------------------------------

def _expand_years(years: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"\s*,\s*", years.strip()):
        if re.fullmatch(r"[a-z]", part) and out:  # "2006a, b"
            out.append(out[-1][:4] + part)
        elif part:
            out.append(part)
    return out


def _expand_numbers(spec: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", spec):
        m = re.fullmatch(r"(\d+)\s*[–\-]\s*(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.extend(range(a, b + 1) if 0 <= b - a <= 50 else [a, b])
        elif part.strip().isdigit():
            out.append(int(part))
    return out


@dataclass
class Citations:
    """Reference list of one paper, bound to the shared document table."""

    table: DocTable
    citing_id: str
    refs: list[Reference] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)  # parallel to refs
    unresolved: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ids = [self._register(r) for r in self.refs]
        self._by_year: dict[tuple[str, str], list[int]] = {}
        for i, r in enumerate(self.refs):
            if r.surname and r.year:
                sk = surname_key(r.surname)
                self._by_year.setdefault((sk, r.year_key), []).append(i)
                if r.suffix:
                    self._by_year.setdefault((sk, r.year), []).append(i)
        self._by_number = {r.number: i for i, r in enumerate(self.refs) if r.number is not None}
        self.numeric = bool(self._by_number)

    def _register(self, ref: Reference) -> str:
        keys = keys_for(doi=ref.doi, surname=ref.surname, year=ref.year, title=ref.title, raw=ref.text)
        doc_id = self.table.resolve(keys, {
            "citation": ref.text[:600], "doi": ref.doi, "title": ref.title,
            "first_author": ref.surname, "year": ref.year,
        })
        cited_by = self.table.docs[doc_id].setdefault("cited_by", [])
        if self.citing_id not in cited_by and doc_id != self.citing_id:
            cited_by.append(self.citing_id)
        return doc_id

    # --- lookups ---------------------------------------------------------------

    def _author_year(self, authors: str, year: str) -> str | None:
        """Doc ID for one author-year citation, or None if it isn't one."""
        lead = re.split(r"\s+(?:et\s+al\b|and\s|&)", authors)[0].strip()
        words = re.findall(r"[A-Z][\w'’\-‐]*", lead)
        m = re.search(rf"(?:and|&)\s+({NAME})", authors)
        second = fold(m.group(1)) if m else None
        # "Environment Canada" is one name; "In Anand et al." has a leading word to skip
        candidates = [lead] + words
        for cand in candidates:
            sk = surname_key(cand)
            hits = self._by_year.get((sk, year)) or self._by_year.get((sk, year[:4]))
            if hits:
                if len(hits) > 1 and second:
                    hits = [i for i in hits if second in fold(self.refs[i].authors_text)] or hits
                return self.ids[hits[0]]
        while words and fold(words[0]) in NOT_NAMES:
            words.pop(0)
        if not words or any(fold(w) in NOT_NAMES for w in words):  # "June 2006", "Fig 2011"
            return None
        surname = words[0]
        # A citation we couldn't find in the reference list: still give it an ID
        self.unresolved.append(f"{authors} {year}")
        key = f"c:{self.citing_id}|{surname_key(surname)}|{year}"
        return self.table.resolve([key], {"citation": f"{authors} {year}", "first_author": surname,
                                          "year": year[:4], "provisional": True, "cited_by": [self.citing_id]})

    def _cite_ids(self, authors: str, years: str) -> list[str] | None:
        ids = [self._author_year(authors.strip(), y) for y in _expand_years(years)]
        return ids if ids and all(ids) else None

    # --- rewriting -------------------------------------------------------------

    def replace(self, text: str) -> tuple[str, list[str]]:
        """Rewrite in-text citations in `text` as doc IDs; returns (text, ids in order)."""

        def paren_cite(m: re.Match) -> str:
            ids = self._cite_ids(m.group("auth"), m.group("years"))
            return "; ".join(f"doc:{i}" for i in ids) if ids else m.group(0)

        def paren_group(m: re.Match) -> str:
            inner = m.group(1)
            if not YEAR_RE.search(inner):
                return m.group(0)
            return "(" + PAREN_CITE_RE.sub(paren_cite, inner) + ")"

        def narrative(m: re.Match) -> str:
            ids = self._cite_ids(m.group("auth"), m.group("years"))
            if not ids:
                return m.group(0)
            return m.group("auth") + " (" + "; ".join(f"doc:{i}" for i in ids) + ")"

        def numeric(m: re.Match) -> str:
            idx = [self._by_number.get(n) for n in _expand_numbers(m.group(1))]
            if not idx or any(i is None for i in idx):
                return m.group(0)
            return "(" + "; ".join(f"doc:{self.ids[i]}" for i in idx) + ")"

        text = NARRATIVE_CITE_RE.sub(narrative, text)
        text = PAREN_GROUP_RE.sub(paren_group, text)
        if self.numeric:
            text = NUMERIC_CITE_RE.sub(numeric, text)
        return text, [t[4:] for t in CITE_TOKEN_RE.findall(text)]
