"""Sentence splitting and sentence IDs.

Sentence IDs are `<doc-id>-<section>-<sentence>`: the document's ID from the
document table, the section number (0 = before the first heading, then one per
heading in file order) and a 1-based sentence counter within the section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ecolink.citations import CITE_TOKEN_RE
from ecolink.textclean import Section

# Tokens that end with a period without ending a sentence.
ABBREVIATIONS = {  # units (ha, min, yr) deliberately absent: they often end sentences
    "al", "e.g", "i.e", "eg", "ie", "cf", "vs", "ca", "approx", "fig", "figs", "eq", "eqs", "no", "nos",
    "sp", "spp", "ssp", "subsp", "var", "cv", "ref", "refs", "tab", "vol", "pp", "p", "st", "dr", "mr",
    "mrs", "ms", "jr", "sr", "inc", "ltd", "corp", "dept", "univ", "resp", "mt", "sect", "ch", "ed",
    "eds", "av", "ave", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "aff", "sensu", "nr", "lat", "long",
}
BOUNDARY_RE = re.compile(r"[.!?][\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")


def split_sentences(paragraph: str) -> list[str]:
    sentences, start = [], 0
    for m in BOUNDARY_RE.finditer(paragraph):
        before = paragraph[start: m.start() + 1]
        token = re.search(r"(\S+)$", before)
        word = token.group(1).rstrip(".!?").lstrip("(\"'“") if token else ""
        if paragraph[m.start()] == ".":
            if word.lower() in ABBREVIATIONS:
                continue
            if re.fullmatch(r"(?:[A-Za-z]\.)*[A-Z]", word):  # initials, U.S.A, "S. fuscum"
                if not (word in "NSEW" and re.search(r"[°′″'\d]\s*\S$", before.rstrip("."))):  # "55° W."
                    continue
            if re.fullmatch(r"\d+", word) and re.match(r"\d", paragraph[m.end():]):  # "Fig. 2. 3"
                continue
        sentences.append(paragraph[start: m.end()].strip())
        start = m.end()
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    # A fragment of one or two words ("Rep.", "1.", "long.") is a missed abbreviation
    # or a list marker: glue it to its neighbour instead of giving it its own ID.
    merged: list[str] = []
    for s in sentences:
        if merged and (len(s.split()) < 3 or len(merged[-1].split()) < 3):
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged


@dataclass
class Sentence:
    id: str
    doc_id: str
    section: int
    index: int  # 1-based within the section
    section_title: str
    section_kind: str | None
    text: str  # citations rewritten as doc:<id>
    citations: list[str] = field(default_factory=list)  # doc IDs cited, in order
    annotations: dict = field(default_factory=dict)  # per-stage LLM output, keyed by stage name

    @property
    def ends_with_citation(self) -> bool:
        """True when the sentence's last clause is attributed to cited work."""
        return bool(re.search(r"\((?:[^()]*\bdoc:[0-9a-f]+[^()]*)\)[\s.;:!?\"'”’]*$", self.text))


def segment(doc_id: str, sections: list[Section]) -> list[Sentence]:
    out: list[Sentence] = []
    for sec in sections:
        n = 0
        for para in sec.paragraphs:
            for text in split_sentences(para):
                n += 1
                out.append(Sentence(
                    id=f"{doc_id}-{sec.number}-{n}", doc_id=doc_id, section=sec.number, index=n,
                    section_title=sec.title, section_kind=sec.kind, text=text,
                    citations=[t[4:] for t in CITE_TOKEN_RE.findall(text)],
                ))
    return out
