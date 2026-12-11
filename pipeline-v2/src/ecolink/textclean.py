"""Markdown -> plain prose.

The corpus is PDF-to-markdown output: headings, images, tables, LaTeX,
captions, HTML tags and link-wrapped citations are mixed into the text. This
module turns a paper into numbered sections of prose paragraphs and pulls out
the raw reference-list section for citation parsing.

Section numbers count headings in document order (0 = text before the first
heading), so `<section>` in a sentence ID points back at a heading in the
original file regardless of which paragraphs survive cleaning.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\((?:[^()\s]|\([^()\s]*\))*\)")
# [text](url) -- url may itself contain one level of parens (Elsevier refhub links do)
LINK_RE = re.compile(r"\[((?:\\.|[^\]\\])*)\]\((?:[^()\s]|\([^()\s]*\))*\)")
AUTOLINK_RE = re.compile(r"<(?:https?|ftp)://[^>\s]+>")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+")
SUP_RE = re.compile(r"<sup>(.*?)</sup>", re.S)
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|~<>$&%'\"])")
EMPHASIS_RE = re.compile(r"(\*{1,3})(?=\S)(.+?)(?<=\S)\1")
INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]{1,200}?)\$")
CAPTION_RE = re.compile(r"^(?:fig(?:ure)?s?\.?|table|plate|appendix|supplementary|photo)\s*[A-Z]?\d", re.I)

# Headings whose sections hold no claims about the study (compared after
# lowercasing and dropping everything but letters, so "a r t i c l e  i n f o"
# and "**Acknowledgements**" both match).
SKIP_SECTIONS = (
    "acknowledg", "funding", "conflictofinterest", "conflictsofinterest", "competinginterest",
    "declarationofcompeting", "authorcontribution", "contributions", "dataavailability",
    "availabilityofdata", "keywords", "articleinfo", "articlehistory", "abbreviations",
    "supplementary", "supportinginformation", "orcid", "ethics", "disclosure",
)
REFERENCE_SECTIONS = frozenset({  # exact match: "Reference sites" is a results heading
    "references", "reference", "literaturecited", "literature", "bibliography", "workscited",
    "referencescited", "citedliterature", "referencesandnotes", "literaturereferences",
})

SECTION_KINDS = (  # DocumentSectionEnum guesses, first match wins
    ("abstract", ("abstract", "summary", "highlights")),
    ("introduction", ("introduction", "background")),
    ("methods", ("method", "materials", "studysite", "studyarea", "sitedescription", "experimentaldesign",
                 "dataanalys", "statistic", "sampling", "fieldwork")),
    ("results", ("result",)),
    ("discussion", ("discussion",)),
    ("conclusion", ("conclusion", "implications", "managementimplications", "synthesis")),
)


def letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def heading_text(raw: str) -> str:
    """'**3.2. Methane flux**' -> '3.2. Methane flux'."""
    return re.sub(r"\s+", " ", inline_normalise(raw)).strip()


def section_kind(title: str) -> str | None:
    key = letters(title)
    for kind, needles in SECTION_KINDS:
        if any(key.startswith(n) or n in key for n in needles):
            return kind
    return None


def is_reference_heading(title: str) -> bool:
    return letters(title) in REFERENCE_SECTIONS


def is_skipped_heading(title: str) -> bool:
    key = letters(title)
    return any(key.startswith(s) for s in SKIP_SECTIONS)


def _simplify_math(expr: str) -> str:
    """'394.68 \\, \\mathrm{m^{-2}}' -> '394.68 m^-2'. Innermost braces first."""
    expr = re.sub(r"\\(?:,|;|:|!|quad|qquad)", " ", expr)
    expr = re.sub(r"\\(?:times|cdot)(?![a-zA-Z])", "×", expr)
    expr = re.sub(r"\\pm(?![a-zA-Z])", "±", expr)
    expr = re.sub(r"\\(?:leq?|le)(?![a-zA-Z])", "≤", expr)
    expr = re.sub(r"\\(?:geq?|ge)(?![a-zA-Z])", "≥", expr)
    expr = re.sub(r"\\(?:sim|approx)(?![a-zA-Z])", "~", expr)
    prev = None
    while prev != expr:
        prev = expr
        expr = re.sub(r"\^\{([^{}]*)\}", r"^\1", expr)
        expr = re.sub(r"_\{([^{}]*)\}", r"\1", expr)
        expr = re.sub(r"\\[a-zA-Z]+\s*\{([^{}]*)\}", r"\1", expr)
    expr = re.sub(r"_(\w)", r"\1", expr)
    expr = re.sub(r"\\([a-zA-Z]+)", r"\1", expr)  # \alpha -> alpha
    return re.sub(r"\s+", " ", expr.replace("{", "").replace("}", "")).strip()


def inline_normalise(text: str) -> str:
    """Strip inline markdown/HTML/LaTeX, keeping only the readable text."""
    text = IMAGE_RE.sub("", text)
    text = AUTOLINK_RE.sub("", text)
    prev = None
    while prev != text:  # links can nest: [[CrossRef]](url)
        prev, text = text, LINK_RE.sub(r"\1", text)
    text = SUP_RE.sub(lambda m: "^" + m.group(1).strip(), text)
    text = re.sub(r"<sub>(.*?)</sub>", r"\1", text, flags=re.S)
    text = TAG_RE.sub("", text)
    text = INLINE_MATH_RE.sub(lambda m: _simplify_math(m.group(1)), text)
    text = ESCAPE_RE.sub(r"\1", text)
    text = EMPHASIS_RE.sub(r"\2", text)
    text = text.replace("**", "")
    text = html.unescape(text)
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


@dataclass
class Section:
    number: int
    title: str
    kind: str | None = None
    paragraphs: list[str] = field(default_factory=list)


@dataclass
class CleanDoc:
    sections: list[Section]
    references_raw: str  # body of the reference-list section, untouched markdown


def _blocks(lines: list[str]) -> list[str]:
    """Blank-line separated blocks, each joined into one line."""
    blocks, cur = [], []
    for line in lines:
        if line.strip():
            cur.append(line.strip())
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return ["\n".join(b) for b in blocks]


def _is_non_prose_block(block: str) -> bool:
    first = block.lstrip()
    if first.startswith(("|", "$$", "```", "<table", "![", ">")) or first.startswith("\\["):
        return True
    if re.fullmatch(r"\(?\d+[a-z]?\)?", inline_normalise(first)):  # equation number
        return True
    return False


def _strip_list_marker(text: str) -> str:
    return re.sub(r"^\s*(?:[-*+•]|\d{1,2}[.)])\s+", "", text)


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?][\"'”’)\]]*$", text))


def _join(head: str, tail: str) -> str:
    if head.endswith("-") and not head.endswith(" -"):  # hyphenated across the break
        return head[:-1] + tail
    return head + " " + tail


def is_caption(paragraph: str) -> bool:
    return bool(CAPTION_RE.match(paragraph))


FLOAT_MAX_WORDS = 60  # longer pieces are real paragraphs, never skipped over when rejoining
REJOIN_LOOKBACK = 3


def _rejoin_target(pieces: list) -> int | None:
    """Index of the unfinished paragraph a lowercase continuation belongs to, if any.

    Up to REJOIN_LOOKBACK pieces are searched, skipping short finished ones
    (table footnotes, notes). An unfinished short line right after an earlier
    unfinished paragraph is a running header, so the earlier one is the target.
    """
    lo = max(0, len(pieces) - REJOIN_LOOKBACK)
    for k in range(len(pieces) - 1, lo - 1, -1):
        text = pieces[k][1]
        if not _ends_sentence(text):
            if len(text.split()) < 15 and k > lo and not _ends_sentence(pieces[k - 1][1]):
                return k - 1
            return k
        if len(text.split()) >= FLOAT_MAX_WORDS:
            return None
    return None


def is_prose(paragraph: str, min_words: int = 6) -> bool:
    if len(paragraph.split()) < min_words or not _ends_sentence(paragraph):
        return False
    if is_caption(paragraph) or re.search(r"©|all rights reserved|creative commons", paragraph, re.I):
        return False
    return True


def clean(markdown: str) -> CleanDoc:
    """Split a markdown paper into sections of prose paragraphs + raw references."""
    # drop display-math blocks first: they can span blank lines
    text = re.sub(r"\$\$.*?\$\$", "\n", markdown, flags=re.S)

    chunks: list[tuple[str, list[str], int]] = [("", [], 0)]  # (heading, body lines, char offset)
    offset = 0
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            chunks.append((m.group(2), [], offset))
        else:
            chunks[-1][1].append(line)
        offset += len(line) + 1

    sections: list[Section] = []
    pieces: list[tuple[Section, str]] = []
    references_raw = ""
    for number, (raw_title, body, start) in enumerate(chunks):
        title = heading_text(raw_title) if raw_title else ""
        # The bibliography is the first reference heading past the first 30% of the
        # file (earlier ones are cover pages, e.g. JSTOR's "REFERENCES" link box).
        # Everything after it is back matter; two-column layouts interleave the
        # reference list with acknowledgements etc., so it all goes to the parser,
        # which drops entries that don't look like references.
        if title and is_reference_heading(title) and start > 0.3 * len(text):
            references_raw = "\n".join(
                line for _, lines, _ in chunks[number:] for line in [""] + lines)
            break
        section = Section(number=number, title=title, kind=section_kind(title) if title else None)
        sections.append(section)
        if title and (is_skipped_heading(title) or is_reference_heading(title)):
            continue
        for block in _blocks(body):
            if _is_non_prose_block(block):
                continue
            para = inline_normalise(_strip_list_marker(block).replace("\n", " "))
            if not para or is_caption(para):
                continue
            # A page break can split a sentence, often with a figure, table footnote,
            # running header or even a heading in between: rejoin a lowercase start
            # onto the unfinished paragraph and drop the floats caught between.
            target = _rejoin_target(pieces) if re.match(r"[a-z]", para) else None
            if target is not None:
                del pieces[target + 1:]
                pieces[target] = (pieces[target][0], _join(pieces[target][1], para))
            else:
                pieces.append((section, para))
    for section, para in pieces:
        if is_prose(para):
            section.paragraphs.append(para)
    return CleanDoc(sections=sections, references_raw=references_raw)
