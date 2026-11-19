"""Read a corpus paper, find its sections, number its sentences and pack them into chunks.

Every sentence keeps its exact character offsets in the original markdown file, so any
claim built from it can quote the source verbatim (``raw[start:end] == span.text``).
The model sees a cleaned copy: citations, link markup and HTML tags removed.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

from . import config

# ------------------------------------------------------------------------------------- sections
REF_HEAD = re.compile(
    r"^(#+\s*|\*\*)?\s*\**\s*(references|literature cited|references cited|bibliography|works cited|"
    r"r[ée]f[ée]rences|cited literature|literature)\b", re.I)
SECTION_RULES = [
    ("abstract", re.compile(r"\babstract\b|\bsummary\b|r[ée]sum[ée]", re.I)),
    ("introduction", re.compile(r"introduction|background", re.I)),
    ("methods", re.compile(r"method|material|study (area|site)|site desc|experimental design|sampling|"
                           r"data analys|statistic|procedure|field work|study design", re.I)),
    ("results", re.compile(r"\bresults?\b", re.I)),
    ("discussion", re.compile(r"discussion", re.I)),
    ("conclusion", re.compile(r"conclusion|implication|recommendation|synthesis", re.I)),
    ("back", re.compile(r"acknowledg|appendix|supplementa|supporting information|author contrib|"
                        r"conflict of interest|data availability|funding", re.I)),
]
EXTRACT_SECTIONS = {"abstract", "results", "discussion", "conclusion"}

# --------------------------------------------------------------------------------- text cleaning
CITATION = re.compile(r"\s?\((?:[^()]|\([^()]*\))*?\b(1[89]|20)\d{2}[a-z]?\b(?:[^()]|\([^()]*\))*?\)")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
TAG = re.compile(r"<[^>]+>")
EMPH = re.compile(r"[*_`]+")
LATEX = re.compile(r"\$\s*([^$]{1,40}?)\s*\$")
CAPTION = re.compile(r"^\s*(\*\*)?\s*(fig(ure)?|table|plate)\.?\s*[0-9IVX]", re.I)
ABBREV = re.compile(r"\b(et al|e\.g|i\.e|cf|spp|sp|ssp|subsp|var|Fig|Figs|vs|approx|ca|no|Eq|resp|pers|comm|"
                    r"Dr|Mr|Ms|St|Mt|Co|Inc|Ltd|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$", re.I)


def clean(text: str) -> str:
    """Text the model sees. Drops citations ("(Smith 2001)"), links, tags and emphasis."""
    t = LINK.sub(r"\1", text)
    t = TAG.sub("", t)
    t = LATEX.sub(lambda m: m.group(1).replace("^", "").replace("{", "").replace("}", "").replace("\\", ""), t)
    t = CITATION.sub("", t)
    t = EMPH.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    return t


@dataclass
class Sentence:
    sid: str
    start: int
    end: int
    section: str
    paragraph: int
    raw: str
    text: str            # cleaned, for the model


@dataclass
class Paper:
    slug: str
    meta: Dict[str, str]
    raw: str
    sentences: List[Sentence]
    by_id: Dict[str, Sentence] = field(default_factory=dict)

    def __post_init__(self):
        self.by_id = {s.sid: s for s in self.sentences}

    @property
    def title(self) -> str:
        return self.meta.get("title") or self.slug

    def selected(self) -> List[Sentence]:
        """Sentences worth annotating: the paper's own findings, not its background or methods."""
        body = [s for s in self.sentences if s.section not in ("back",)]
        chosen = [s for s in body if s.section in EXTRACT_SECTIONS]
        # Poorly converted papers have few headings; fall back to everything but intro and methods.
        if len(chosen) < 0.25 * max(1, len(body)):
            chosen = [s for s in body if s.section not in ("introduction", "methods")]
        return [s for s in chosen if not CAPTION.match(s.raw)]

    def context_text(self, max_chars: int = 9000) -> str:
        """Abstract plus methods, for the one-off study-design summary."""
        parts = [s.text for s in self.sentences if s.section == "abstract"]
        parts += [s.text for s in self.sentences if s.section == "methods"]
        if len(" ".join(parts)) < 1500:      # no labelled methods: take the first part of the paper
            parts = [s.text for s in self.sentences[:120]]
        return " ".join(parts)[:max_chars]


# ------------------------------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def index() -> Dict[str, Dict[str, str]]:
    with open(config.CORPUS_DIR / "index.csv", encoding="utf-8") as f:
        return {row["slug"]: row for row in csv.DictReader(f)}


def _heading_section(line: str, current: str) -> str:
    h = line.strip().strip("#*_ \t:").strip()
    if not h or len(h) > 90:
        return current
    for name, rule in SECTION_RULES:
        if rule.search(h):
            return name
    return current


def _is_heading(s: str) -> bool:
    return s.startswith("#") or bool(re.fullmatch(r"\*\*[^*]{2,90}\*\*:?", s))


def _split_offsets(text: str, base: int):
    """Yield (start, end) of sentences in ``text``; offsets are absolute (``base`` added)."""
    start = 0
    for m in re.finditer(r"[.!?](?:[\"')\]]|</?\w+>|\*+)*\s+(?=[A-Z(\"'\[*])", text):
        end = m.start() + 1
        head = text[max(start, end - 12):end]
        if ABBREV.search(head):
            continue
        if re.search(r"(?:^|[\s(])[A-Z]\.$", text[max(start, end - 3):end]):   # "S. canadensis"
            continue
        seg = text[start:m.end()].rstrip()
        if seg.strip():
            s0 = start + (len(text[start:]) - len(text[start:].lstrip()))
            yield base + s0, base + start + len(seg)
        start = m.end()
    if text[start:].strip():
        s0 = start + (len(text[start:]) - len(text[start:].lstrip()))
        yield base + s0, base + len(text.rstrip())


def load_paper(slug: str) -> Paper:
    raw = (config.CORPUS_DIR / f"{slug}.md").read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines(keepends=True)
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    n = len(lines)
    section = "abstract" if re.search(r"^\W*abstract", raw[:4000], re.I | re.M) else "other"
    section = "other"
    paragraphs = []                       # (start, end, section)
    para_start = None
    para_end = None

    def flush():
        nonlocal para_start, para_end
        if para_start is not None:
            paragraphs.append((para_start, para_end, section))
        para_start = para_end = None

    for i, ln in enumerate(lines):
        s = ln.strip()
        if i > n * 0.4 and REF_HEAD.match(s):
            flush()
            break
        if not s:
            flush()
            continue
        if _is_heading(s):
            flush()
            section = _heading_section(s, section)
            continue
        if s.startswith("|") or s.startswith("![") or s.startswith("<img") or s.startswith("$$"):
            flush()
            continue
        if para_start is None:
            para_start = offsets[i] + (len(ln) - len(ln.lstrip()))
        para_end = offsets[i] + len(ln.rstrip())
    flush()

    sentences: List[Sentence] = []
    for p_idx, (a, b, sec) in enumerate(paragraphs):
        for s0, s1 in _split_offsets(raw[a:b], a):
            seg = raw[s0:s1]
            text = clean(seg)
            if len(text.split()) < 4:
                continue
            sentences.append(Sentence(f"s{len(sentences) + 1}", s0, s1, sec, p_idx, seg, text))
    return Paper(slug, index().get(slug, {"slug": slug}), raw, sentences)


# ------------------------------------------------------------------------------------- chunking
def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def chunks(sentences: List[Sentence], max_tokens: Optional[int] = None) -> List[List[Sentence]]:
    """Pack consecutive sentences into chunks, breaking at paragraph boundaries where possible."""
    max_tokens = max_tokens or config.CHUNK_TOKENS
    out: List[List[Sentence]] = []
    cur: List[Sentence] = []
    size = 0
    for s in sentences:
        t = approx_tokens(s.text) + 4
        if cur and size + t > max_tokens:
            # prefer to cut where a new paragraph starts
            cut = len(cur)
            for k in range(len(cur) - 1, max(0, len(cur) - 6), -1):
                if cur[k].paragraph != cur[k - 1].paragraph:
                    cut = k
                    break
            out.append(cur[:cut])
            cur = cur[cut:]
            size = sum(approx_tokens(x.text) + 4 for x in cur)
        cur.append(s)
        size += t
    if cur:
        out.append(cur)
    return out


def render(sentences: List[Sentence]) -> str:
    return "\n".join(f"[{s.sid}] ({s.section}) {s.text}" for s in sentences)
