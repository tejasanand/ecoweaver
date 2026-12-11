"""Reference annotations (gold = human, silver = machine) and how a run compares to them.

Layout: `annotations/gold/<slug>.yaml` and `annotations/silver/<slug>.yaml`.
Gold wins when both exist. Two file formats are read:

    interstitial-camo-graphs/1   `graphs: [{finding_id, sentence, graph}]` (the Murphy gold)
    CAMO CausalGraph             `edges: [...]`; each edge's original_sentence is a finding

Reference findings are paraphrases without sentence IDs, so each one is
aligned to the run's sentence with the highest content-word overlap. A
finding is *found* when the causal stage said "yes" for that sentence and the
filter stage kept it, and *potential* when the causal stage said "maybe" and
the filter kept it (annotators could go either way). Runs without a filter
stage (older claims files) are judged on the causal stage alone. This is recall
only: references list the study's own findings, not every causal sentence. It
is a quick indicator, not the scoring subcommand.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ecolink.llm import verdict_of

DEFAULT_DIR = Path("annotations")
KINDS = ("gold", "silver")
MIN_OVERLAP = 0.3  # below this the best sentence isn't the finding's source
STOPWORDS = set(
    "the of and in a to was were as by for with on at or from that this is be than not no an are its it "
    "their which also these".split()
)


@dataclass
class Finding:
    id: str
    text: str


def kept(sentence: dict[str, Any], filter_stage: str = "filter") -> bool:
    """Not rejected by the filter stage. Unfiltered (or failed) counts as kept."""
    return (sentence.get(filter_stage) or {}).get("keep") is not False


@dataclass
class Match:
    finding: Finding
    sentence_id: str | None
    overlap: float
    verdict: str | None  # causal-stage verdict of the matched sentence: "yes" / "maybe" / "no" / None
    filter: dict[str, Any] | None = None  # filter-stage result of the matched sentence, if any

    @property
    def rejected(self) -> bool:
        return (self.filter or {}).get("keep") is False

    @property
    def found(self) -> bool:
        return self.verdict == "yes" and not self.rejected

    @property
    def potential(self) -> bool:
        return self.verdict == "maybe" and not self.rejected


@dataclass
class Comparison:
    kind: str | None = None  # "gold", "silver" or None when there is no reference
    reference_path: Path | None = None
    stage: str = "causal"
    findings: list[Finding] = field(default_factory=list)
    matches: list[Match] = field(default_factory=list)  # empty until the run has the stage
    claims_available: bool = False
    verdict_counts: dict[str, int] = field(default_factory=dict)  # over all run sentences
    filter_available: bool = False
    filter_counts: dict[str, int] = field(default_factory=dict)  # kept / failed / per rejection reason
    maybe_sentences: list[dict[str, Any]] = field(default_factory=list)  # kept "maybe" sentences
    # Kept "yes" sentences from this study that no reference finding aligned to. Possible false
    # positives only: references list each finding once, so restatements also land here.
    unmatched_yes: list[dict[str, Any]] = field(default_factory=list)
    other_work: list[dict[str, Any]] = field(default_factory=list)  # kept, source cited_work/background
    rejected: list[dict[str, Any]] = field(default_factory=list)  # yes/maybe sentences the filter dropped
    section_titles: dict[int, str] = field(default_factory=dict)
    claims: dict[str, Any] | None = None  # the whole claims file, for per-stage views

    @property
    def total(self) -> int:
        return len(self.findings)

    @property
    def found(self) -> int:
        return sum(m.found for m in self.matches)

    @property
    def potential(self) -> int:
        return sum(m.potential for m in self.matches)


def find_reference(slug: str, root: Path = DEFAULT_DIR) -> tuple[str, Path] | None:
    for kind in KINDS:
        path = root / kind / f"{slug}.yaml"
        if path.is_file():
            return kind, path
    return None


def load_findings(path: Path) -> list[Finding]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(data.get("graphs"), list):
        return [Finding(str(g.get("finding_id") or i), g["sentence"])
                for i, g in enumerate(data["graphs"], 1) if g.get("sentence")]
    edges = data.get("edges") or []
    return [Finding(str(e.get("id") or i), e["original_sentence"])
            for i, e in enumerate(edges, 1) if e.get("original_sentence")]


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def align(findings: list[Finding], sentences: list[dict[str, Any]], stage: str = "causal") -> list[Match]:
    sent_tokens = [(s, _tokens(s["text"])) for s in sentences]
    matches = []
    for f in findings:
        ft = _tokens(f.text)
        best, best_s = 0.0, None
        for s, st in sent_tokens:
            score = len(ft & st) / max(1, len(ft))
            if score > best:
                best, best_s = score, s
        if best_s is None or best < MIN_OVERLAP:
            matches.append(Match(f, None, best, None))
        else:
            matches.append(Match(f, best_s["id"], best, verdict_of(best_s.get(stage)), best_s.get("filter")))
    return matches


def compare(slug: str, claims_path: Path | None, root: Path = DEFAULT_DIR, stage: str = "causal") -> Comparison:
    ref = find_reference(slug, root)
    comp = Comparison(stage=stage)
    if ref:
        comp.kind, comp.reference_path = ref
        comp.findings = load_findings(comp.reference_path)
    if claims_path is None or not claims_path.is_file():
        return comp
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    comp.claims = claims
    sentences = claims.get("sentences", [])
    comp.section_titles = {sec["number"]: sec.get("title", "") for sec in claims.get("sections", [])}
    comp.claims_available = any(stage in s for s in sentences)
    if not comp.claims_available:
        return comp
    verdicts = {s["id"]: verdict_of(s.get(stage)) for s in sentences}
    comp.verdict_counts = {"sentences": len(verdicts)}
    for v, key in (("yes", "yes"), ("maybe", "maybe"), ("no", "no"), (None, "failed")):
        comp.verdict_counts[key] = sum(1 for x in verdicts.values() if x == v)
    candidates = [s for s in sentences if verdicts[s["id"]] in ("yes", "maybe")]

    comp.filter_available = any("filter" in s for s in candidates)
    if comp.filter_available:
        judged = [s["filter"] for s in candidates if "filter" in s]
        comp.filter_counts = {"kept": sum(1 for f in judged if f.get("keep") is True),
                              "failed": sum(1 for f in judged if f.get("keep") is None)}
        for f in judged:
            if f.get("keep") is False:
                reason = f.get("reason") or "rejected"
                comp.filter_counts[reason] = comp.filter_counts.get(reason, 0) + 1
        comp.rejected = [s for s in candidates if not kept(s)]
        comp.other_work = [s for s in candidates if kept(s)
                           and (s.get("filter") or {}).get("source") in ("cited_work", "background")]

    other = {s["id"] for s in comp.other_work}
    comp.maybe_sentences = [s for s in candidates if verdicts[s["id"]] == "maybe" and kept(s)]
    if comp.findings:
        comp.matches = align(comp.findings, sentences, stage)
        matched = {m.sentence_id for m in comp.matches if m.sentence_id}
        comp.unmatched_yes = [s for s in candidates if verdicts[s["id"]] == "yes" and kept(s)
                              and s["id"] not in matched and s["id"] not in other]
    return comp


def own_yes_count(comp: Comparison) -> int:
    """Kept "yes" sentences not attributed to other work: the false-positive denominator."""
    dropped = comp.other_work + comp.rejected  # disjoint: other_work only holds kept sentences
    return comp.verdict_counts.get("yes", 0) - sum(1 for s in dropped if verdict_of(s.get(comp.stage)) == "yes")
