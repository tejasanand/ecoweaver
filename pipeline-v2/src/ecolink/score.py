"""Edge-level scoring of a run against a reference (`ecolink score`).

A reference finding is one sentence with a small CAMO graph; every edge in it
is scored as it stands (no merging, so two edges that differ only in dose are
two edges). The run's edges for a finding are the this_study claims extracted
from the sentence the finding aligns to (`annotations.align`), with exact
repeats in one sentence counted once, as `camo.build_graph` does. Scoring is
same-sentence only: an edge found from a different sentence does not count.
Each reference edge pairs with at most one run edge and vice versa.

Matching is word overlap, so it is approximate:
- causes match when they share a content word;
- effects match when half the smaller side's content words are shared,
  ignoring the paper's species names (they appear in most edges of a paper
  about those species, so they say little about *which* edge it is);
- abbreviated species ("S. canadensis") are expanded with the paper's own
  species list;
- abbreviations the paper defines ("gross ecosystem photosynthesis (GEP)")
  are expanded, also with a suffix ("GEPmax");
- a few chemical formulas and their names count as the same word (CO2 /
  carbon dioxide);
- words are reduced to a rough stem, so "restored" / "restoration" and
  "competitive" / "competition" match.

These rules were settled after a first look at the YKQQZV93 scores (a stricter
version gave 18/64 for wording reasons), so treat numbers as rough.

Reported:
    sentences   findings whose sentence stage 1 called yes / maybe
    recall      reference edges matched by a run edge / reference edges
    precision   run edges on reference sentences that match a reference edge /
                run edges on those sentences (other sentences have no reference)
    change      of the matched edges, how often the effect's direction agrees
    negation    of the matched edges, how often negation agrees
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ecolink import annotations, taxa

# reference state_or_change_qualifier -> the run's change vocabulary
CHANGE_ALIASES = {"suppressed": "decreased", "reduced": "decreased", "promoted": "increased",
                  "enhanced": "increased", "no_change": "unchanged"}


@dataclass
class Edge:
    cause: str
    effect: str
    negated: bool = False
    change: str | None = None
    edge: dict[str, Any] | None = None  # reference: the CAMO edge; run: the claim's details


# details slots compared on matched edges: (label, reference edge -> value, run details -> value)
def _first(x: Any) -> Any:
    return x[0] if isinstance(x, list) and x else x


SLOTS = (
    ("evidence type", lambda e: _first((e.get("evidential_basis") or {}).get("evidence_types")),
     lambda d: d.get("evidence_type")),
    ("significance", lambda e: (e.get("strength") or {}).get("significance"), lambda d: d.get("significance")),
    ("analysis method", lambda e: (e.get("strength") or {}).get("analysis_method"),
     lambda d: d.get("analysis_method")),
    ("direction", lambda e: (e.get("direction") or {}).get("status"), lambda d: d.get("direction")),
    ("comparator type", lambda e: (_first(e.get("comparator")) or {}).get("comparator_type"),
     lambda d: d.get("comparator_type")),
    ("scope", lambda e: e.get("scope"), lambda d: d.get("scope")),
    ("mediation present", lambda e: bool((e.get("mediation") or {}).get("status") == "explicitly_asserted"),
     lambda d: bool(d.get("mediator"))),
)


@dataclass
class FindingScore:
    finding_id: str
    sentence_id: str | None
    verdict: str | None
    reference: list[Edge]
    run: list[Edge]
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (reference index, run index)


@dataclass
class Score:
    kind: str | None
    findings: list[FindingScore]

    @property
    def ref_edges(self) -> int:
        return sum(len(f.reference) for f in self.findings)

    @property
    def run_edges(self) -> int:
        return sum(len(f.run) for f in self.findings)

    @property
    def matched(self) -> int:
        return sum(len(f.pairs) for f in self.findings)

    def agreement(self, what: str) -> tuple[int, int]:
        agree = total = 0
        for f in self.findings:
            for i, j in f.pairs:
                r, p = f.reference[i], f.run[j]
                if what == "negation":
                    total += 1
                    agree += r.negated == p.negated
                elif r.change and p.change:
                    total += 1
                    agree += CHANGE_ALIASES.get(r.change, r.change) == p.change
        return agree, total

    def slots(self) -> dict[str, dict[str, Any]]:
        """Per details slot, over matched edges where both sides have a value: agreement and
        the (reference, run) value pairs."""
        out: dict[str, dict[str, Any]] = {}
        for label, ref_get, run_get in SLOTS:
            pairs = []
            for f in self.findings:
                for i, j in f.pairs:
                    r, p = f.reference[i].edge, f.run[j].edge
                    if r is None or p is None:
                        continue
                    a, b = ref_get(r), run_get(p)
                    if a is not None and b is not None:
                        pairs.append((a, b))
            agree = sum(a == b for a, b in pairs)
            out[label] = {"agree": agree, "total": len(pairs),
                          "confusions": dict(Counter(f"{a} -> {b}" for a, b in pairs if a != b).most_common(4))}
        accounts = []
        for f in self.findings:
            for i, j in f.pairs:
                r, p = f.reference[i].edge, f.run[j].edge
                if r and p and p.get("accounts"):
                    accounts.append(bool(set(r.get("philosophical_accounts") or []) & set(p["accounts"])))
        out["accounts overlap"] = {"agree": sum(accounts), "total": len(accounts), "confusions": {}}
        return out

    def summary(self) -> dict[str, Any]:
        c_agree, c_total = self.agreement("change")
        n_agree, n_total = self.agreement("negation")
        return {
            "reference": self.kind,
            "findings": len(self.findings),
            "sentences_yes": sum(f.verdict == "yes" for f in self.findings),
            "sentences_maybe": sum(f.verdict == "maybe" for f in self.findings),
            "reference_edges": self.ref_edges,
            "run_edges_on_reference_sentences": self.run_edges,
            "matched": self.matched,
            "recall": round(self.matched / self.ref_edges, 3) if self.ref_edges else None,
            "precision": round(self.matched / self.run_edges, 3) if self.run_edges else None,
            "change_agreement": f"{c_agree}/{c_total}",
            "negation_agreement": f"{n_agree}/{n_total}",
            "details": {k: f"{v['agree']}/{v['total']}" for k, v in self.slots().items()},
        }


CHEMICALS = {"carbon dioxide": "co2", "methane": "ch4", "nitrous oxide": "n2o", "ammonium": "nh4",
             "nitrate": "no3", "phosphate": "po4", "dissolved organic carbon": "doc"}
SUFFIXES = ("ations", "ation", "ities", "ity", "ments", "ment", "ions", "ion", "ives", "ive", "ings", "ing",
            "ies", "ied", "ed", "es", "s", "y", "e")
ABBREV = re.compile(r"\(([A-Z][A-Za-z0-9]{1,9})(?:[,;][^()]*)?\)")


def _fold(word: str) -> str:
    """A rough stem: strip one common suffix, keeping at least 4 letters."""
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4 and not word.endswith("ss"):
            return word[: -len(suf)]
    return word


def _long_form(before: str, abbr: str) -> str | None:
    """Schwartz-Hearst style: the shortest run of words before "(ABBR)" whose letters
    contain the abbreviation's letters in order, the first one starting a word."""
    letters = [c.lower() for c in abbr if c.isalpha()]
    words_ = re.findall(r"[A-Za-z0-9-]+", before)[-(len(letters) + 5):]
    for start in range(len(words_) - 1, -1, -1):
        cand = " ".join(words_[start:])
        if not cand.lower().startswith(letters[0]):
            continue
        it = iter(cand.lower())
        if all(ch in it for ch in letters) and len(words_) - start <= len(letters) + 2:
            return cand
    return None


def abbreviations(texts: list[str]) -> dict[str, str]:
    """Abbreviations a paper defines in its own text: {"GEP": "gross ecosystem photosynthesis"}."""
    out: dict[str, str] = {}
    for text in texts:
        for m in ABBREV.finditer(text):
            abbr = m.group(1)
            if abbr in out or sum(c.isupper() for c in abbr) < 2:
                continue
            long = _long_form(text[: m.start()], abbr)
            if long:
                out[abbr] = long
                if abbr.endswith("s") and abbr[:-1] not in out:  # "GHGs" also defines "GHG"
                    out[abbr[:-1]] = long
    return out


def expand_abbreviations(text: str, abbrevs: dict[str, str]) -> str:
    """Replace each defined abbreviation, also one with a lowercase suffix (GEPmax)."""
    def sub(m: re.Match) -> str:
        token = m.group(0)
        for abbr in sorted(abbrevs, key=len, reverse=True):
            if token == abbr or (token.startswith(abbr) and token[len(abbr):].islower()):
                return f"{abbrevs[abbr]} {token[len(abbr):]}".strip()
        return token
    return re.sub(r"[A-Za-z][A-Za-z0-9]*", sub, text) if abbrevs else text


def words(text: str, species: list[dict[str, Any]], drop_species: bool = False,
          abbrevs: dict[str, str] | None = None) -> set[str]:
    text = taxa.expand(expand_abbreviations(text, abbrevs or {}), species).lower()
    for name, formula in CHEMICALS.items():
        text = re.sub(rf"\b{name}\b", formula, text)
    out = {_fold(w) for w in re.findall(r"[a-z0-9]+", text)
           if len(w) > 2 and w not in annotations.STOPWORDS}
    if drop_species:
        out -= {_fold(w) for sp in species for w in sp["name"].lower().split()}
    return out


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def edges_match(ref: Edge, run: Edge, species: list[dict[str, Any]],
                abbrevs: dict[str, str] | None = None) -> bool:
    def w(text: str, drop: bool = False) -> set[str]:
        return words(text, species, drop, abbrevs)

    if not w(ref.cause) & w(run.cause):
        return False
    a, b = w(ref.effect, True), w(run.effect, True)
    if not a or not b:  # an effect that is only a species name
        return _overlap(w(ref.effect), w(run.effect)) >= 0.5
    return _overlap(a, b) >= 0.5


def reference_edges(graph: dict[str, Any]) -> list[Edge]:
    """One Edge per CAMO edge, in file order (nothing merged)."""
    nodes = {n["id"]: n for n in graph.get("nodes") or []}
    out = []
    for e in graph.get("edges") or []:
        s, o = nodes.get(e["subject"]) or {}, nodes.get(e["object"]) or {}
        out.append(Edge(s.get("name", e["subject"]), o.get("name", e["object"]), bool(e.get("negated")),
                        change=o.get("state_or_change_qualifier"), edge=e))
    return out


def _name(var: dict[str, Any]) -> str:
    return " ".join(x for x in (var.get("entity"), var.get("attribute")) if x)


def run_edges(sentence: dict[str, Any]) -> list[Edge]:
    """The sentence's this_study claims, one per CAMO edge: like `camo.build_graph`, an exact
    repeat (same cause, predicate, effect, negation and amount) counts once."""
    claims = (sentence.get("extract") or {}).get("claims") or []
    stored = sentence.get("details") or {}
    if isinstance(stored.get("details"), list):  # details stage on master: answers keyed by claim number
        by_number = {d.get("claim"): d for d in stored["details"] if isinstance(d, dict)}
        details = {c.get("id") or "": by_number.get(k) for k, c in enumerate(claims, 1)}
    else:  # older shape (scratch branch): {claims: {claim id: details}}
        details = stored.get("claims") if isinstance(stored.get("claims"), dict) else {}
    out, seen = [], set()
    for c in claims:
        if c.get("source") != "this_study":
            continue
        key = (_name(c["cause"]), c.get("predicate"), _name(c["effect"]), bool(c.get("negated")), c.get("amount"))
        if key in seen:
            continue
        seen.add(key)
        out.append(Edge(key[0], key[2], key[3], c["effect"].get("change"), details.get(c.get("id") or "")))
    return out


def reference_graphs(path: Path) -> list[tuple[str, str, dict[str, Any]]]:
    """(finding id, sentence, graph) per finding, for both reference formats."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(data.get("graphs"), list):
        return [(str(g.get("finding_id") or i), g["sentence"], g.get("graph") or {})
                for i, g in enumerate(data["graphs"], 1) if g.get("sentence")]
    nodes = data.get("nodes") or []
    by_sentence: dict[str, list] = {}
    for e in data.get("edges") or []:
        if e.get("original_sentence"):
            by_sentence.setdefault(e["original_sentence"], []).append(e)
    return [(f"s{i}", text, {"nodes": nodes, "edges": edges})
            for i, (text, edges) in enumerate(by_sentence.items(), 1)]


def score(slug: str, claims_path: Path, root: Path = annotations.DEFAULT_DIR) -> Score | None:
    ref = annotations.find_reference(slug, root)
    if ref is None:
        return None
    kind, path = ref
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    sentences = claims.get("sentences", [])
    by_id = {s["id"]: s for s in sentences}
    species = ((claims.get("pipeline") or {}).get("ontology") or {}).get("species") or []
    abbrevs = abbreviations([s.get("text") or "" for s in sentences])
    graphs = reference_graphs(path)
    matches = annotations.align([annotations.Finding(fid, text) for fid, text, _ in graphs], sentences)
    out = []
    for (fid, _, graph), m in zip(graphs, matches):
        fs = FindingScore(fid, m.sentence_id, m.verdict, reference_edges(graph),
                          run_edges(by_id.get(m.sentence_id) or {}))
        used: set[int] = set()
        for i, r in enumerate(fs.reference):
            for j, p in enumerate(fs.run):
                if j not in used and edges_match(r, p, species, abbrevs):
                    used.add(j)
                    fs.pairs.append((i, j))
                    break
        out.append(fs)
    return Score(kind, out)


def report(sc: Score, verbose: bool = False) -> str:
    s = sc.summary()
    lines = [
        f"reference: {s['reference']} ({s['findings']} findings, {s['reference_edges']} edges)",
        f"  sentences: {s['sentences_yes']} yes, {s['sentences_maybe']} maybe (stage 1)",
        f"  edges recall:    {s['matched']}/{s['reference_edges']} = {s['recall']}",
        f"  edges precision: {s['matched']}/{s['run_edges_on_reference_sentences']} = {s['precision']} "
        "(run edges on reference sentences only)",
        f"  matched edges: change agrees {s['change_agreement']}, negation agrees {s['negation_agreement']}",
        "  (word-overlap matching, same sentence only: approximate)",
    ]
    slots = sc.slots()
    if any(v["total"] for v in slots.values()):
        lines.append("  details on matched edges (agree/compared; common disagreements reference -> run):")
        for label, v in slots.items():
            conf = ", ".join(f"{k} x{n}" for k, n in v["confusions"].items())
            lines.append(f"    {label:18} {v['agree']}/{v['total']}" + (f"   {conf}" if conf else ""))
    if verbose:
        for f in sc.findings:
            lines.append(f"{f.finding_id:5} {str(f.sentence_id).split('-', 1)[-1]:7} stage1={f.verdict}  "
                         f"reference {len(f.reference)}  matched {len(f.pairs)}  run {len(f.run)}")
            hit_r = {i for i, _ in f.pairs}
            hit_p = {j for _, j in f.pairs}
            for i, a in enumerate(f.reference):
                dose = (a.edge or {}).get("dose_level")
                lines.append(f"    {'+' if i in hit_r else '-'} ref: {a.cause} -> {a.effect}"
                             + (" (null)" if a.negated else "") + (f" [dose {dose}]" if dose else ""))
            for j, a in enumerate(f.run):
                if j not in hit_p:
                    lines.append(f"    ? run: {a.cause} -> {a.effect} ({a.change})" + (" (null)" if a.negated else ""))
    return "\n".join(lines)


def compare_references(gold_path: Path, other: dict[str, Any], species: list[dict[str, Any]]) -> dict[str, Any]:
    """How well another reference (e.g. silver) agrees with gold: findings and edges.

    Each gold finding is aligned to the other reference's finding with the most
    word overlap (`annotations.align`); edges are then matched as in `score`.
    """
    gold = reference_graphs(gold_path)
    theirs = [g for g in other.get("graphs") or [] if g.get("sentence")]
    sentences = [{"id": str(i), "text": g["sentence"]} for i, g in enumerate(theirs)]
    matches = annotations.align([annotations.Finding(fid, text) for fid, text, _ in gold], sentences)
    used_findings = {m.sentence_id for m in matches if m.sentence_id is not None}
    ref_total = matched = their_on_gold = 0
    for (fid, _, graph), m in zip(gold, matches):
        ref = reference_edges(graph)
        ref_total += len(ref)
        if m.sentence_id is None:
            continue
        run = reference_edges(theirs[int(m.sentence_id)].get("graph") or {})
        their_on_gold += len(run)
        used: set[int] = set()
        for r in ref:
            for j, p in enumerate(run):
                if j not in used and edges_match(r, p, species):
                    used.add(j)
                    break
        matched += len(used)
    return {
        "gold_findings": len(gold),
        "other_findings": len(theirs),
        "gold_findings_matched": sum(1 for m in matches if m.sentence_id is not None),
        "other_findings_not_in_gold": len(theirs) - len(used_findings),
        "gold_edges": ref_total,
        "edges_matched": matched,
        "edge_recall": round(matched / ref_total, 3) if ref_total else None,
        "edge_precision_on_gold_findings": round(matched / their_on_gold, 3) if their_on_gold else None,
    }
