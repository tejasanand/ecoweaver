"""Turn flat claims into CAMO graphs. Plain code, no model calls.

Output follows the gold file's layout (``interstitial-camo-graphs/1``): one small graph
per finding (a sentence), so a reviewer can check a finding against its sentence. A
merged per-paper ``CausalGraph`` with ``source_documents`` is written next to it.

Conventions copied from the human Murphy (2005) annotation:
  * null results: predicate ``causes``, ``negated: true``, ``causal_language: no_relationship``
  * mechanisms: an extra node for the mediator, referenced by ``mediation.mediator_node_ids``
  * comparator always present; ``not_addressed`` / ``not_reported`` when the paper is silent
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from typing import Dict, List, Optional

from . import claims as C
from . import config, corpus, taxa

SECTION_MAP = {"abstract": "abstract", "introduction": "introduction", "methods": "methods",
               "results": "results", "discussion": "discussion", "conclusion": "conclusion"}
EXPERIMENTAL = {"randomized_experiment", "quasi_experiment", "natural_experiment"}
NUM = r"(?<![A-Za-z/^.\d])(\d+(?:\.\d+)?)"     # not the 2 in "m2" or "m^2"


def _h(*parts, n: int = 4) -> str:
    return hashlib.sha1("\x00".join(map(str, parts)).encode()).hexdigest()[:n]


def _slugify(text: str, n: int = 50) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:n].rstrip("_") or "node"


WORD_NUMS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}


def dose_level_from_words(text: str) -> Optional[str]:
    t = (text or "").lower()
    if "intermediate" in t or "moderate" in t:
        return "intermediate"
    if re.search(r"\bvery high", t):
        return "very_high"
    if re.search(r"\bhigh(er|est)?\b", t):
        return "high"
    if re.search(r"\blow(er|est)?\b", t):
        return "low"
    return None


def parse_dose(text: str) -> Optional[Dict]:
    """'9 and 11 ramets/m2' -> {minimum_value: 9, maximum_value: 11, unit_text: 'ramets/m2', verbatim: ...}.

    CAMO requires a number in a QuantityValue, so a dose given only in words returns None
    (the builder records it as a dose level instead).
    """
    text = (text or "").strip()
    if not text:
        return None
    q: Dict = {"verbatim": text}
    digits = re.sub(r"\b(" + "|".join(WORD_NUMS) + r")\b", lambda m: WORD_NUMS[m.group(1).lower()], text, flags=re.I)
    nums = [float(x) for x in re.findall(NUM, digits)]
    if not nums:
        return None
    text = digits
    unit = re.search(NUM + r"\s*(%|[A-Za-zµ°][^\s,;)]*(?:\s*(?:/|per)\s*[A-Za-z0-9²]+)?)\s*$", text)
    if not unit:
        unit = re.search(NUM + r"\s*(%|[A-Za-zµ°][^\s,;)]*(?:\s*(?:/|per)\s*[A-Za-z0-9²]+)?)", text)
    if unit and unit.group(2).lower() not in {"and", "or", "to", "ramet", "of"}:
        q["unit_text"] = unit.group(2)
    low = text.lower()
    if len(nums) >= 2:
        q["minimum_value"], q["maximum_value"] = min(nums), max(nums)
    elif len(nums) == 1:
        if re.search(r"as (little|few|low) as|at least|more than|or more|or greater|over|above|>|≥", low):
            q["minimum_value"] = nums[0]
        elif re.search(r"up to|less than|under|below|<|≤|or less|or fewer", low):
            q["maximum_value"] = nums[0]
        else:
            q["numeric_value"] = nums[0]
    return q


class Builder:
    def __init__(self, paper: corpus.Paper, result: Dict, model: str = ""):
        self.paper = paper
        self.res = result
        self.legend = [taxa.Taxon(**t) for t in result.get("legend", [])]
        self.card = result.get("card") or {}
        self.design = result["design"]
        self.model = model or config.EXTRACT_MODEL
        self.now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    # ------------------------------------------------------------------------------ nodes
    def node(self, var: Dict, finding: str) -> Dict:
        entity = (var.get("entity") or "").strip()
        attr = (var.get("attribute") or "").strip()
        change = var.get("change") or C.NONE
        name = f"{entity} {attr}".strip() if attr and attr.lower() not in entity.lower() else entity
        curie = taxa.ground(entity, self.legend)
        etype = var.get("entity_type") or ("taxon" if curie else "environmental_variable")
        n: Dict = {"id": f"causal_mosaic:{_slugify(name)}_{_h(self.paper.slug, finding, name, change)}",
                   "name": name, "entity_type": etype, "entity_term": curie or entity}
        if attr:
            n["measured_attribute"] = attr
        if change and change != C.NONE:
            n["state_or_change_qualifier"] = change
        ls = var.get("life_stage")
        if ls and ls != C.NONE:
            n["life_stage"] = ls
        return n

    # ------------------------------------------------------------------------------ edges
    def edge(self, c: Dict, subj: Dict, obj: Dict, mediator: Optional[Dict]) -> Dict:
        lang = c.get("causal_language") or "direct_causal"
        negated = bool(c.get("negated")) or lang == "no_relationship"
        if negated:
            lang = "no_relationship"
        pred = c.get("predicate") or "causes"
        noncausal = ("associated_with", "correlated_with", "precedes")
        # CAMO rules: non-causal predicates carry only associational or null language, and
        # "causes" never carries associational language.
        if lang == "associational" and pred not in noncausal:
            pred = "associated_with"
        elif pred in noncausal and lang == "direct_causal":
            pred = "causes"                      # an unhedged causal verb outranks the predicate pick
        elif pred in noncausal and lang == "uncertain_causal":
            lang = "associational"               # "may be linked to" is a hedged association
        sents = [self.paper.by_id[s] for s in c["sentence_ids"]]
        e: Dict = {"id": f"causal_mosaic:edge_{_h(self.paper.slug, self.design, subj['id'], pred, obj['id'], c['sentence_ids'], n=8)}",
                   "subject": subj["id"], "predicate": pred, "object": obj["id"], "causal_language": lang}
        if negated:
            e["negated"] = True
        e["original_sentence"] = " ".join(s.text for s in sents)
        accounts = [a for a in (c.get("accounts") or []) if a in C.enums()["PhilosophicalAccountEnum"]]
        e["philosophical_accounts"] = accounts or self._default_accounts(c, mediator)

        evidence = c.get("evidence_type")
        if not evidence or evidence == C.NONE:
            evidence = self.card.get("study_design") if self.design != "generic" else C.NONE
        sig, method = c.get("significance", C.NONE), c.get("analysis_method", C.NONE)
        strength = {"status": "explicitly_asserted" if (sig not in (None, C.NONE) or method not in (None, C.NONE))
                    else "not_addressed"}
        if sig not in (None, C.NONE):
            strength["significance"] = sig
        if method not in (None, C.NONE):
            strength["analysis_method"] = method
        if self.design != "generic":
            e["strength"] = strength

        if self.design != "generic":
            ctype = c.get("comparator_type") or C.NONE
            if ctype != C.NONE:
                comp = {"status": "explicitly_asserted" if c.get("comparator") else "implicitly_assumed",
                        "comparator_type": ctype}
                if c.get("comparator"):
                    comp["comparator_description"] = c["comparator"]
                e["comparator"] = [comp]
            else:
                e["comparator"] = [{"status": "not_addressed", "comparator_type": "not_reported"}]

        if pred not in ("associated_with", "correlated_with") and self.design != "generic":
            d = {"status": "uncertain" if lang == "uncertain_causal" else "asserted"}
            if evidence in EXPERIMENTAL:
                d["evidence_for_direction"] = "natural_experiment" if evidence == "natural_experiment" else "experimental"
            elif evidence in ("theoretical", "expert_judgment", "modeling_simulation"):
                d["evidence_for_direction"] = "theoretical"
            e["direction"] = d

        dose = parse_dose(c.get("dose", ""))
        if dose:
            e["dose"] = dose
        level = c.get("dose_level") if c.get("dose_level") not in (None, C.NONE) else None
        if not dose and (c.get("dose") or "").strip():
            level = level or dose_level_from_words(c["dose"])          # "intermediate and higher densities"
        if level:
            e["dose_level"] = level
        if mediator is not None:
            e["mediation"] = {"status": "explicitly_asserted", "mediator_node_ids": [mediator["id"]]}
            if c.get("pathway"):
                e["mediation"]["pathway_description"] = c["pathway"]
        if c.get("scope") not in (None, C.NONE):
            e["scope"] = c["scope"]
        if (c.get("conditions") or "").strip():
            e["context_dependence"] = {"status": "explicitly_asserted", "scope_conditions": [c["conditions"].strip()]}
        te = {}
        if (c.get("time") or "").strip():
            te["time_since_intervention_text"] = c["time"].strip()
        seasons = c.get("seasons") or []
        if isinstance(seasons, str):                 # outside annotators sometimes write one string
            seasons = [seasons]
        seasons = [x for x in dict.fromkeys(seasons) if x in C.enums()["SeasonEnum"]]
        if seasons:
            te["observation_seasons"] = seasons
        if te:
            e["temporal_extent"] = te
        if evidence and evidence != C.NONE:
            e["evidential_basis"] = {"evidence_types": [evidence],
                                     "evidence_objects": ["mechanism" if mediator is not None else "correlation"]}
        eco = self.card.get("ecosystem")
        if eco and eco != C.NONE:
            e["ecosystem_context"] = eco
        e["source_spans"] = [self._span(s) for s in sents]
        e["annotator"] = f"camo_pipeline/{self.design}/{self.model}"
        e["annotation_timestamp"] = self.now
        notes = []
        if c.get("hedge"):
            notes.append(f"hedge: {c['hedge']}")
        if not dose and (c.get("dose") or "").strip():
            notes.append(f"dose (no number given): {c['dose'].strip()}")
        if notes:
            e["annotation_notes"] = "; ".join(notes)
        return e

    def _span(self, s: corpus.Sentence) -> Dict:
        span = {"text": self.paper.raw[s.start:s.end], "start_char": s.start, "end_char": s.end, "sentence_id": s.sid}
        if s.section in SECTION_MAP:
            span["section"] = SECTION_MAP[s.section]
        return span

    @staticmethod
    def _default_accounts(c: Dict, mediator) -> List[str]:
        if mediator is not None:
            return ["mechanistic"]
        if c.get("causal_language") == "associational":
            return ["regularity"]
        return ["interventionist"] if c.get("cause", {}).get("entity_type") == "management_intervention" else ["probabilistic"]

    # ------------------------------------------------------------------------------ graphs
    def provenance(self) -> Dict:
        return {"causal_mosaic_version": config.CAMO_VERSION, "created": self.now,
                "source_corpus": "308 Canadian restoration studies mapped by Alamenciak et al. 2023 (FACETS)",
                "project": config.PROJECT_NAME, "exporter_version": f"camo_pipeline design {self.design}"}

    def findings(self) -> List[Dict]:
        groups: Dict[str, List[Dict]] = {}
        for c in self.res["claims"]:
            groups.setdefault(c["sentence_ids"][0], []).append(c)
        order = {s.sid: i for i, s in enumerate(self.paper.sentences)}
        out = []
        for n, sid in enumerate(sorted(groups, key=lambda x: order.get(x, 0)), 1):
            fid = f"f{n}"
            nodes: Dict[str, Dict] = {}
            edges: List[Dict] = []
            seen_edges = set()
            for c in groups[sid]:
                subj = self.node(c["cause"], fid)
                obj = self.node(c["effect"], fid)
                if subj["id"] == obj["id"]:
                    continue
                med = None
                if (c.get("mediator") or "").strip():
                    med = self.node({"entity": c["mediator"].strip(), "entity_type": "environmental_process",
                                     "attribute": "", "change": c.get("mediator_change", C.NONE),
                                     "life_stage": C.NONE}, fid)
                for nd in (subj, obj, med):
                    if nd is not None:
                        nodes.setdefault(nd["id"], nd)
                e = self.edge(c, subj, obj, med)
                # the same pair in another season or at another dose is a different claim
                key = (e["subject"], e["predicate"], e["object"], e.get("negated", False),
                       tuple((e.get("temporal_extent") or {}).get("observation_seasons", [])),
                       (e.get("dose") or {}).get("verbatim"), e.get("dose_level"))
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edges.append(e)
            if not edges:
                continue
            out.append({"finding_id": fid, "sentence": self.paper.by_id[sid].text, "fit": "machine",
                        "graph": {"graph_id": f"{self.paper.slug}-{self.design}-{fid}",
                                  "schema_version": config.CAMO_VERSION, "provenance": self.provenance(),
                                  "nodes": list(nodes.values()), "edges": edges}})
        return out

    def source_document(self) -> Dict:
        m = self.paper.meta
        doc: Dict = {"document_id": self.paper.slug}
        if m.get("doi"):
            doc["doi"] = m["doi"]
        if m.get("title"):
            doc["title"] = m["title"]
        if m.get("authors"):
            doc["authors"] = [a.strip() for a in m["authors"].split(";") if a.strip()]
        if (m.get("year") or "").isdigit():
            doc["year"] = int(m["year"])
        if m.get("journal"):
            doc["journal"] = m["journal"]
        if self.card.get("study_design") not in (None, "", C.NONE):
            doc["study_design"] = self.card["study_design"]
        if self.card.get("country"):
            doc["study_country"] = self.card["country"]
        if self.card.get("province_or_state"):
            doc["study_state_or_province"] = self.card["province_or_state"]
        if self.card.get("study_period"):
            doc["study_temporal_note"] = self.card["study_period"]
        return doc

    def interstitial(self) -> Dict:
        return {"format": "interstitial-camo-graphs/1", "article": f"{self.paper.slug}.md",
                "citation": self._citation(), "exported_at": self.now,
                "camo": {"repository": "https://github.com/timalamenciak/causalmosaic",
                         "revision": (config.SCHEMA_PATH.parent / "REVISION").read_text().strip()
                         if (config.SCHEMA_PATH.parent / "REVISION").exists() else "",
                         "version": config.CAMO_VERSION},
                "pipeline": {"design": self.design, "model": self.model, "card": self.card},
                "graphs": self.findings()}

    def merged(self, findings: List[Dict]) -> Dict:
        nodes: Dict[str, Dict] = {}
        edges: List[Dict] = []
        for f in findings:
            for n in f["graph"]["nodes"]:
                nodes.setdefault(n["id"], n)
            edges.extend(f["graph"]["edges"])
        return {"graph_id": f"{self.paper.slug}-{self.design}", "schema_version": config.CAMO_VERSION,
                "provenance": self.provenance(), "source_documents": [self.source_document()],
                "nodes": list(nodes.values()), "edges": edges}

    def _citation(self) -> str:
        m = self.paper.meta
        return f"{m.get('authors', '').split(';')[0]} et al. {m.get('year', '')}. {m.get('title', '')}. {m.get('journal', '')}".strip()
