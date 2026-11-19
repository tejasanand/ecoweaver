"""LLM-as-judge with a measured error rate.

A judge model reads the source sentence and a plain-language rendering of one edge and
answers five yes/no questions (rubric below). Two safeguards against judge bias and
circular validation:

* The judge is a different model family (DeepSeek) from the extractor (Qwen).
* Before its verdicts are used, the judge is calibrated on the gold annotation: every gold
  edge (should be accepted) plus copies with one known error planted (should be rejected).
  This gives the judge's sensitivity and specificity per error type. Judged precision on
  a prediction set is then corrected for the judge's own error rate (Rogan-Gladen).
"""
from __future__ import annotations

import copy
import os
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

from .. import config, llm
from .load import EdgeRec
from .similarity import direction

_BASE = """You check one machine-made causal annotation against the source text from an ecology paper. Judge only from the source text, not from outside knowledge.

Answer each question:
- supported: does the source text state this claim, with the same cause and the same effect? "yes", "partly" (right idea but a part is wrong or too broad), or "no".
- roles_ok: is the cause really the cause and the effect really the effect (not reversed)?
- direction_ok: are the directions of change right (what went up, what went down)? true if no direction is given and the text gives none.
- strength_ok: does the stated strength match the wording? "direct" = an unhedged causal verb; "hedged" = may, might, could, suggests, appears, likely, or a recommendation; "associational" = a comparison or co-occurrence with no causal verb; "null result" = the text says there was no effect or no difference.
- null_ok: is the claim correctly marked (or not marked) as a null result?
Give a one-sentence reason."""

_V2_NOTES = """

How to read the annotation:
- A claim may be the authors' interpretation of their results. "Density X gave the lowest number of seedlings" supports "density X decreased the number of seedlings". Judge whether the claim is a fair reading of what the authors say, not whether they proved it.
- For a treatment or planting density, [present], [introduced] and [increased] on the cause all mean "the treatment was applied (at that level)".
- For a null result, the effect has no direction to check: direction_ok is true unless a stated direction contradicts the text."""

# v1: strict wording. v2: adds reading notes. Both are kept because the calibration showed the
# trade-off: v2 accepts more correct edges and catches fewer planted errors.
RUBRICS = {"v1": _BASE, "v2": _BASE + _V2_NOTES}
RUBRIC_VERSION = os.environ.get("CAMO_JUDGE_RUBRIC", "v1")
SYSTEM = RUBRICS[RUBRIC_VERSION]

SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "string", "enum": ["yes", "partly", "no"]},
        "roles_ok": {"type": "boolean"},
        "direction_ok": {"type": "boolean"},
        "strength_ok": {"type": "boolean"},
        "null_ok": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["supported", "roles_ok", "direction_ok", "strength_ok", "null_ok", "reason"],
    "additionalProperties": False,
}

LANG = {"direct_causal": "direct", "uncertain_causal": "hedged", "associational": "associational",
        "no_relationship": "null result"}


def render(r: EdgeRec) -> str:
    def var(n: Dict) -> str:
        q = n.get("state_or_change_qualifier")
        return f"{n.get('name', '?')}" + (f" [{q}]" if q else " [no direction stated]")
    lines = [f"CAUSE: {var(r.subj)}",
             f"RELATION: {r.edge.get('predicate', 'causes')}" + (" (NULL RESULT: no effect found)" if r.null else ""),
             f"EFFECT: {var(r.obj)}",
             f"STRENGTH: {LANG.get(r.edge.get('causal_language'), r.edge.get('causal_language'))}"]
    if r.mediators:
        lines.append("MECHANISM: via " + ", ".join(m.get("name", "") for m in r.mediators))
    if r.edge.get("dose", {}).get("verbatim"):
        lines.append(f"DOSE: {r.edge['dose']['verbatim']}")
    return "\n".join(lines)


def judge_one(source: str, r: EdgeRec, model: Optional[str] = None) -> Dict:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"SOURCE TEXT:\n{source}\n\nANNOTATION:\n{render(r)}"}]
    for attempt, limit in enumerate((400, 700)):
        try:
            return llm.chat_json(msgs, SCHEMA, stage="judge", model=model or config.JUDGE_MODEL, max_tokens=limit,
                                 temperature=0.0 if attempt == 0 else 0.3)
        except llm.LLMError as exc:
            last = str(exc)[:200]
    return {"supported": "error", "reason": last}


def accepted(v: Dict) -> bool:
    return v.get("supported") == "yes" and all(v.get(k) for k in ("roles_ok", "direction_ok", "strength_ok", "null_ok"))


# ------------------------------------------------------------------------------------ corruptions
def _with(r: EdgeRec, **kw) -> EdgeRec:
    c = copy.deepcopy(r)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def corruptions(r: EdgeRec, others: List[EdgeRec], rng: random.Random) -> List[Tuple[str, EdgeRec]]:
    out = []
    d = direction(r.obj, r.null)
    if d in ("UP", "DOWN"):
        o = copy.deepcopy(r.obj)
        o["state_or_change_qualifier"] = "decreased" if d == "UP" else "increased"
        out.append(("flip_direction", _with(r, obj=o)))
    e = copy.deepcopy(r.edge)
    if r.null:
        e["negated"] = False
        e["causal_language"] = "direct_causal"
    else:
        e["negated"] = True
        e["causal_language"] = "no_relationship"
    out.append(("flip_null", _with(r, edge=e)))
    if r.edge.get("causal_language") == "uncertain_causal":
        e2 = copy.deepcopy(r.edge)
        e2["causal_language"] = "direct_causal"
        out.append(("drop_hedge", _with(r, edge=e2)))
    out.append(("swap_roles", _with(r, subj=copy.deepcopy(r.obj), obj=copy.deepcopy(r.subj))))
    pool = [x for x in others if x.obj.get("name") != r.obj.get("name") and x.finding != r.finding]
    if pool:
        out.append(("wrong_effect", _with(r, obj=copy.deepcopy(rng.choice(pool).obj))))
    return out


def calibrate(gold: Dict[str, List[EdgeRec]], model: Optional[str] = None, seed: int = 7) -> Dict:
    rng = random.Random(seed)
    items: List[Tuple[str, EdgeRec]] = []
    for doc, recs in gold.items():
        for r in recs:
            items.append(("true", r))
            items.extend(corruptions(r, recs, rng))
    with ThreadPoolExecutor(max_workers=config.CONCURRENCY) as ex:
        verdicts = list(ex.map(lambda it: judge_one(it[1].sentence, it[1], model), items))
    by_kind: Dict[str, List[bool]] = {}
    errors = 0
    for (kind, _), v in zip(items, verdicts):
        if v.get("supported") == "error":          # endpoint failure: no verdict, not a rejection
            errors += 1
            continue
        by_kind.setdefault(kind, []).append(accepted(v))
    sens = sum(by_kind.get("true", [])) / max(1, len(by_kind.get("true", [])))
    wrong = [a for k, vs in by_kind.items() if k != "true" for a in vs]
    spec = 1 - sum(wrong) / max(1, len(wrong))
    return {
        "model": model or config.JUDGE_MODEL,
        "rubric": RUBRIC_VERSION,
        "errors_excluded": errors,
        "error_reasons": sorted({v.get("reason", "")[:120] for v in verdicts if v.get("supported") == "error"})[:5],
        "n_true": len(by_kind.get("true", [])),
        "sensitivity": round(sens, 3),
        "specificity": round(spec, 3),
        "caught_by_error_type": {k: {"n": len(v), "caught": round(1 - sum(v) / len(v), 3)}
                                 for k, v in by_kind.items() if k != "true"},
        "examples": [{"kind": k, "verdict": v} for (k, _), v in list(zip(items, verdicts))[:6]],
    }


def judge_predictions(pred: Dict[str, List[EdgeRec]], calib: Optional[Dict] = None,
                      model: Optional[str] = None, limit: Optional[int] = None) -> Dict:
    recs = [r for rs in pred.values() for r in rs]
    if limit and len(recs) > limit:
        recs = random.Random(11).sample(recs, limit)
    with ThreadPoolExecutor(max_workers=config.CONCURRENCY) as ex:
        verdicts = list(ex.map(lambda r: judge_one(r.sentence, r, model), recs))
    errors = sum(1 for v in verdicts if v.get("supported") == "error")
    pairs = [(r, v) for r, v in zip(recs, verdicts) if v.get("supported") != "error"]
    recs, verdicts = [p[0] for p in pairs], [p[1] for p in pairs]
    acc = sum(accepted(v) for v in verdicts) / max(1, len(verdicts))
    out = {"judged": len(verdicts), "errors_excluded": errors, "accepted": round(acc, 3),
           "flags": {k: round(sum(1 for v in verdicts if v.get(k) is False) / max(1, len(verdicts)), 3)
                     for k in ("roles_ok", "direction_ok", "strength_ok", "null_ok")},
           "supported": {s: sum(1 for v in verdicts if v.get("supported") == s) for s in ("yes", "partly", "no", "error")}}
    if calib:
        se, sp = calib["sensitivity"], calib["specificity"]
        if se + sp - 1 > 0.05:
            out["corrected_precision"] = round(min(1.0, max(0.0, (acc + sp - 1) / (se + sp - 1))), 3)
    out["rejected_examples"] = [{"claim": render(r), "source": r.sentence[:300], "verdict": v}
                                for r, v in zip(recs, verdicts) if not accepted(v)][:15]
    return out
