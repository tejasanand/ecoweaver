"""JSON Schemas for what the model returns, built from CAMO's own enums.

The model never writes CAMO directly. It fills a small, flat "claim" record; plain code
(``build.py``) turns claims into CAMO nodes and edges. Enum values are read from the
LinkML schema at run time, so a CAMO upgrade flows through without editing this file.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

from . import config

NONE = "none"   # sentinel for "the sentence does not say"; avoids nullable types in guided decoding


@lru_cache(maxsize=1)
def enums() -> Dict[str, List[str]]:
    import warnings
    warnings.filterwarnings("ignore")
    from linkml_runtime.utils.schemaview import SchemaView
    sv = SchemaView(str(config.SCHEMA_PATH))
    return {name: list(sv.get_enum(name).permissible_values) for name in sv.all_enums()}


def e(name: str, with_none: bool = True) -> Dict:
    vals = list(enums()[name])
    if with_none:
        vals = vals + [NONE]
    return {"type": "string", "enum": vals}


PREDICATES = ["causes", "contributes_to", "prevents", "enables", "disrupts",
              "associated_with", "correlated_with", "precedes"]
CHANGES = ["increased", "decreased", "present", "absent", "introduced", "removed",
           "unchanged", "occurred", "initiated", "terminated", NONE]


def var_schema() -> Dict:
    return {
        "type": "object",
        "properties": {
            "entity": {"type": "string"},
            "entity_type": e("EntityTypeEnum", with_none=False),
            "attribute": {"type": "string"},
            "change": {"type": "string", "enum": CHANGES},
            "life_stage": e("LifeStageEnum"),
        },
        "required": ["entity", "entity_type", "change"],
        "additionalProperties": False,
    }


def nuance_props() -> Dict:
    return {
        "causal_language": e("ClaimStrengthEnum", with_none=False),
        "hedge": {"type": "string"},
        "mediator": {"type": "string"},
        "mediator_change": {"type": "string", "enum": CHANGES},
        "pathway": {"type": "string"},
        "dose": {"type": "string"},
        "dose_level": e("DoseLevelEnum"),
        "comparator_type": e("ComparatorTypeEnum"),
        "comparator": {"type": "string"},
        "evidence_type": e("EvidenceTypeEnum"),
        "significance": e("SignificanceEnum"),
        "analysis_method": e("AnalysisMethodEnum"),
        "scope": e("ScopeEnum"),
        "conditions": {"type": "string"},
        "time": {"type": "string"},
        "seasons": {"type": "array", "items": e("SeasonEnum", with_none=False)},
        "accounts": {"type": "array", "items": e("PhilosophicalAccountEnum", with_none=False), "minItems": 1},
    }


def _obj(props: Dict, required=None) -> Dict:
    return {"type": "object", "properties": props, "required": list(props) if required is None else required,
            "additionalProperties": False}


# Nuance fields are optional: the model writes one only when the sentence states it. Requiring
# all of them tripled the output length (about 340 tokens per claim) on the shared endpoint.
NUANCE_REQUIRED = ["causal_language", "accounts"]


def _list(key: str, item: Dict) -> Dict:
    return _obj({key: {"type": "array", "items": item}})


# Design A: one call per chunk returns complete claims.
def schema_a() -> Dict:
    item = _obj({"sentence_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                 "cause": var_schema(), "predicate": {"type": "string", "enum": PREDICATES},
                 "effect": var_schema(), "negated": {"type": "boolean"}, **nuance_props()},
                required=["sentence_ids", "cause", "predicate", "effect", "negated"] + NUANCE_REQUIRED)
    return _list("claims", item)


# Design B, stage 1: which sentences carry the study's own causal claims.
def schema_b_find() -> Dict:
    item = _obj({"sentence_id": {"type": "string"},
                 "kind": {"type": "string", "enum": ["result", "null_result", "interpretation",
                                                     "mechanism", "prediction", "recommendation"]}})
    return _list("sentences", item)


# Design B, stage 2: cause, effect, predicate per selected sentence.
def schema_b_core() -> Dict:
    item = _obj({"sentence_id": {"type": "string"}, "cause": var_schema(),
                 "predicate": {"type": "string", "enum": PREDICATES}, "effect": var_schema(),
                 "negated": {"type": "boolean"}})
    return _list("claims", item)


# Design B, stage 3: nuance for numbered core claims.
def schema_b_nuance() -> Dict:
    item = _obj({"claim": {"type": "integer"}, **nuance_props()}, required=["claim"] + NUANCE_REQUIRED)
    return _list("nuance", item)


# Generic baseline: what an off-the-shelf "extract cause and effect" prompt returns.
def schema_generic() -> Dict:
    item = _obj({"sentence_id": {"type": "string"}, "cause": {"type": "string"},
                 "relation": {"type": "string"}, "effect": {"type": "string"}})
    return _list("relations", item)


# One call per paper: study design, used as context and as the default evidence type.
def schema_card() -> Dict:
    return _obj({
        "study_design": e("EvidenceTypeEnum"),
        "design_summary": {"type": "string"},
        "treatments": {"type": "array", "items": {"type": "string"}},
        "comparison": {"type": "string"},
        "location": {"type": "string"},
        "country": {"type": "string"},
        "province_or_state": {"type": "string"},
        "study_period": {"type": "string"},
        "ecosystem": e("EcosystemFunctionalGroupEnum"),
    })
