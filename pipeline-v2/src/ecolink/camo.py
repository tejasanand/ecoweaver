"""CAMO (Causal Mosaic schema) helpers.

Graphs are plain dicts keyed by CAMO slot names, so they serialise straight to
YAML that validates against ../causalmosaic/causalmosaic.yaml with
``linkml-validate -s causalmosaic.yaml <graph>.camo.yaml``.

The lookup tables below mirror enum annotations in the schema (version
``SCHEMA_VERSION``). tests/test_camo.py checks them against the schema file
when ../causalmosaic is present, so drift is caught rather than silent.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from ecolink import __version__
from ecolink.corpus import Paper

SCHEMA_VERSION = "0.10.0"

# CausalPredicateEnum -> `sign` annotation
PREDICATE_SIGN: dict[str, str] = {
    "causes": "positive",
    "contributes_to": "positive",
    "associated_with": "unspecified",
    "prevents": "negative",
    "enables": "positive",
    "disrupts": "negative",
    "regulates": "variable",
    "mediates": "pathway",
    "moderates": "modifier",
    "precedes": "temporal",
    "correlated_with": "unspecified",
}

# StateOrChangeQualifierEnum -> `rosetta_prefix` annotation
ROSETTA_PREFIX: dict[str, str] = {
    "increased": "increased",
    "decreased": "decreased",
    "present": "presence of",
    "absent": "absence of",
    "introduced": "introduction of",
    "removed": "removal of",
    "unchanged": "no change in",
    "occurred": "",
    "initiated": "initiation of",
    "terminated": "cessation of",
    "ongoing": "continuation of",
    "interrupted": "interrupted",
    "aborted": "aborted",
}

ENTITY_TYPES = (
    "environmental_variable",
    "composite_variable",
    "environmental_process",
    "management_intervention",
    "taxon",
)

DIRECTION_STATUSES = ("asserted", "uncertain", "bidirectional", "not_addressed")

# Enums the details stage fills (CAMO 0.10.0). The model picks from these lists; the
# builder only writes a value that is in them.
EVIDENCE_TYPES = (
    "randomized_experiment", "natural_experiment", "quasi_experiment", "observational_longitudinal",
    "observational_cross_sectional", "mechanistic_study", "structural_equation_model", "meta_analysis",
    "systematic_review", "modeling_simulation", "expert_judgment", "case_study", "theoretical",
    "indigenous_knowledge", "practitioner_experience",
)
PHILOSOPHICAL_ACCOUNTS = ("counterfactual", "probabilistic", "interventionist", "transmission", "mechanistic",
                          "regularity", "inus_component", "agency")
COMPARATOR_TYPES = ("untreated_control", "reference_undisturbed", "pre_treatment_baseline", "alternative_treatment",
                    "passive_management_arm", "spatial_or_temporal_control", "alternative_dose_level",
                    "not_reported", "not_applicable")
DOSE_LEVELS = ("absent", "low", "intermediate", "high", "very_high", "higher_than_comparator",
               "lower_than_comparator", "not_specified")
SIGNIFICANCE = ("significant", "not_significant", "marginal", "not_tested", "not_reported")
ANALYSIS_METHODS = ("anova", "manova", "mixed_model", "regression", "ordination", "multivariate_other",
                    "nonparametric", "bayesian", "descriptive_only", "not_reported")
SCOPES = ("assertional", "contingent", "prototypical", "universal", "unclear")

# Further edge slots the details stage fills (CAMO 0.10.0); tests check them against the schema.
FEATURE_ASSERTIONS = ("explicitly_asserted", "implicitly_assumed", "explicitly_denied", "not_addressed")
FEATURE_SLOTS = ("necessity", "sufficiency", "temporal_ordering", "specificity", "stability", "proportionality")
DETERMINISM = ("deterministic_process", "indeterministic_process", "epistemic_probability_only", "ambiguous",
               "not_addressed")
PROXIMATE_DISTAL = ("proximate", "distal", "both_specified", "not_addressed")
CONTRIBUTING_SOLE = ("sole_cause", "contributing_cause", "not_addressed")
REVERSIBILITY = ("reversible", "irreversible", "partially_reversible", "hysteresis", "not_addressed")
EFFECT_METRICS = ("raw_mean_difference", "standardized_mean_difference", "log_response_ratio", "percent_change",
                  "risk_ratio", "odds_ratio", "correlation_coefficient", "regression_coefficient",
                  "variance_explained", "other")
STRENGTH_QUALITATIVE = ("strong", "moderate", "weak", "negligible", "not_specified")
DOSE_RESPONSE_SHAPES = ("monotonic", "threshold", "saturating", "unimodal", "none", "not_reported")
INTERACTION_TYPES = ("synergistic", "antagonistic", "qualitative", "quantitative", "not_specified")
SEASONS = ("early_spring", "mid_spring", "late_spring", "spring", "early_summer", "summer", "autumn", "winter",
           "growing_season", "dormant_season")
# EcosystemFunctionalGroupEnum (IUCN Global Ecosystem Typology level 3), for the study card
ECOSYSTEMS = (
    "tropical_subtropical_lowland_rainforests", "tropical_subtropical_dry_forests_and_thickets",
    "tropical_subtropical_montane_rainforests", "tropical_heath_forests",
    "boreal_and_temperate_high_montane_forests_and_woodlands", "deciduous_temperate_forests",
    "oceanic_cool_temperate_rainforests", "warm_temperate_laurophyll_forests",
    "temperate_pyric_humid_forests", "temperate_pyric_sclerophyll_forests_and_woodlands",
    "seasonally_dry_tropical_shrublands", "seasonally_dry_temperate_heaths_and_shrublands",
    "cool_temperate_heathlands", "young_rocky_pavements_screes_and_lava_flows", "trophic_savannas",
    "pyric_tussock_savannas", "hummock_savannas", "temperate_woodlands",
    "temperate_subhumid_grasslands", "semi_desert_steppe",
    "succulent_or_thorny_deserts_and_semi_deserts", "sclerophyll_hot_deserts_and_semi_deserts",
    "cool_deserts_and_semi_deserts", "hyper_arid_deserts",
    "ice_sheets_glaciers_and_perennial_snowfields",
    "polar_alpine_cliffs_screes_outcrops_and_lava_flows", "polar_tundra_and_deserts",
    "temperate_alpine_grasslands_and_shrublands", "sown_pastures_and_fields", "plantations",
    "urban_and_industrial_ecosystems", "derived_semi_natural_pastures_and_oldfields", "aerobic_caves",
    "endolithic_systems", "anthropogenic_subterranean_voids", "underground_streams_and_pools",
    "groundwater_ecosystems", "water_pipes_and_subterranean_canals", "flooded_mines_and_other_voids",
    "anchialine_caves", "anchialine_pools", "sea_caves", "tropical_flooded_forests_and_peat_forests",
    "subtropical_temperate_forested_wetlands", "permanent_marshes", "seasonal_floodplain_marshes",
    "episodic_arid_floodplains", "boreal_temperate_and_montane_peat_bogs", "boreal_and_temperate_fens",
    "permanent_upland_streams", "permanent_lowland_rivers", "freeze_thaw_rivers_and_streams",
    "seasonal_upland_streams", "seasonal_lowland_rivers", "episodic_arid_rivers",
    "large_lowland_rivers", "large_permanent_freshwater_lakes", "small_permanent_freshwater_lakes",
    "seasonal_freshwater_lakes", "freeze_thaw_freshwater_lakes", "ephemeral_freshwater_lakes",
    "permanent_salt_and_soda_lakes", "ephemeral_salt_lakes", "artesian_springs_and_oases",
    "geothermal_pools_and_wetlands", "subglacial_lakes", "large_reservoirs", "rice_paddies",
    "freshwater_aquafarms", "canals_ditches_and_drains", "deepwater_coastal_inlets",
    "permanently_open_riverine_estuaries_and_bays", "intermittently_closed_and_open_lakes_and_lagoons",
    "seagrass_meadows", "kelp_forests", "photic_coral_reefs", "shellfish_beds_and_reefs",
    "photo_limited_marine_animal_forests", "subtidal_rocky_reefs", "subtidal_sand_beds",
    "subtidal_mud_plains", "upwelling_zones", "rhodolith_maerl_beds", "epipelagic_ocean_waters",
    "mesopelagic_ocean_waters", "bathypelagic_ocean_waters", "abyssopelagic_ocean_waters", "sea_ice",
    "continental_and_island_slopes", "submarine_canyons", "abyssal_plains",
    "seamounts_ridges_and_plateaus", "deepwater_biogenic_beds", "hadal_trenches_and_troughs",
    "chemosynthetically_based_ecosystems", "submerged_artificial_structures", "rocky_shorelines",
    "muddy_shorelines", "sandy_shorelines", "boulder_and_cobble_shores",
    "coastal_shrublands_and_grasslands", "large_seabird_and_pinniped_colonies", "artificial_shorelines",
    "coastal_river_deltas", "intertidal_forests_and_shrublands", "coastal_saltmarshes_and_reedbeds",
    "tropical_alpine_grasslands_and_herbfields", "annual_croplands", "constructed_lacustrine_wetlands",
    "marine_aquafarms"
)

# EvidenceTypeEnum -> DirectionEvidenceEnum, for direction.evidence_for_direction
DIRECTION_EVIDENCE = {
    "randomized_experiment": "experimental", "quasi_experiment": "experimental",
    "mechanistic_study": "experimental", "natural_experiment": "natural_experiment",
    "structural_equation_model": "structural_model", "observational_longitudinal": "temporal_precedence",
    "theoretical": "theoretical", "modeling_simulation": "theoretical", "expert_judgment": "theoretical",
}

Graph = dict[str, Any]


def empty_graph(paper: Paper) -> Graph:
    """A CAMO CausalGraph for `paper` with metadata but no nodes or edges."""
    source_document: dict[str, Any] = {"document_id": paper.slug}
    meta = paper.metadata
    for key in ("doi", "title", "journal"):
        if meta.get(key):
            source_document[key] = meta[key]
    if meta.get("authors"):  # multivalued in CAMO; index.csv separates with ';'
        source_document["authors"] = [a.strip() for a in meta["authors"].split(";") if a.strip()]
    if (meta.get("year") or "").isdigit():
        source_document["year"] = int(meta["year"])

    return {
        "graph_id": f"ecolink:{paper.slug}",
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "ontology_framework": "ELMO + CAMO",
            "causal_mosaic_version": SCHEMA_VERSION,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_corpus": str(paper.path),
            "exporter_version": f"ecolink-{__version__}",
        },
        "source_document": source_document,
        "source_documents": [dict(source_document)],  # copy: avoids YAML anchors
        "nodes": [],
        "edges": [],
    }


# --- claims -> CAMO ----------------------------------------------------------

# Fallback for the required `philosophical_accounts` when a claim has no details (the details
# stage was off or its batch failed): a plain association or a null result rests on regularity;
# a causal claim on counterfactual dependence. Every edge that uses it says so in `annotation_notes`.
PLACEHOLDER_ACCOUNTS = {"associational": ["regularity"], "no_relationship": ["regularity"]}
DEFAULT_ACCOUNTS = ["counterfactual"]
PLACEHOLDER_NOTE = "philosophical_accounts is a placeholder (ecolink, no details for this claim)"

# Dose words in an extracted `amount` -> DoseLevelEnum, used when the details stage gave none.
_DOSE_WORDS = (("very high", "very_high"), ("intermediate", "intermediate"), ("moderate", "intermediate"),
               ("medium", "intermediate"), ("higher", "high"), ("high", "high"), ("heavy", "high"),
               ("lower", "low"), ("low", "low"), ("light", "low"))


def dose_level_from_words(amount: str | None) -> str | None:
    """'intermediate' -> intermediate, 'heavy grazing' -> high; None when no level word is used."""
    text = (amount or "").lower()
    for word, level in _DOSE_WORDS:
        if re.search(rf"\b{word}\b", text):
            return level
    return None


def _hash(*parts: Any, n: int = 4) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:n]


def _slug(text: str, n: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n] or "node"


def resolve(var: dict[str, Any], entities: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    """The variable with the ontology step's name and term (``entity``, ``term``).

    A variable whose entity was grounded to a species is a taxon.
    """
    info = (entities or {}).get(var["entity"]) or {}
    out = {**var, "entity": info.get("name") or var["entity"], "term": info.get("term")}
    if out["term"]:
        out["entity_type"] = "taxon"
    return out


def node_key(var: dict[str, Any]) -> tuple[str, str, str, str]:
    """Variables with the same entity (or term), attribute, change and type are one node."""
    return ((var.get("term") or var["entity"]).lower(), (var.get("attribute") or "").lower(),
            var.get("change") or "", var.get("entity_type") or "")


def make_node(var: dict[str, Any], doc_id: str) -> dict[str, Any]:
    """A CausalNode from a resolved variable. entity_term is the CURIE when the ontology
    step found one, else the entity text (a placeholder)."""
    name = " ".join(x for x in (var["entity"], var.get("attribute")) if x)
    change = var.get("change")
    node: dict[str, Any] = {
        "id": f"causal_mosaic:{_slug(' '.join(x for x in (name, change) if x))}_{_hash(doc_id, *node_key(var))}",
        "name": name,
    }
    if var.get("entity_type"):
        node["entity_type"] = var["entity_type"]
    node["entity_term"] = var.get("term") or var["entity"]
    if var.get("attribute"):
        node["measured_attribute"] = var["attribute"]
    if change:
        node["state_or_change_qualifier"] = change
    return node


NON_CAUSAL_PREDICATES = ("associated_with", "correlated_with", "precedes")


def consistent_strength(predicate: str, language: str) -> tuple[str, str, str | None]:
    """Apply the CausalEdge rules on predicate vs causal_language; conflicts go to the weaker claim.

    - associated_with / correlated_with / precedes only carry associational or no_relationship
    - causes never carries associational
    Returns (predicate, causal_language, note about the change or None).
    """
    if predicate in NON_CAUSAL_PREDICATES and language not in ("associational", "no_relationship"):
        return predicate, "associational", f"causal_language {language} -> associational ({predicate})"
    if predicate == "causes" and language == "associational":
        return "associated_with", language, "predicate causes -> associated_with (associational language)"
    return predicate, language, None


def _pick(value: Any, allowed: tuple[str, ...]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def _dose(d: dict[str, Any]) -> dict[str, Any] | None:
    """QuantityValue from the details' dose numbers; None without a number (CAMO needs one)."""
    low, high = d.get("dose_min"), d.get("dose_max")
    if low is None and high is None:
        return None
    q: dict[str, Any] = ({"numeric_value": float(low if low is not None else high)}
                         if low is None or high is None or low == high
                         else {"minimum_value": float(min(low, high)), "maximum_value": float(max(low, high))})
    if d.get("dose_unit"):
        q["unit_text"] = d["dose_unit"]
    if d.get("dose_text"):
        q["verbatim"] = d["dose_text"]
    return q


def _strength(d: dict[str, Any]) -> dict[str, Any] | None:
    """StrengthAnnotation: test, P value, effect size and dose-response, whatever the details give."""
    s: dict[str, Any] = {}
    for key, slot, allowed in (("significance", "significance", SIGNIFICANCE),
                               ("analysis_method", "analysis_method", ANALYSIS_METHODS),
                               ("effect_metric", "effect_metric", EFFECT_METRICS),
                               ("strength", "qualitative_descriptor", STRENGTH_QUALITATIVE),
                               ("dose_response_shape", "dose_response_shape", DOSE_RESPONSE_SHAPES)):
        if _pick(d.get(key), allowed):
            s[slot] = d[key]
    if isinstance(d.get("p_value"), (int, float)):
        s["p_value"] = float(d["p_value"])
    if d.get("effect_size"):
        s["quantitative_value"] = d["effect_size"]
    if isinstance(d.get("effect_value"), (int, float)):
        s["quantitative_numeric"] = float(d["effect_value"])
    if "dose_response_shape" in s:
        s["dose_response"] = s["dose_response_shape"] != "none"
    return {"status": "explicitly_asserted", **s} if s else None


def _temporal_extent(d: dict[str, Any]) -> dict[str, Any] | None:
    t: dict[str, Any] = {}
    for key, slot in (("duration", "duration_text"), ("time_since", "time_since_intervention_text"),
                      ("observation_grain", "observation_grain")):
        if d.get(key):
            t[slot] = d[key]
    for key, slot in (("duration_months", "duration_months"), ("lag_months", "lag_months"),
                      ("time_since_months", "time_since_intervention_months")):
        if isinstance(d.get(key), (int, float)):
            t[slot] = float(d[key])
    seasons = [x for x in d.get("seasons") or [] if x in SEASONS]
    if seasons:
        t["observation_seasons"] = seasons
    return t or None


def detail_slots(claim: dict[str, Any], card: dict[str, Any] | None, mediator_id: str | None,
                 predicate: str, language: str, moderator_id: str | None = None) -> dict[str, Any]:
    """CAMO edge slots from a claim's details (details stage) and its extracted context fields.

    - direction: uncertain for hedged claims, else asserted; evidence_for_direction from the
      evidence type. Not written for plain associations or null results.
    - strength: significance and analysis method, when the sentence reports a test.
    - comparator: compared_to (extract) with its comparator_type (details).
    - dose_level: from details, else from level words in the claim's amount ("intermediate").
    - mediation: the mediator node and pathway (details).
    - scope (details); context_dependence: the claim's condition (extract).
    - evidential_basis: the claim's evidence type (details), else the study card's design;
      evidence_objects is mechanism when a mediator is named, else correlation.
    - dose (numbers + unit), strength (also P value, effect size, dose-response), temporal_extent,
      moderation (the moderator node), context_dependence's geographic/temporal scope, and the
      framing slots (contributing_sole, proximate_distal, reversibility, determinism, necessity,
      sufficiency, ...) from the details' optional keys; ecosystem_context from the study card.
    """
    d = claim.get("details") or {}
    slots: dict[str, Any] = {}
    evidence = _pick(d.get("evidence_type"), EVIDENCE_TYPES) or _pick((card or {}).get("study_design"),
                                                                      EVIDENCE_TYPES)
    if predicate not in ("associated_with", "correlated_with") and language != "no_relationship":
        direction = {"status": "uncertain" if language == "uncertain_causal" else "asserted"}
        if evidence in DIRECTION_EVIDENCE:
            direction["evidence_for_direction"] = DIRECTION_EVIDENCE[evidence]
        slots["direction"] = direction
    strength = _strength(d)
    if strength:
        slots["strength"] = strength
    ctype = _pick(d.get("comparator_type"), COMPARATOR_TYPES)
    compared_to = claim.get("compared_to")
    if compared_to or ctype not in (None, "not_reported", "not_applicable"):
        comparator = {"status": "explicitly_asserted" if compared_to else "implicitly_assumed",
                      "comparator_type": ctype or "not_reported"}
        if compared_to:
            comparator["comparator_description"] = compared_to
        slots["comparator"] = [comparator]
    level = _pick(d.get("dose_level"), DOSE_LEVELS)
    if level in (None, "not_specified"):
        level = dose_level_from_words(claim.get("amount"))
    if level:
        slots["dose_level"] = level
    dose = _dose(d)
    if dose:
        slots["dose"] = dose
    if mediator_id:
        slots["mediation"] = {"status": "explicitly_asserted", "mediator_node_ids": [mediator_id]}
        if d.get("pathway"):
            slots["mediation"]["pathway_description"] = d["pathway"]
    if moderator_id:
        slots["moderation"] = {"status": "explicitly_asserted", "moderator_node_ids": [moderator_id]}
        if _pick(d.get("interaction_type"), INTERACTION_TYPES):
            slots["moderation"]["interaction_type"] = d["interaction_type"]
    scope = _pick(d.get("scope"), SCOPES)
    if scope:
        slots["scope"] = scope
    context: dict[str, Any] = {}
    if claim.get("condition"):
        context["scope_conditions"] = [claim["condition"]]
    for key in ("geographic_scope", "temporal_scope"):
        if d.get(key):
            context[key] = d[key]
    if context:
        slots["context_dependence"] = {"status": "explicitly_asserted", **context}
    extent = _temporal_extent(d)
    if extent:
        slots["temporal_extent"] = extent
    for key, allowed in (("contributing_sole", CONTRIBUTING_SOLE), ("proximate_distal", PROXIMATE_DISTAL),
                         ("reversibility", REVERSIBILITY), ("determinism", DETERMINISM),
                         *((slot, FEATURE_ASSERTIONS) for slot in FEATURE_SLOTS)):
        if _pick(d.get(key), allowed):
            slots[key] = d[key]
    ecosystem = _pick((card or {}).get("ecosystem"), ECOSYSTEMS)
    if ecosystem:
        slots["ecosystem_context"] = ecosystem
    if evidence:
        slots["evidential_basis"] = {"evidence_types": [evidence],
                                     "evidence_objects": ["mechanism" if mediator_id else "correlation"]}
    return slots


def build_graph(graph: Graph, claims: list[dict[str, Any]], annotator: str | None = None,
                entities: dict[str, dict[str, Any]] | None = None,
                card: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add nodes and edges for the this_study claims to `graph`; returns counts.

    Claims attributed to cited work or background (or without a source) stay in the
    claims file but not in the graph. Nodes are shared across claims within the paper;
    an edge is one claim, carrying its sentence. Repeats of the same arrow from the same
    sentence become one edge; claims that differ only in amount (one per dose level) stay
    separate edges. `entities` (from the ontology step) maps raw entity text
    to {name, term}; without it the raw text is used. A claim's ``details`` (details
    stage) and the paper's study `card` fill mechanism, evidence and the other slots
    (see `detail_slots`); a mediator becomes its own node.
    """
    doc_id = (graph.get("source_document") or {}).get("document_id", "")
    nodes: dict[tuple, dict[str, Any]] = {}
    edges: dict[tuple, dict[str, Any]] = {}
    skipped: dict[str, int] = {}
    for claim in claims:
        source = claim.get("source") or "unlabelled"
        if source != "this_study":
            skipped[source] = skipped.get(source, 0) + 1
            continue
        ends = []
        for var in (claim["cause"], claim["effect"]):
            var = resolve(var, entities)
            key = node_key(var)
            if key not in nodes:
                nodes[key] = make_node(var, doc_id)
            ends.append(nodes[key]["id"])
        subject, obj = ends
        key = (subject, claim["predicate"], obj, claim.get("negated", False), claim.get("sentence_id"))
        if claim.get("amount"):  # one edge per dose level; ids of amount-less edges stay as before
            key += (claim["amount"],)
        if key in edges:
            continue
        predicate, language, adjusted = consistent_strength(
            claim["predicate"], claim.get("causal_language") or "direct_causal")
        edge: dict[str, Any] = {
            "id": f"causal_mosaic:edge_{_hash(doc_id, *key, n=8)}",
            "subject": subject,
            "predicate": predicate,
            "object": obj,
        }
        if claim.get("negated"):
            edge["negated"] = True
        edge["causal_language"] = language
        edge["original_sentence"] = claim.get("sentence", "")
        details = claim.get("details") or {}
        accounts = [a for a in dict.fromkeys(details.get("accounts") or []) if a in PHILOSOPHICAL_ACCOUNTS]
        edge["philosophical_accounts"] = accounts or list(PLACEHOLDER_ACCOUNTS.get(language, DEFAULT_ACCOUNTS))
        third: dict[str, str | None] = {}  # mediator / moderator node ids
        for role, change_key, etype in (("mediator", "mediator_change", "environmental_process"),
                                        ("moderator", None, "environmental_variable")):
            third[role] = None
            if isinstance(details.get(role), str) and details[role].strip():
                var = resolve({"entity": details[role].strip(), "entity_type": etype, "attribute": None,
                               "change": details.get(change_key) if change_key else None}, entities)
                mkey = node_key(var)
                if mkey not in nodes:
                    nodes[mkey] = make_node(var, doc_id)
                if nodes[mkey]["id"] not in (subject, obj):
                    third[role] = nodes[mkey]["id"]
        edge.update(detail_slots(claim, card, third["mediator"], predicate, language, third["moderator"]))
        if annotator:
            edge["annotator"] = f"ecolink/{annotator}"
        notes = [] if accounts else [PLACEHOLDER_NOTE]
        if claim.get("hedge"):
            notes.append(f"hedge: {claim['hedge']}")
        for field_, label in (("amount", "amount"), ("condition", "condition"), ("compared_to", "compared to")):
            if claim.get(field_):  # verbatim; also mapped to dose_level, context_dependence, comparator
                notes.append(f"{label}: {claim[field_]}")
        if adjusted:
            notes.append(f"adjusted to fit the schema: {adjusted}")
        if claim.get("id"):
            notes.append(f"claim: {claim['id']}")
        if notes:
            edge["annotation_notes"] = "; ".join(notes)
        edges[key] = edge
    graph["nodes"].extend(nodes.values())
    graph["edges"].extend(edges.values())
    used = sum(1 for c in claims if c.get("source") == "this_study")
    return {"claims": len(claims), "this_study": used, "skipped": skipped,
            "nodes": len(nodes), "edges": len(edges),
            "nodes_with_ids": sum(1 for n in nodes.values() if ":" in n["entity_term"] and " " not in n["entity_term"])}


# --- reading helpers used by renderers ---------------------------------------


def ref_id(ref: Any) -> str | None:
    """Edge subject/object may be a node id or an inlined node dict."""
    if isinstance(ref, dict):
        return ref.get("id")
    return ref


def term_label(term: Any) -> str:
    """entity_term / measured_attribute may be a CURIE string or a dict."""
    if term is None:
        return ""
    if isinstance(term, dict):
        for key in ("label", "display_label", "name", "text", "id"):
            if term.get(key):
                return str(term[key])
        return ""
    return str(term)


def node_label(node: dict[str, Any]) -> str:
    """Rosetta node label: '<qualifier prefix> <attribute> <entity>' (guide §1 step 1)."""
    entity = term_label(node.get("entity_term"))
    looks_like_curie = ":" in entity and " " not in entity
    if not entity or (looks_like_curie and node.get("name")):
        entity = node.get("name") or entity or str(node.get("id", "?"))
    prefix = ROSETTA_PREFIX.get(node.get("state_or_change_qualifier") or "", "")
    attribute = term_label(node.get("measured_attribute"))
    words = [prefix, attribute, "of" if attribute else "", entity]
    return " ".join(w for w in words if w)


def edge_sign(edge: dict[str, Any]) -> str:
    return PREDICATE_SIGN.get(edge.get("predicate", ""), "unspecified")


def direction_status(edge: dict[str, Any]) -> str:
    d = edge.get("direction") or {}
    return d.get("status", "not_addressed") if isinstance(d, dict) else "not_addressed"
