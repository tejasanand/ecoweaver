"""Claims become schema-valid CAMO with exact provenance. No endpoint needed."""
from camo_pipeline import corpus
from camo_pipeline.build import Builder
from camo_pipeline.evaluate.checks import schema_errors


def _result(paper):
    s = next(x for x in paper.sentences if "It appears that" in x.text)
    claim = {
        "sentence_ids": [s.sid],
        "cause": {"entity": "Sanguinaria canadensis", "entity_type": "taxon", "attribute": "density",
                  "change": "increased", "life_stage": "none"},
        "predicate": "causes",
        "effect": {"entity": "Alliaria petiolata", "entity_type": "taxon", "attribute": "number of flowers",
                   "change": "decreased"},
        "negated": False, "causal_language": "uncertain_causal", "hedge": "It appears that",
        "mediator": "resource competition", "mediator_change": "occurred", "pathway": "fewer resources",
        "dose": "intermediate and higher densities", "evidence_type": "randomized_experiment",
        "comparator_type": "alternative_dose_level", "accounts": ["mechanistic", "interventionist"],
    }
    null = dict(claim, negated=True, causal_language="direct_causal", mediator="", dose="9 and 11 ramets/m2")
    return {"design": "A", "card": {"study_design": "randomized_experiment", "ecosystem": "deciduous_temperate_forests"},
            "legend": [{"code": "T1", "name": "Sanguinaria canadensis", "curie": "NCBITaxon:3472", "abbrev": "S. canadensis"},
                       {"code": "T2", "name": "Alliaria petiolata", "curie": "NCBITaxon:126270", "abbrev": "A. petiolata"}],
            "claims": [claim, null]}, s


def test_build_is_valid_and_traceable():
    paper = corpus.load_paper("YKQQZV93")
    res, s = _result(paper)
    b = Builder(paper, res, model="test")
    doc = b.interstitial()
    assert doc["format"] == "interstitial-camo-graphs/1"
    g = doc["graphs"][0]["graph"]
    assert schema_errors(g) == []
    assert schema_errors(b.merged(doc["graphs"])) == []
    hedged, null = g["edges"]
    # provenance is exact
    span = hedged["source_spans"][0]
    assert paper.raw[span["start_char"]:span["end_char"]] == span["text"]
    # taxa grounded, mechanism kept as a node, dose in words became a dose level
    terms = {n["entity_term"] for n in g["nodes"]}
    assert {"NCBITaxon:3472", "NCBITaxon:126270"} <= terms
    assert hedged["mediation"]["mediator_node_ids"][0] in {n["id"] for n in g["nodes"]}
    assert "dose" not in hedged and hedged["dose_level"] == "intermediate"
    # null result convention from the gold file
    assert null["negated"] is True and null["causal_language"] == "no_relationship"
    assert null["dose"]["minimum_value"] == 9.0


def test_camo_predicate_language_rules():
    paper = corpus.load_paper("YKQQZV93")
    res, _ = _result(paper)
    base = res["claims"][0]
    res["claims"] = [dict(base, predicate="associated_with", causal_language="direct_causal", mediator=""),
                     dict(base, predicate="correlated_with", causal_language="uncertain_causal", mediator=""),
                     dict(base, predicate="causes", causal_language="associational", mediator="")]
    b = Builder(paper, res, model="test")
    g = b.interstitial()["graphs"][0]["graph"]
    assert schema_errors(g) == []
    pairs = {(e["predicate"], e["causal_language"]) for e in g["edges"]}
    assert ("causes", "direct_causal") in pairs
    assert ("correlated_with", "associational") in pairs
    assert ("associated_with", "associational") in pairs


def test_seasons_given_as_one_string():
    paper = corpus.load_paper("YKQQZV93")
    res, _ = _result(paper)
    res["claims"] = [dict(res["claims"][0], seasons="summer"), dict(res["claims"][0], seasons=["autumn", "not_a_season"])]
    g = Builder(paper, res, model="test").interstitial()["graphs"][0]["graph"]
    assert schema_errors(g) == []
    assert [e["temporal_extent"]["observation_seasons"] for e in g["edges"]] == [["summer"], ["autumn"]]
