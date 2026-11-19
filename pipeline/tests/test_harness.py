"""The scorer must reward the gold file and penalise each kind of planted error.

Runs without the endpoint (lexical similarity only), so it is fast and free.
    .venv/bin/python -m pytest tests -q
"""
import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest

from camo_pipeline import config, llm
from camo_pipeline.build import parse_dose
from camo_pipeline.evaluate import load, score
from camo_pipeline.evaluate.similarity import Similarity, attribute_text

GOLD = Path(__file__).resolve().parent.parent / "data" / "gold" / "YKQQZV93.yaml"


@pytest.fixture(scope="module")
def gold():
    return load.load_file(GOLD, "YKQQZV93")


@pytest.fixture(scope="module")
def sim():
    return Similarity(use_embeddings=False)


def run(G, P, sim):
    return score.summarise([score.score_doc("x", G, P, sim)])


def test_gold_scores_perfectly(gold, sim):
    s = run(gold, copy.deepcopy(gold), sim)
    assert s["claim_match"]["f1"] == 1.0
    assert s["partial_credit"]["f1"] == 1.0
    assert s["exact_match"]["f1"] == 1.0
    assert all(v == 1.0 for v in s["nuance_retention"].values())


def test_half_the_claims_halves_recall(gold, sim):
    s = run(gold, copy.deepcopy(gold[::2]), sim)
    assert s["claim_match"]["precision"] == 1.0
    assert s["claim_match"]["recall"] == pytest.approx(len(gold[::2]) / len(gold), abs=0.02)


def test_dropping_hedges_costs_confidence_only(gold, sim):
    P = copy.deepcopy(gold)
    for r in P:
        if r.edge["causal_language"] == "uncertain_causal":
            r.edge["causal_language"] = "direct_causal"
    s = run(gold, P, sim)
    assert s["claim_match"]["f1"] == 1.0                 # the arrows are all still there
    assert s["nuance_retention"]["confidence"] < 0.9
    assert s["nuance_retention"]["core"] == 1.0
    assert s["exact_match"]["f1"] < s["partial_credit"]["f1"] < 1.0


def test_dropping_mechanisms_costs_mechanism(gold, sim):
    P = copy.deepcopy(gold)
    for r in P:
        r.edge.pop("mediation", None)
        r.mediators = []
    s = run(gold, P, sim)
    assert s["nuance_retention"]["mechanism"] == 0.0
    assert s["fields"]["mediation"]["kept"] == 0


def test_flipped_directions_cost_core(gold, sim):
    P = copy.deepcopy(gold)
    for r in P:
        q = r.obj.get("state_or_change_qualifier")
        r.obj["state_or_change_qualifier"] = {"increased": "decreased", "decreased": "increased"}.get(q, q)
    s = run(gold, P, sim)
    assert s["nuance_retention"]["core"] < 0.9
    assert s["compat_strict"]["f1"] < s["compat_loose"]["f1"]


def test_flat_extraction_scores_low_on_nuance(gold, sim):
    """A generic triple keeps cause and effect but nothing else."""
    P = copy.deepcopy(gold)
    for r in P:
        r.edge = {k: r.edge[k] for k in ("id", "subject", "predicate", "object")}
        r.edge["causal_language"] = "direct_causal"
        r.mediators = []
    s = run(gold, P, sim)
    assert s["claim_match"]["f1"] > 0.9
    assert s["partial_credit"]["f1"] < 0.75


def test_parse_dose():
    assert parse_dose("9 and 11 ramets/m2") == {"verbatim": "9 and 11 ramets/m2", "unit_text": "ramets/m2",
                                                "minimum_value": 9.0, "maximum_value": 11.0}
    assert parse_dose("as little as 5 ramets/m2")["minimum_value"] == 5.0
    assert parse_dose("") is None


# ------------------------------------------------------------------------- same-sentence view
def edge(subj, obj, sentence):
    return load.EdgeRec("x", {"id": "e", "subject": "s", "predicate": "causes", "object": "o",
                              "causal_language": "direct_causal"},
                        {"id": "s", "name": subj}, {"id": "o", "name": obj}, sentence)


S1 = "Sanguinaria canadensis at 9 ramets/m2 reduced Alliaria petiolata seedling survival in spring."
S2 = "Deer browsing lowered trillium flowering in every plot over the three study years."


def test_abbreviated_binomials_expand_only_when_spelled_out():
    genera = score.genus_map([S1, "A. petiolata died", "Q. rubra grew"])
    assert score.expand_binomials("Few A. petiolata survived", genera) == "Few Alliaria petiolata survived"
    assert score.expand_binomials("Q. rubra grew", genera) == "Q. rubra grew"   # never spelled out
    two = score.genus_map(["Acer rubrum", "Alnus rubrum", "A. rubrum"])          # ambiguous genus
    assert score.expand_binomials("A. rubrum", two) == "A. rubrum"


def test_containment():
    a, b = frozenset({"x", "y"}), frozenset({"x", "y", "z", "w"})
    assert score.containment(a, b) == 1.0
    assert score.containment(a, frozenset({"z"})) == 0.0
    assert score.containment(frozenset(), b) == 0.0
    m = score.SentenceMatcher([S1, S2])
    assert m.same(S1, "Sanguinaria canadensis at 9 ramets/m2 reduced A. petiolata seedling survival.")
    assert not m.same(S1, S2)


def test_claim_from_another_sentence_is_paired_only_in_standard_view(sim):
    G = [edge("Sanguinaria canadensis density", "Alliaria petiolata seedling survival", S1),
         edge("deer browsing", "trillium flowering", S2)]
    moved = edge("Sanguinaria canadensis density", "Alliaria petiolata seedling survival", S2)
    s = run(G, [moved], sim)
    assert s["aligned_pairs"] == 1                       # standard: paired by its entities
    ss = s["same_sentence"]
    assert ss["cross_sentence_pairs"] == 1
    assert ss["pred_edges_on_reference_sentences"] == 1
    assert ss["aligned_pairs"] == 0                      # same-sentence: no partner in S2

    abbreviated = edge("S. canadensis density", "A. petiolata seedling survival",
                       "Sanguinaria canadensis at 9 ramets/m2 reduced A. petiolata seedling survival in spring.")
    ss = run(G, [abbreviated], sim)["same_sentence"]
    assert ss["aligned_pairs"] == 1 and ss["cross_sentence_pairs"] == 0


def test_same_sentence_view_of_gold_is_perfect(gold, sim):
    ss = run(gold, copy.deepcopy(gold), sim)["same_sentence"]
    assert ss["pred_edges_elsewhere"] == 0 and ss["cross_sentence_pairs"] == 0
    assert ss["claim_match"]["f1"] == 1.0 and ss["partial_credit"]["f1"] == 1.0


# ------------------------------------------------------------------ determinism and offline mode
NODE = {"name": "Alliaria petiolata rosette leaf area", "entity_term": "NCBITaxon:126270",
        "measured_attribute": "PATO:0000001"}


def test_attribute_text_keeps_word_order():
    assert attribute_text(NODE) == "rosette leaf area"


def test_attribute_text_does_not_depend_on_hash_seed():
    root = Path(__file__).resolve().parent.parent
    code = ("from camo_pipeline.evaluate.similarity import attribute_text; print(attribute_text("
            "{'name': 'Alliaria petiolata early spring rosette leaf area seedling height silique mass', "
            "'entity_term': 'NCBITaxon:126270', 'measured_attribute': 'PATO:0000001'}))")
    outs = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)}
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip())
    assert outs == {"early spring rosette leaf area seedling height silique mass"}


def test_offline_embeddings_never_call_the_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("CAMO_OFFLINE", "1")

    def no_network(*a, **k):
        raise AssertionError("the endpoint was called in offline mode")
    monkeypatch.setattr(llm, "_post", no_network)
    with pytest.raises(llm.LLMError, match="not cached"):
        llm.EmbeddingStore().get(["a phrase that was never embedded"])
