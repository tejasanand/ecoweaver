"""Shared fixtures: a tiny corpus and a hand-built non-empty CAMO graph."""

from __future__ import annotations

from pathlib import Path

import pytest

from ecolink import taxa

FAKE_NCBITAXON = {"sphagnum fuscum": "NCBITaxon:1", "carex aquatilis": "NCBITaxon:2"}


@pytest.fixture(autouse=True)
def no_ols(monkeypatch):
    """Tests never reach OLS4: species lookups answer from FAKE_NCBITAXON."""
    monkeypatch.setattr(taxa.OLSLookup, "__call__", lambda self, name: FAKE_NCBITAXON.get(name.lower()))


@pytest.fixture
def tiny_corpus(tmp_path: Path) -> Path:
    c = tmp_path / "corpus"
    c.mkdir()
    (c / "ABC123.md").write_text("# A paper\n\nDitch blocking raised the water table.\n")
    (c / "index.csv").write_text(
        "slug,doi,title,authors,year,journal,word_count\r\n"
        'ABC123,10.1/x,A paper about peat,"Doe, J.",2020,Peat Journal,10\r\n'
    )
    return c


@pytest.fixture
def sample_graph() -> dict:
    """Exercises every renderer feature: signs, direction styles, negation,
    a feedback loop, a mediator and a moderator."""
    nodes = [
        {"id": "n:block", "name": "ditch blocking", "entity_type": "management_intervention",
         "entity_term": "ELMO:ditch_blocking", "state_or_change_qualifier": "occurred"},
        {"id": "n:wt", "name": "water table", "entity_type": "environmental_variable",
         "entity_term": "ENVO:water_table", "measured_attribute": "height", "state_or_change_qualifier": "increased"},
        {"id": "n:sph", "name": "Sphagnum", "entity_type": "taxon",
         "entity_term": "Sphagnum", "measured_attribute": "cover", "state_or_change_qualifier": "increased"},
        {"id": "n:ch4", "name": "methane flux", "entity_type": "environmental_process",
         "entity_term": "methane emission", "state_or_change_qualifier": "increased"},
        {"id": "n:graze", "name": "grazing", "entity_type": "management_intervention",
         "entity_term": "grazing", "state_or_change_qualifier": "present"},
    ]
    base = {"causal_language": "explicit_causal", "philosophical_accounts": ["interventionist"]}
    edges = [
        {**base, "id": "e1", "subject": "n:block", "predicate": "causes", "object": "n:wt",
         "direction": {"status": "asserted"}, "original_sentence": "Ditch blocking raised the water table."},
        {**base, "id": "e2", "subject": "n:block", "predicate": "contributes_to", "object": "n:sph",
         "direction": {"status": "uncertain"},
         "mediation": {"status": "present", "mediator_node_ids": ["n:wt"]},
         "moderation": {"status": "present", "moderator_node_ids": ["n:graze"], "interaction_type": "antagonistic"}},
        {**base, "id": "e3", "subject": "n:wt", "predicate": "causes", "object": "n:ch4"},
        {**base, "id": "e4", "subject": "n:sph", "predicate": "prevents", "object": "n:wt",
         "direction": {"status": "bidirectional"}},  # feedback loop
        {**base, "id": "e5", "subject": "n:graze", "predicate": "disrupts", "object": "n:ch4",
         "negated": True, "causal_language": "no_relationship"},
    ]
    return {"graph_id": "test:sample", "schema_version": "0.10.0",
            "provenance": {}, "source_document": {"document_id": "S", "title": "Sample graph"},
            "nodes": nodes, "edges": edges}
