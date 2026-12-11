from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from ecolink import camo, cli, corpus
from ecolink.pipeline import Context, Pipeline, default_pipeline
from ecolink.render import render_html, render_svg
from ecolink.render.layout import layout

SCHEMA = Path(__file__).resolve().parents[2] / "causalmosaic" / "causalmosaic.yaml"
REAL_CORPUS = Path(__file__).resolve().parents[1] / "corpus"


# --- corpus ------------------------------------------------------------------

@pytest.mark.parametrize("arg", ["ABC123", "abc123", "ABC123.md", "corpus/ABC123.md"])
def test_resolve_variants(tiny_corpus, arg, monkeypatch):
    monkeypatch.chdir(tiny_corpus.parent)
    assert corpus.resolve(arg, tiny_corpus).name == "ABC123.md"


def test_resolve_suggests(tiny_corpus):
    with pytest.raises(corpus.PaperNotFound, match="did you mean: ABC123.md"):
        corpus.resolve("ABC12", tiny_corpus)


def test_load_reads_index(tiny_corpus):
    p = corpus.load("ABC123", tiny_corpus)
    assert p.title == "A paper about peat" and "Ditch" in p.text


# --- pipeline ----------------------------------------------------------------

def test_default_pipeline_is_empty(tiny_corpus):
    ctx = default_pipeline().run(corpus.load("ABC123", tiny_corpus))
    g = ctx.graph
    assert g["nodes"] == [] and g["edges"] == [] and ctx.log == []
    assert g["schema_version"] == camo.SCHEMA_VERSION
    assert g["source_document"]["document_id"] == "ABC123"
    assert g["source_document"]["year"] == 2020


@pytest.mark.skipif(not REAL_CORPUS.is_dir(), reason="no corpus")
def test_every_real_paper_gives_empty_graph():
    pipe = default_pipeline()
    papers = sorted(REAL_CORPUS.glob("*.md"))
    assert papers
    for path in papers:
        g = pipe.run(corpus.load(str(path), REAL_CORPUS)).graph
        assert (g["nodes"], g["edges"]) == ([], []), path.name


def test_stages_run_in_order(tiny_corpus):
    class AddNode:
        name = "add"

        def run(self, ctx: Context) -> None:
            ctx.graph["nodes"].append({"id": "n1", "name": "x", "entity_term": "x"})

    ctx = Pipeline([AddNode()]).run(corpus.load("ABC123", tiny_corpus))
    assert ctx.log == ["add"] and len(ctx.graph["nodes"]) == 1


# --- rendering ---------------------------------------------------------------

def test_empty_svg_is_valid_and_says_empty(tiny_corpus):
    g = default_pipeline().run(corpus.load("ABC123", tiny_corpus)).graph
    svg = render_svg(g)
    ET.fromstring(svg)
    assert "No causal claims extracted" in svg and "0 nodes" in svg


def test_sample_graph_renders(sample_graph):
    svg = render_svg(sample_graph)
    ET.fromstring(svg)
    assert "No causal claims" not in svg
    assert "NOT disrupts" in svg and "antagonistic" in svg
    html = render_html(sample_graph)
    assert "Nodes (5)" in html and "Edges (5)" in html
    assert "increased cover of Sphagnum" in html


def test_html_graph_is_interactive_with_hover_details(sample_graph):
    import json
    import re
    html = render_html(sample_graph)
    data = json.loads(re.search(r'<script type="application/json" id="fg-data">(.*?)</script>', html, re.S)
                      .group(1).replace("<\\/", "</"))
    assert len(data["nodes"]) == 5 and len(data["links"]) == 5
    assert "ForceGraph" in html  # library inlined: the page works offline
    tips = " ".join(l["tip"] for l in data["links"])
    assert "NOT disrupts" in tips and "causal language" in tips
    assert all(n["tip"].startswith('<div class="tip">') for n in data["nodes"])


def test_force_graph_labels_are_name_plus_change_marker():
    from ecolink.render import force
    node = {"id": "n1", "name": "Sanguinaria canadensis density", "entity_term": "NCBITaxon:3472",
            "measured_attribute": "density", "state_or_change_qualifier": "decreased"}
    assert force.short_label(node) == "Sanguinaria canadensis density\u00a0↓"  # no "density of ... density"
    assert force.short_label({**node, "state_or_change_qualifier": "occurred"}) == "Sanguinaria canadensis density"
    assert "(decreased)" in force.node_tip(node)


def test_layout_handles_cycles(sample_graph):
    labels = {n["id"]: n["name"] for n in sample_graph["nodes"]}
    links = [(e["subject"], e["object"]) for e in sample_graph["edges"]] + [("n:wt", "n:wt")]
    lay = layout(labels, links)
    assert set(lay.boxes) == set(labels)
    assert lay.boxes["n:block"].layer < lay.boxes["n:wt"].layer
    rects = [(b.x, b.y, b.x + b.w, b.y + b.h) for b in lay.boxes.values()]
    for i, a in enumerate(rects):  # no overlapping node boxes
        for b in rects[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


# --- CLI ---------------------------------------------------------------------

def test_cli_graph_writes_outputs(tiny_corpus, tmp_path, capsys):
    out = tmp_path / "out"
    rc = cli.main(["graph", "ABC123", "--corpus", str(tiny_corpus), "-o", str(out), "-f", "yaml,svg,html"])
    assert rc == 0
    assert [p.name for p in out.iterdir()] == ["ABC123"]  # one folder per paper
    assert {p.name for p in (out / "ABC123").iterdir()} == {"ABC123.camo.yaml", "ABC123.svg", "ABC123.html"}
    g = yaml.safe_load((out / "ABC123" / "ABC123.camo.yaml").read_text())
    assert g["nodes"] == [] and g["edges"] == []
    assert g["source_document"]["authors"] == ["Doe, J."]
    assert "0 nodes, 0 edges" in capsys.readouterr().out


def test_cli_missing_paper(tiny_corpus, tmp_path):
    assert cli.main(["graph", "NOPE", "--corpus", str(tiny_corpus), "-o", str(tmp_path)]) == 2


# --- vocab tables match the schema -------------------------------------------

@pytest.mark.skipif(not SCHEMA.is_file(), reason="../causalmosaic not checked out")
def test_vocab_tables_match_schema():
    s = yaml.safe_load(SCHEMA.read_text())
    assert s["version"] == camo.SCHEMA_VERSION
    enums = s["enums"]
    pv = lambda e: enums[e]["permissible_values"]  # noqa: E731
    assert camo.PREDICATE_SIGN == {k: v["annotations"]["sign"] for k, v in pv("CausalPredicateEnum").items()}
    assert camo.ROSETTA_PREFIX == {
        k: v["annotations"]["rosetta_prefix"] for k, v in pv("StateOrChangeQualifierEnum").items()
    }
    assert set(camo.ENTITY_TYPES) == set(pv("EntityTypeEnum"))
    assert set(camo.DIRECTION_STATUSES) == set(pv("DirectionStatusEnum"))
    for table, enum in ((camo.FEATURE_ASSERTIONS, "FeatureAssertionEnum"), (camo.DETERMINISM, "DeterminismEnum"),
                        (camo.PROXIMATE_DISTAL, "ProximateDistalEnum"), (camo.CONTRIBUTING_SOLE, "ContributingSoleEnum"),
                        (camo.REVERSIBILITY, "ReversibilityEnum"), (camo.EFFECT_METRICS, "EffectMetricEnum"),
                        (camo.STRENGTH_QUALITATIVE, "StrengthQualitativeEnum"),
                        (camo.DOSE_RESPONSE_SHAPES, "DoseResponseShapeEnum"),
                        (camo.INTERACTION_TYPES, "InteractionTypeEnum"), (camo.SEASONS, "SeasonEnum"),
                        (camo.ECOSYSTEMS, "EcosystemFunctionalGroupEnum"), (camo.EVIDENCE_TYPES, "EvidenceTypeEnum"),
                        (camo.COMPARATOR_TYPES, "ComparatorTypeEnum"), (camo.DOSE_LEVELS, "DoseLevelEnum"),
                        (camo.SIGNIFICANCE, "SignificanceEnum"), (camo.ANALYSIS_METHODS, "AnalysisMethodEnum"),
                        (camo.SCOPES, "ScopeEnum"), (camo.PHILOSOPHICAL_ACCOUNTS, "PhilosophicalAccountEnum")):
        assert set(table) == set(pv(enum)), enum
    edge = s["classes"]["CausalEdge"]["attributes"]
    assert all(edge[slot]["range"] == "FeatureAssertionEnum" for slot in camo.FEATURE_SLOTS)
