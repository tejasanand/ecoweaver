"""Tests for `ecolink run`: document table, cleaning, citations, sentence IDs, LLM stage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ecolink import annotations, camo, cli, corpus, llm, score, taxa
from ecolink.citations import Citations, parse_reference, parse_references
from ecolink.doctable import DocTable, keys_for
from ecolink.pipeline import DetectCausal, ExtractClaims, extraction_pipeline
from ecolink.render import render_html
from ecolink.segment import Sentence, split_sentences
from ecolink.textclean import clean, inline_normalise

PAPER = """\
![](_page_0_Picture_1.jpeg)

# Peat Journal

Department of Geography, University of Somewhere, Canada

# **1. Introduction**

Ditch blocking raises the water table ([Smith](#page-8-0) et [al.,](#page-8-0) [2010;](#page-8-0) Jones and Lee, 2008a, b). Brown et al. (2012) found that a higher water table increased CH<sub>4</sub> flux. Rewetting is common (June 2011).
Sphagnum cover recovered within a decade of restoration (Ghost, 1999).

**Fig. 1.** Map of the study site. Gray squares show collars.

| a | b |
|---|---|

# 2. Methods

Fluxes were measured with closed chambers at 12 plots across the site and the

![](_page_2_Figure_2.jpeg)

**Fig. 2.** A figure caption that interrupts the sentence.

restored area, following e.g. standard methods described in Fig. 3 for spp. of moss.

$$GEP = a \\times b$$

## Acknowledgements

We thank everyone who helped with the field work this summer.

## References

- Smith, A.B., Doe, C., 2010. Water table response to ditch blocking in a cutover bog. J. Hydrol. 12, 1–10. [http://dx.doi.org/](dx.doi.org/10.1000/xyz1) [10.1000/xyz1.](dx.doi.org/10.1000/xyz1)
- Jones, D., Lee, E., 2008a. Peatland restoration outcomes in western Canada. Wetlands 3, 4–5.
- Jones, D., Lee, E., 2008b. Methane emissions from restored peatlands in Alberta. Wetlands 3, 6–7.
- Brown, F., Green, G., White, H., 2012. Water table controls methane flux from rewetted peat. Biogeosciences 9, 1–2.
"""


@pytest.fixture
def run_corpus(tmp_path: Path) -> Path:
    c = tmp_path / "corpus"
    c.mkdir()
    (c / "PEAT01.md").write_text(PAPER)
    (c / "index.csv").write_text(
        "slug,doi,title,authors,year,journal,word_count\r\n"
        'PEAT01,10.1/peat01,Blocking ditches in peat,"Doe, J.; Roe, K.",2020,Peat Journal,100\r\n'
        'BROWN12,10.2/brown,Water table controls methane flux from rewetted peat,"Brown, F.",2012,Biogeosciences,10\r\n'
    )
    return c


DITCH_BLOCKING = {"entity": "ditch blocking", "entity_type": "management_intervention", "attribute": None,
                  "change": "occurred"}
WATER_TABLE = {"entity": "water table", "entity_type": "environmental_variable", "attribute": "level",
               "change": "increased"}
CH4 = {"entity": "CH4", "entity_type": "environmental_variable", "attribute": "flux", "change": "increased"}


class FakeClient:
    """Says every sentence mentioning 'water table' or 'increased' is causal."""

    model = "fake"

    def __init__(self, bad_replies: int = 0) -> None:
        self.calls: list[int] = []
        self.filter_calls: list[int] = []
        self.filter_prompts: list[str] = []
        self.extract_calls: list[int] = []
        self.card_prompts: list[str] = []
        self.details_calls: list[int] = []
        self.details_prompts: list[str] = []
        self.bad_replies = bad_replies

    def complete(self, system: str, user: str, schema=None) -> str:
        if system == llm.FILTER_SYSTEM:
            return self._filter(user)
        if system == llm.EXTRACT_SYSTEM:
            return self._extract(user)
        if system == llm.CARD_SYSTEM:
            self.card_prompts.append(user)
            return json.dumps({"study_design": "quasi_experiment", "design_summary": "Blocked vs open ditches.",
                               "ecosystem": "boreal_temperate_and_montane_peat_bogs"})
        if system == llm.DETAILS_SYSTEM:
            return self._details(user)
        self.schema = schema
        lines = [ln for ln in user.splitlines()[1:] if ln.strip()]
        self.calls.append(len(lines))
        if self.bad_replies:
            self.bad_replies -= 1
            return "<think>hmm</think> not json"
        results = []
        for ln in lines:
            n, text = ln.split(". ", 1)
            verdict = ("yes" if "water table" in text or "increased" in text
                       else "maybe" if "Sphagnum" in text else "no")
            results.append({"n": int(n), "verdict": verdict, "cues": ["raises"] if verdict != "no" else []})
        return "<think>ok</think>```json\n" + json.dumps({"results": results}) + "\n```"

    def _extract(self, user: str) -> str:
        """Ditch blocking -> water table for water-table sentences (cited_work when 'found
        that', then water table -> CH4 flux); no claims for anything else."""
        texts = [ln.split(": ", 1)[1] for ln in user.splitlines() if ln.startswith("Sentence: ")]
        self.extract_calls.append(len(texts))
        results = []
        for n, text in enumerate(texts, 1):
            claims = []
            if "found that" in text:
                claims.append({"cause": WATER_TABLE, "predicate": "causes", "effect": CH4, "negated": False,
                               "causal_language": "direct_causal", "hedge": None, "source": "cited_work"})
            elif "water table" in text:
                claims.append({"cause": DITCH_BLOCKING, "predicate": "causes", "effect": WATER_TABLE,
                               "negated": False, "causal_language": "direct_causal", "hedge": None,
                               "source": "this_study"})
            results.append({"n": n, "claims": claims})
        return json.dumps({"results": results})

    def _details(self, user: str) -> str:
        """Every listed claim: no mechanism, evidence from the card, interventionist."""
        blocks = [b for b in user.split("\n\n") if b.startswith("[")]
        self.details_calls.append(len(blocks))
        self.details_prompts.append(user)
        results = []
        for n, block in enumerate(blocks, 1):
            numbers = [int(ln.strip().split(".", 1)[0]) for ln in block.split("Claims:\n", 1)[1].splitlines()]
            results.append({"n": n, "details": [
                {"claim": k, "mediator": None, "mediator_change": None, "pathway": None,
                 "evidence_type": "quasi_experiment", "comparator_type": None, "dose_level": None,
                 "significance": None, "analysis_method": None, "scope": "assertional",
                 "accounts": ["interventionist"]} for k in numbers]})
        return json.dumps({"results": results})

    def _filter(self, user: str) -> str:
        """Keeps water-table sentences (cited_work when 'found that'), rejects the rest as vague."""
        texts = [ln.split(": ", 1)[1] for ln in user.splitlines() if ln.startswith("Sentence: ")]
        self.filter_calls.append(len(texts))
        self.filter_prompts.append(user)
        results = []
        for n, text in enumerate(texts, 1):
            keep = "water table" in text
            results.append({"n": n, "decision": "keep" if keep else "vague_effect",
                            "source": "cited_work" if "found that" in text else "this_study",
                            "cause": "ditch blocking" if keep else "restoration", "effect": "water table depth"})
        return json.dumps({"results": results})


# --- document table ----------------------------------------------------------

def test_doctable_aliases_and_persistence(tmp_path):
    t = DocTable()
    a = t.resolve(keys_for(doi="10.1/ABC.", surname="Smith", year="2010", title="Water table response to x"),
                  {"title": "Water table response to x"})
    # same work cited elsewhere without a DOI, different formatting -> same ID
    b = t.resolve(keys_for(surname="Smith", year="2010a", title="Water-table response to X!"), {})
    c = t.resolve(keys_for(doi="10.1/abc"), {})
    assert a == b == c and len(a) == 10
    assert t.resolve(keys_for(surname="Smith", year="2011", title="Water table response to x"), {}) != a
    t.save(tmp_path / "d.json")
    t2 = DocTable.load(tmp_path / "d.json")
    assert t2.lookup(keys_for(doi="10.1/abc")) == a and t2.docs == t.docs


def test_corpus_paper_ids_are_stable(run_corpus):
    index = corpus.load_index(run_corpus)
    first, second = DocTable(), DocTable()
    first.register_corpus(index)
    second.register_corpus(index)
    assert first.keys == second.keys
    assert first.lookup(["slug:PEAT01"]) == first.lookup(["doi:10.1/peat01"])


# --- cleaning ----------------------------------------------------------------

def test_inline_normalise():
    assert inline_normalise("[\\(Waddington](#page-8-0) et [al.,](#page-8-0) [2002\\).](#page-8-0)") \
        == "(Waddington et al., 2002)."
    assert inline_normalise("CO<sub>2</sub> in m<sup>2</sup> and *Sphagnum*") == "CO2 in m^2 and Sphagnum"
    assert inline_normalise("$394.68 \\, \\mathrm{mg} \\, \\mathrm{m^{-2}}$ and $60\\,\\mathrm{cm}\\times60$") \
        == "394.68 mg m^-2 and 60 cm×60"


def test_clean_keeps_prose_only():
    doc = clean(PAPER)
    titles = [s.title for s in doc.sections]
    assert titles == ["", "Peat Journal", "1. Introduction", "2. Methods", "Acknowledgements"]
    assert [s.number for s in doc.sections] == [0, 1, 2, 3, 4]
    text = " ".join(p for s in doc.sections for p in s.paragraphs)
    for junk in ("jpeg", "Map of the study site", "|", "GEP", "Department of", "We thank"):
        assert junk not in text
    methods = doc.sections[3].paragraphs
    assert len(methods) == 1 and "across the site and the restored area" in methods[0]  # rejoined
    assert "Smith, A.B." in doc.references_raw


def test_sentence_split_across_table_footnote_is_rejoined():
    md = ("# Discussion\n\nTransplanting at 9 ramets would generally be cost and labor\n\n"
          "Table 3. Mean density of seedlings by treatment.\n\n"
          "Within each row, data followed by the same letter are not significantly different.\n\n"
          "effective on a local scale of a few hundred meters at most. Ramets may be rescued locally.\n\n"
          "A separate full paragraph that ends properly and is long enough to count as prose.\n")
    paras = clean(md).sections[1].paragraphs
    assert paras[0].startswith("Transplanting at 9 ramets would generally be cost and labor effective on")
    assert not any("same letter" in p for p in paras) and len(paras) == 2


def test_early_reference_heading_is_not_the_bibliography():
    md = "## REFERENCES\n\nLinked references are available on JSTOR.\n\n# Intro\n\n" + \
         "Grazing reduced the cover of native grasses at every site. " * 30 + \
         "\n\n# Literature Cited\n\n- Smith, A., 2001. A title of the paper. J. 1, 2.\n"
    doc = clean(md)
    assert doc.sections[-1].title == "Intro" and doc.sections[-1].paragraphs
    assert doc.references_raw.strip().startswith("- Smith")


# --- references and citations ---------------------------------------------------

@pytest.mark.parametrize("entry,surname,year,title,number", [
    ("- Bauer, I.E., Gignac, L.D., Vitt, D.H., 2003. [Development](http://refhub.elsevier.com/S0925-8574(13)00513-2/sbref0010) "
     "[of](http://x) [a](http://x) [peatland](http://x) [complex.](http://x) [Can.](http://x) J. Bot. 81, 833–847.",
     "Bauer", "2003", "Development of a peatland complex", None),
    ("- Andrade, C. F., Jamieson, H. E., & Fortin, D. (2010). Biogeochemical redox cycling of arsenic. "
     "Applied Geochemistry.", "Andrade", "2010", "Biogeochemical redox cycling of arsenic", None),
    ("- **2.** Mcleod E, Chmura GL, Bouillon S, et al. A blueprint for blue carbon: toward an improved "
     "understanding of the role of vegetated habitats in sequestering CO2. Front Ecol Environ. 2011; 9: 552–560.",
     "Mcleod", "2011", "A blueprint for blue carbon: toward an improved understanding of the role of "
     "vegetated habitats in sequestering CO2", 2),
    ("- <span id=\"page-18-1\"></span>2. Moffat, K.; Lacey, J.; Zhang, A. The social licence to operate: A critical "
     "review. *Forestry* **2016**, *89*, 477–488. [\\[CrossRef\\]](http://dx.doi.org/10.1093/forestry/cpv044)",
     "Moffat", "2016", "The social licence to operate: A critical review", 2),
    ("- (1) Sumpter, J. P.; Jobling, S. The occurrence, causes and consequences of estrogens in the aquatic "
     "environment. *Environ. Toxicol. Chem.* **2013**, 32 (2), 249–251.",
     "Sumpter", "2013", "The occurrence, causes and consequences of estrogens in the aquatic environment", 1),
    ("- [587–606.](http://refhub) Waddington, J.M., Day, S.M., 2007. Methane emissions from a peatland "
     "following restoration. J. Geophys. Res. 112.", "Waddington", "2007",
     "Methane emissions from a peatland following restoration", None),
])
def test_parse_reference_styles(entry, surname, year, title, number):
    ref = parse_reference(entry)
    assert (ref.surname, ref.year, ref.title, ref.number) == (surname, year, title, number)


def test_parse_reference_doi_and_rejects_prose():
    ref = parse_reference("- Moffat, K. The licence. Forestry 2016, 89. [CrossRef](http://dx.doi.org/10.1093/forestry/cpv044)")
    assert ref.doi == "10.1093/forestry/cpv044"
    assert parse_reference("rigor. Relying on any one treatment is likely to produce results (2004).") is None
    assert parse_reference("We would like to thank the Trust for funding in 2009.") is None


def _citations(table=None, citing="self0000"):
    refs = parse_references(clean(PAPER).references_raw)
    return Citations(table or DocTable(), citing, refs)


def test_author_year_citations_replaced():
    c = _citations()
    smith, jones_a, jones_b, brown = c.ids
    text, ids = c.replace("Ditch blocking raises the water table (Smith et al., 2010; Jones and Lee, 2008a, b).")
    assert text == f"Ditch blocking raises the water table (doc:{smith}; doc:{jones_a}; doc:{jones_b})."
    assert ids == [smith, jones_a, jones_b]
    text, _ = c.replace("Brown et al. (2012) found that it rose.")
    assert text == f"Brown et al. (doc:{brown}) found that it rose."
    text, _ = c.replace("In Brown et al. (2012) it rose (e.g. Smith et al. 2010).")
    assert text == f"In Brown et al. (doc:{brown}) it rose (e.g. doc:{smith})."


def test_non_citations_untouched_and_unknown_citations_provisional():
    t = DocTable()
    c = _citations(t)
    assert c.replace("Sampled in summer (June 2011; n = 2010).")[0] == "Sampled in summer (June 2011; n = 2010)."
    text, ids = c.replace("Cover recovered (Ghost, 1999).")
    assert len(ids) == 1 and t.docs[ids[0]]["provisional"] and c.unresolved == ["Ghost 1999"]
    assert text == f"Cover recovered (doc:{ids[0]})."


def test_numeric_citations():
    raw = "\n".join(f"- **{i}.** Author{i} AB. A title number {i} here. Journal. 20{10 + i}; 1: 2." for i in range(1, 8))
    c = Citations(DocTable(), "self", parse_references(raw))
    text, ids = c.replace("Blue carbon is stored [2, 4–6] but see [99].")
    assert ids == [c.ids[1], c.ids[3], c.ids[4], c.ids[5]] and text.endswith("but see [99].")


def test_same_work_cited_by_two_papers_gets_one_id(run_corpus):
    t = DocTable()
    t.register_corpus(corpus.load_index(run_corpus))
    brown_corpus = t.lookup(["slug:BROWN12"])
    a = _citations(t, "paper_a")
    other = Citations(t, "paper_b", parse_references(
        "- Brown F, Green G, White H. Water table controls methane flux from rewetted peat. Biogeosciences. 2012;9:1."))
    assert a.ids[3] == other.ids[0] == brown_corpus
    assert t.docs[brown_corpus]["cited_by"] == ["paper_a", "paper_b"]


# --- sentences -------------------------------------------------------------------

def test_split_sentences_respects_abbreviations():
    para = ("Smith et al. (doc:abc) found that e.g. Sphagnum spp. grew at ca. 5.5 cm in Fig. 2. "
            "S. fuscum was dominant in the U.S.A. sites. Rewetting raised the water table! Was it 12 cm?")
    assert split_sentences(para) == [
        "Smith et al. (doc:abc) found that e.g. Sphagnum spp. grew at ca. 5.5 cm in Fig. 2.",
        "S. fuscum was dominant in the U.S.A. sites.",
        "Rewetting raised the water table!",
        "Was it 12 cm?",
    ]
    assert split_sentences("Data in lat. 49° N; long. 55° W. Then it rained on the plots.") == \
        ["Data in lat. 49° N; long. 55° W.", "Then it rained on the plots."]


def test_ends_with_citation():
    s = Sentence("d-1-1", "d", 1, 1, "", None, "Fluxes rose (doc:0123456789).")
    assert s.ends_with_citation
    assert not Sentence("d-1-2", "d", 1, 2, "", None, "X (doc:0123456789) rose.").ends_with_citation


def test_preprocessing_assigns_sentence_ids(run_corpus):
    t = DocTable()
    t.register_corpus(corpus.load_index(run_corpus))
    ctx = extraction_pipeline(t).run(corpus.load("PEAT01", run_corpus))
    assert ctx.log == ["register", "clean", "cite", "segment", "species"]
    ids = [s.id for s in ctx.sentences]
    d = ctx.doc_id
    assert ids == [f"{d}-2-1", f"{d}-2-2", f"{d}-2-3", f"{d}-2-4", f"{d}-3-1"]
    assert ctx.graph["source_document"]["document_id"] == d
    brown = ctx.sentences[1]
    assert brown.citations == [t.lookup(["slug:BROWN12"])]  # cites a corpus paper
    assert "CH4" in brown.text


# --- LLM stage ---------------------------------------------------------------------

def test_parse_causal_reply():
    reply = ('<think>x</think>{"results": [{"n": 3, "verdict": "No", "cues": ["x"]}, '
             '{"n": 2, "verdict": "maybe", "cues": ["coincided"]}, {"n": 1, "verdict": "yes", "cues": ["drives"]}]}')
    assert llm.parse_causal_reply(reply, 3) == [
        {"verdict": "yes", "cues": ["drives"]}, {"verdict": "maybe", "cues": ["coincided"]},
        {"verdict": "no", "cues": []},
    ]
    old_style = '[{"n": 1, "causal": true, "cue": "drives"}, {"n": 2, "causal": "false"}]'  # boolean shape
    assert llm.parse_causal_reply(old_style, 2) == [{"verdict": "yes", "cues": ["drives"]},
                                                    {"verdict": "no", "cues": []}]
    with pytest.raises(ValueError, match="missing sentences \\[1\\]"):
        llm.parse_causal_reply('[{"n": 1, "verdict": "perhaps"}]', 1)  # unknown verdict = missing
    with pytest.raises(ValueError, match="missing sentences \\[2\\]"):
        llm.parse_causal_reply('[{"n": 1, "causal": true}]', 2)


def _sentences(n):
    return [Sentence(f"d-1-{i}", "d", 1, i, "", None, f"Sentence {i} about the water table.") for i in range(1, n + 1)]


@pytest.mark.parametrize("batch_size,expected", [(12, [12, 12, 6]), (5, [5] * 6), (40, [30])])
def test_detect_causal_batches(batch_size, expected, run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.sentences = _sentences(30)
    DetectCausal(client, batch_size=batch_size, workers=3).run(ctx)
    assert sorted(client.calls, reverse=True) == expected
    assert all(s.annotations["causal"] == {"verdict": "yes", "cues": ["raises"]} for s in ctx.sentences)
    assert ctx.info["causal"]["sentence_batch_size"] == batch_size


class _Recorder:
    def __init__(self):
        self.kwargs = None
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        from types import SimpleNamespace as NS
        self.kwargs = kwargs
        return NS(choices=[NS(message=NS(content='{"results": []}'))])


@pytest.mark.parametrize("model,thinking_kw", [("Qwen3.8-27B", True), ("DeepSeek-V4-Flash-0731", False)])
def test_brine_request_shape(model, thinking_kw):
    client = llm.BrineClient("https://brine.example", "k", model=model)
    rec = client._client = _Recorder()
    client.complete("sys", "user", schema=llm.CAUSAL_SCHEMA)
    rf = rec.kwargs["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] is llm.CAUSAL_SCHEMA
    assert ("extra_body" in rec.kwargs) is thinking_kw


def test_from_env_defaults_to_brine(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for v in ("BRINE_URL", "BRINE_URI", "BRINE_MODEL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("BRINE_API_KEY", "k")
    c = llm.BrineClient.from_env()
    assert c.base_url == llm.DEFAULT_URL and c.model == "Qwen3.8-27B"
    monkeypatch.setenv("BRINE_URI", "https://api.regolo.ai/v1")
    assert llm.BrineClient.from_env().base_url == "https://api.regolo.ai/v1"


def test_from_env_regolo_provider(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for v in ("REGOLO_URL", "REGOLO_MODEL", "REGOLO_API_KEY", "ECOLINK_PROVIDER"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(llm.LLMError, match="REGOLO_API_KEY"):
        llm.BrineClient.from_env(provider="regolo")
    monkeypatch.setenv("REGOLO_API_KEY", "k")
    c = llm.BrineClient.from_env(provider="regolo")
    assert (c.base_url, c.model) == ("https://api.regolo.ai/v1", "qwen3.8-27b")
    monkeypatch.setenv("ECOLINK_PROVIDER", "regolo")
    assert llm.BrineClient.from_env().model == "qwen3.8-27b"
    with pytest.raises(llm.LLMError, match="unknown provider"):
        llm.BrineClient.from_env(provider="nope")


def test_from_env_openrouter_provider(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for v in ("OPENROUTER_URL", "OPENROUTER_MODEL", "OPENROUTER_API_KEY", "ECOLINK_PROVIDER"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(llm.LLMError, match="OPENROUTER_API_KEY"):
        llm.BrineClient.from_env(provider="openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    c = llm.BrineClient.from_env(provider="openrouter")
    assert (c.base_url, c.model) == ("https://openrouter.ai/api/v1", "qwen/qwen3.8-27b")
    rec = c._client = _Recorder()
    c.complete("sys", "user", schema=llm.CAUSAL_SCHEMA)
    assert rec.kwargs["extra_body"] == {"reasoning": {"enabled": False}, "provider": {"require_parameters": True}}
    assert rec.kwargs["response_format"]["json_schema"]["schema"] is llm.CAUSAL_SCHEMA


def test_detect_causal_sends_schema(run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    DetectCausal(client).run(ctx)
    assert client.schema is llm.CAUSAL_SCHEMA


class FlakyClient(FakeClient):
    """Times out on the first `fail` calls."""

    def __init__(self, fail: int) -> None:
        super().__init__()
        self.fail = fail

    def complete(self, system, user, schema=None):
        if self.fail:
            self.fail -= 1
            raise llm.LLMUnavailable("APITimeoutError: Request timed out.")
        return super().complete(system, user, schema)


def test_detect_causal_survives_timeouts(run_corpus):
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.sentences = _sentences(3)
    DetectCausal(FlakyClient(fail=1), batch_size=12).run(ctx)  # one timeout: retried
    assert ctx.sentences[0].annotations["causal"]["verdict"] == "yes"
    DetectCausal(FlakyClient(fail=2), batch_size=12).run(ctx)  # two: batch failed, run continues
    assert ctx.sentences[0].annotations["causal"]["verdict"] is None
    assert "timed out" in ctx.sentences[0].annotations["causal"]["error"]


def test_auth_errors_still_stop_the_run(run_corpus):
    class Denied(FakeClient):
        def complete(self, system, user, schema=None):
            raise llm.LLMError("Brine rejected the request")

    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    with pytest.raises(llm.LLMError):
        DetectCausal(Denied()).run(ctx)


def test_parse_filter_reply():
    reply = ('{"results": [{"n": 2, "decision": "vague_effect", "source": "background", "cause": "fire", '
             '"effect": "ecological problems"}, {"n": 1, "decision": "KEEP", "source": "this_study", '
             '"cause": " burning frequency ", "effect": "forb cover"}]}')
    assert llm.parse_filter_reply(reply, 2) == [
        {"keep": True, "reason": None, "source": "this_study", "cause": "burning frequency", "effect": "forb cover"},
        {"keep": False, "reason": "vague_effect", "source": "background", "cause": "fire",
         "effect": "ecological problems"},
    ]
    with pytest.raises(ValueError, match="missing sentences \\[1\\]"):
        llm.parse_filter_reply('{"results": [{"n": 1, "decision": "dunno", "source": "x"}]}', 1)


def test_filter_prompt_gives_section_and_previous_sentence(run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable(), client, filter=True).run(corpus.load("PEAT01", run_corpus))
    prompt = client.filter_prompts[0]
    assert "Section: 1. Introduction" in prompt
    assert "Before: (start of section)\nSentence: Ditch blocking raises" in prompt
    assert "Before: Rewetting is common" in prompt  # context is the previous sentence, even a "no" one
    assert ctx.log[-6:] == ["filter", "extract", "card", "details", "ground", "build"]


def test_filter_failure_keeps_the_sentence(run_corpus):
    class BrokenFilter(FakeClient):
        def _filter(self, user):
            return "not json"

    ctx = extraction_pipeline(DocTable(), BrokenFilter(), filter=True).run(corpus.load("PEAT01", run_corpus))
    f = ctx.sentences[0].annotations["filter"]
    assert f["keep"] is None and "JSON" in f["error"]
    assert annotations.kept({"filter": f})  # a failed filter doesn't drop the claim


def test_filter_is_off_by_default(run_corpus, tmp_path, monkeypatch, capsys):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable(), client).run(corpus.load("PEAT01", run_corpus))
    assert ctx.log[-6:] == ["causal", "extract", "card", "details", "ground", "build"] and client.filter_calls == []
    assert client.extract_calls == [3]  # all yes/maybe sentences, nothing filtered out
    assert not any("filter" in s.annotations for s in ctx.sentences)
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: client))
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "causal: 2 yes" in printed and "filter:" not in printed and client.filter_calls == []


def test_parse_extract_reply_normalises_claims():
    soil = {"entity": " soil ", "entity_type": "environmental_variable", "attribute": "", "change": None}
    reply = json.dumps({"results": [
        {"n": 2, "claims": []},
        {"n": 1, "claims": [
            # null result written half-way: negated without no_relationship, no change on the effect
            {"cause": DITCH_BLOCKING, "predicate": "CAUSES", "effect": soil, "negated": True,
             "causal_language": "direct_causal", "hedge": " ", "source": "this_study"},
            {"cause": {"entity": ""}, "predicate": "causes", "effect": soil},  # no cause: dropped
            {"cause": DITCH_BLOCKING, "predicate": "teleports", "effect": WATER_TABLE, "negated": False,
             "causal_language": "uncertain_causal", "hedge": "may", "source": "somewhere"}]}]})
    first, second = llm.parse_extract_reply(reply, 2)
    assert second == {"claims": [], "dropped": 0}
    assert first["dropped"] == 1
    null, odd = first["claims"]
    assert null["negated"] and null["causal_language"] == "no_relationship"
    assert null["effect"] == {"entity": "soil", "entity_type": "environmental_variable", "attribute": None,
                              "change": "unchanged"}
    assert null["predicate"] == "causes" and null["hedge"] is None
    assert odd["predicate"] == "causes" and odd["source"] is None and odd["hedge"] == "may"
    assert (odd["amount"], odd["condition"], odd["compared_to"]) == (None, None, None)


def test_parse_extract_splits_on_the_least_specific_level_list():
    base = {"cause": DITCH_BLOCKING, "predicate": "causes", "effect": WATER_TABLE, "negated": False,
            "causal_language": "direct_causal", "hedge": None, "amount": "intermediate and high densities",
            "condition": None, "compared_to": None, "source": "this_study"}
    reply = json.dumps({"results": [
        {"n": 1, "claims": [{**base, "levels": [["7 m", "9 m", "20 m"], ["intermediate", "high"]]}]},
        {"n": 2, "claims": [{**base, "levels": [["9 m", "11 m"]]}]},
        {"n": 3, "claims": [{**base, "levels": [["only"]]}, {**base}]},  # one level; levels missing
        {"n": 4, "claims": [{**base, "levels": [["low", "high"]]}]}]})
    one, two, three, four = llm.parse_extract_reply(reply, 4)
    assert [c["amount"] for c in one["claims"]] == ["intermediate", "high"]
    assert [c["amount"] for c in two["claims"]] == ["intermediate and high densities"]  # lone numbers: whole
    assert [c["amount"] for c in three["claims"]] == ["intermediate and high densities"] * 2
    assert [c["amount"] for c in four["claims"]] == ["low", "high"]
    assert one["dropped"] == 0 and three["claims"][1]["levels"] == []


def test_parse_extract_keeps_amount_condition_comparison():
    reply = json.dumps({"results": [{"n": 1, "claims": [
        {"cause": DITCH_BLOCKING, "predicate": "causes", "effect": WATER_TABLE, "negated": False,
         "causal_language": "direct_causal", "hedge": None, "amount": " every 50 m ", "condition": "in spring",
         "compared_to": "", "source": "this_study"}]}]})
    (r,) = llm.parse_extract_reply(reply, 1)
    c = r["claims"][0]
    assert (c["amount"], c["condition"], c["compared_to"]) == ("every 50 m", "in spring", None)
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    camo.build_graph(graph, [{**c, "sentence_id": "x"}])
    notes = graph["edges"][0]["annotation_notes"]
    assert "amount: every 50 m" in notes and "condition: in spring" in notes and "compared to" not in notes
    with pytest.raises(ValueError, match="missing sentences"):
        llm.parse_extract_reply(json.dumps({"results": [{"n": 1, "claims": []}]}), 2)


def test_extract_schema_uses_schema_vocabulary():
    schema = llm.EXTRACT_SCHEMA["properties"]["results"]["items"]["properties"]["claims"]["items"]
    assert set(llm.ENTITY_TYPES) == set(camo.ENTITY_TYPES)
    assert set(llm.EXTRACT_PREDICATES) <= set(camo.PREDICATE_SIGN)
    assert set(llm.EXTRACT_CHANGES) <= set(camo.ROSETTA_PREFIX)
    assert set(schema["required"]) == set(schema["properties"])  # strict mode wants every key required


def test_extract_skips_failed_and_rejected_and_numbers_claims(run_corpus):
    class BrokenExtract(FakeClient):
        def _extract(self, user):
            return "not json"

    ctx = extraction_pipeline(DocTable(), BrokenExtract()).run(corpus.load("PEAT01", run_corpus))
    r = ctx.sentences[0].annotations["extract"]
    assert r["claims"] is None and "JSON" in r["error"]
    assert ctx.graph["edges"] == [] and ctx.info["build"]["claims"] == 0

    ctx = extraction_pipeline(DocTable(), FakeClient(), extract_batch_size=1).run(corpus.load("PEAT01", run_corpus))
    assert [c["id"] for c in ctx.sentences[0].annotations["extract"]["claims"]] == [ctx.sentences[0].id + "-c1"]
    assert "extract" not in ctx.sentences[2].annotations  # stage 1 said no


def test_build_graph_projects_this_study_claims():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    base = {"predicate": "causes", "negated": False, "causal_language": "direct_causal", "hedge": None,
            "source": "this_study", "sentence_id": "abc-1-1", "sentence": "S1."}
    claims = [
        {**base, "id": "abc-1-1-c1", "cause": DITCH_BLOCKING, "effect": WATER_TABLE},
        {**base, "id": "abc-1-1-c2", "cause": DITCH_BLOCKING, "effect": WATER_TABLE},  # same arrow, same sentence
        {**base, "id": "abc-1-2-c1", "cause": DITCH_BLOCKING, "effect": WATER_TABLE, "sentence_id": "abc-1-2",
         "sentence": "S2.", "causal_language": "uncertain_causal", "hedge": "may"},
        {**base, "id": "abc-1-3-c1", "cause": {**WATER_TABLE, "entity": "Water Table"}, "effect": CH4,
         "negated": True, "causal_language": "no_relationship"},
        {**base, "cause": WATER_TABLE, "effect": CH4, "source": "cited_work"},
        {**base, "cause": WATER_TABLE, "effect": CH4, "source": "background"},
    ]
    stats = camo.build_graph(graph, claims, annotator="fake")
    assert stats == {"claims": 6, "this_study": 4, "skipped": {"cited_work": 1, "background": 1},
                     "nodes": 3, "edges": 3, "nodes_with_ids": 0}
    names = [n["name"] for n in graph["nodes"]]
    assert names == ["ditch blocking", "water table level", "CH4 flux"]  # "Water Table" merged
    wt = graph["nodes"][1]
    assert wt == {"id": wt["id"], "name": "water table level", "entity_type": "environmental_variable",
                  "entity_term": "water table", "measured_attribute": "level", "state_or_change_qualifier": "increased"}
    assert wt["id"].startswith("causal_mosaic:water_table_level_increased_")
    e1, e2, e3 = graph["edges"]
    assert e1["subject"] == graph["nodes"][0]["id"] and e1["object"] == wt["id"]
    assert e1["philosophical_accounts"] == ["counterfactual"] and "placeholder" in e1["annotation_notes"]
    assert e1["annotator"] == "ecolink/fake" and "negated" not in e1
    assert e2["original_sentence"] == "S2." and "hedge: may" in e2["annotation_notes"]
    assert e3["negated"] is True and e3["causal_language"] == "no_relationship"
    assert e3["philosophical_accounts"] == ["regularity"]
    assert len({e["id"] for e in graph["edges"]}) == 3


def test_build_graph_keeps_one_edge_per_dose_level():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    base = {"predicate": "causes", "negated": False, "causal_language": "direct_causal", "hedge": None,
            "source": "this_study", "sentence_id": "abc-1-1", "sentence": "S1.",
            "cause": DITCH_BLOCKING, "effect": WATER_TABLE}
    claims = [{**base, "amount": "moderate"}, {**base, "amount": "heavy"}, {**base, "amount": "heavy"}]
    stats = camo.build_graph(graph, claims)
    assert stats["edges"] == 2  # two levels; the exact repeat still merges
    assert ["amount: moderate" in graph["edges"][0]["annotation_notes"],
            "amount: heavy" in graph["edges"][1]["annotation_notes"]] == [True, True]
    sentence = {"extract": {"claims": [{**c, "id": f"abc-1-1-c{k}"} for k, c in enumerate(claims, 1)]}}
    assert len(score.run_edges(sentence)) == 2


def test_page_shows_extract_stage(run_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: FakeClient()))
    out = tmp_path / "out"
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out)]) == 0
    assert cli.main(["graph", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "-f", "html"]) == 0
    html = (out / "PEAT01" / "PEAT01.html").read_text()
    stage3 = html.split("Stage 3 · extract")[1]
    assert "2 claims, 1 from this study" in stage3 and "1 sentences with none" in stage3
    assert "In the graph: 2 nodes, 1 edges" in stage3
    assert "This study (1)" in stage3 and "Cited work (not in graph) (1)" in stage3
    assert "ditch blocking" in stage3 and "water table level" in stage3
    # graph used the run's graph rather than overwriting it with an empty one
    assert 'class="pane graph-pane"' in html and "Edges (1)" in html
    assert cli.main(["graph", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "-f", "yaml"]) == 0
    assert len(yaml.safe_load((out / "PEAT01" / "PEAT01.camo.yaml").read_text())["edges"]) == 1


def test_build_graph_fits_schema_rules_on_strength():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    base = {"negated": False, "hedge": None, "source": "this_study", "cause": DITCH_BLOCKING,
            "effect": WATER_TABLE}
    camo.build_graph(graph, [
        {**base, "predicate": "associated_with", "causal_language": "uncertain_causal", "sentence_id": "a"},
        {**base, "predicate": "causes", "causal_language": "associational", "sentence_id": "b"},
        {**base, "predicate": "prevents", "causal_language": "uncertain_causal", "sentence_id": "c"},
    ])
    got = [(e["predicate"], e["causal_language"], "adjusted" in e["annotation_notes"]) for e in graph["edges"]]
    assert got == [("associated_with", "associational", True), ("associated_with", "associational", True),
                   ("prevents", "uncertain_causal", False)]


SPECIES_TEXT = """We planted *Sphagnum fuscum* and *Carex aquatilis* next to *Sphagnum* spp. plots.
S. fuscum cover rose, and C. aquatilis did not. *Sedum acre* grew nearby. Plots were *the end*."""


def test_find_species_and_abbreviations():
    found = taxa.find_species(SPECIES_TEXT)
    assert found == [{"name": "Sphagnum fuscum", "abbrev": "S. fuscum"},
                     {"name": "Carex aquatilis", "abbrev": "C. aquatilis"},
                     {"name": "Sedum acre", "abbrev": None}]  # "S. acre" never written
    # two species sharing "S. x" can't both own the abbreviation
    assert [x["abbrev"] for x in taxa.find_species("*Salix nigra* and *Sorbus nigra*; S. nigra grew.")] == [None, None]
    # a plain (not italic) binomial counts when its abbreviation is used too
    assert taxa.find_species("Picea mariana grew. Later P. mariana died.")[0]["name"] == "Picea mariana"
    # italics closed mid-word by the PDF conversion: joined when the full epithet is written elsewhere
    split = "beauty (*Claytonia vir*ginica L.), and"
    assert taxa.find_species(split, split + " Refs: Claytonia virginica L.")[0]["name"] == "Claytonia virginica"
    assert taxa.find_species(split)[0]["name"] == "Claytonia vir"  # no evidence: left as written
    # a missing space after the italics is not part of the name
    assert taxa.find_species("broom *Cytisus scoparius*in Australia")[0]["name"] == "Cytisus scoparius"


def test_legend_expand_and_ground():
    sp = taxa.legend(SPECIES_TEXT, lambda name: {"Sphagnum fuscum": "NCBITaxon:1"}.get(name))
    assert [x["curie"] for x in sp] == ["NCBITaxon:1", None, None]
    assert taxa.expand("S. fuscum and C. aquatilis cover", sp) == "Sphagnum fuscum and Carex aquatilis cover"
    assert taxa.ground("S. fuscum", sp) == "NCBITaxon:1"
    assert taxa.ground("the Sphagnum  fuscum", sp) == "NCBITaxon:1"
    assert taxa.ground("competition with S. fuscum", sp) is None  # mentions, but isn't, the species
    assert taxa.ground("C. aquatilis", sp) is None  # no ID found
    assert taxa.legend(SPECIES_TEXT, None)[0]["curie"] is None


def test_ols_lookup_caches(tmp_path, monkeypatch):
    monkeypatch.undo()  # the real __call__, with urlopen faked
    calls = []

    class Reply:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, *a): return self.body

    def fake_urlopen(url, timeout):
        calls.append(url)
        if "Broken" in url:
            raise OSError("offline")
        docs = [{"label": "Sphagnum fuscum", "obo_id": "NCBITaxon:1"}] if "fuscum" in url else []
        return Reply(json.dumps({"response": {"docs": docs}}).encode())

    monkeypatch.setattr(taxa.urllib.request, "urlopen", fake_urlopen)
    cache = tmp_path / "c.json"
    look = taxa.OLSLookup(cache)
    assert look("Sphagnum fuscum") == "NCBITaxon:1" and look("Nonexistent plant") is None
    assert look("Broken name") is None and look.failed == ["Broken name"]
    assert json.loads(cache.read_text()) == {"nonexistent plant": None, "sphagnum fuscum": "NCBITaxon:1"}
    again = taxa.OLSLookup(cache)
    assert again("Sphagnum fuscum") == "NCBITaxon:1" and again("Nonexistent plant") is None
    assert len(calls) == 3  # second lookup object answered from the cache


def test_build_graph_uses_ontology_names_and_terms():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    sph = lambda entity, etype: {"entity": entity, "entity_type": etype, "attribute": "cover", "change": "increased"}
    base = {"predicate": "causes", "negated": False, "causal_language": "direct_causal", "hedge": None,
            "source": "this_study"}
    claims = [{**base, "sentence_id": "a", "cause": DITCH_BLOCKING, "effect": sph("S. fuscum", "taxon")},
              {**base, "sentence_id": "b", "cause": DITCH_BLOCKING, "effect": sph("Sphagnum fuscum", "composite_variable")},
              {**base, "sentence_id": "c", "cause": DITCH_BLOCKING, "effect": sph("S. fuscum hummocks", "composite_variable")}]
    entities = {"S. fuscum": {"name": "Sphagnum fuscum", "term": "NCBITaxon:1"},
                "Sphagnum fuscum": {"name": "Sphagnum fuscum", "term": "NCBITaxon:1"},
                "S. fuscum hummocks": {"name": "Sphagnum fuscum hummocks", "term": None}}
    stats = camo.build_graph(graph, claims, entities=entities)
    assert stats["nodes"] == 3 and stats["nodes_with_ids"] == 1  # both spellings are one taxon node
    sp, hum = graph["nodes"][1:]
    assert (sp["name"], sp["entity_term"], sp["entity_type"]) == ("Sphagnum fuscum cover", "NCBITaxon:1", "taxon")
    assert (hum["name"], hum["entity_term"]) == ("Sphagnum fuscum hummocks cover", "Sphagnum fuscum hummocks")


def test_pipeline_ontology_stage(run_corpus):
    ctx = extraction_pipeline(DocTable(), FakeClient(), lookup=lambda name: None).run(corpus.load("PEAT01", run_corpus))
    assert ctx.log[-2:] == ["ground", "build"]
    assert ctx.log.index("species") < ctx.log.index("causal")  # species are found before any LLM stage
    onto = ctx.info["ontology"]
    assert onto["species"] == [] and onto["grounded"] == 0
    assert onto["entities"]["water table"] == {"name": "water table", "term": None}


def test_species_stage_runs_without_llm(run_corpus):
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    assert ctx.log[-1] == "species" and ctx.info["ontology"]["species"] == ctx.species
    assert "entities" not in ctx.info["ontology"]  # grounding entities needs extracted claims


def test_species_block_lists_the_papers_species():
    species = [{"name": "Sphagnum fuscum", "abbrev": "S. fuscum", "curie": "NCBITaxon:1"},
               {"name": "Picea mariana", "abbrev": None, "curie": None}]
    block = llm.species_block(species)
    assert block.startswith("Species named in this paper.")
    assert "- Sphagnum fuscum (also written S. fuscum)\n- Picea mariana\n" in block
    assert "NCBITaxon" not in block  # IDs are for the graph, not the model
    assert llm.species_block([]) == ""


def test_extract_prompt_has_no_species_list(run_corpus):
    # the list cost Qwen ~8 Murphy gold edges (results/regolo-full-notes.md); details keeps it
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.species = [{"name": "Sphagnum fuscum", "abbrev": "S. fuscum", "curie": "NCBITaxon:1"}]
    prompt = ExtractClaims(FakeClient()).prompt(ctx, ctx.sentences[:1])
    assert prompt.startswith("Extract claims from the lines marked Sentence only")
    assert "Species named" not in prompt
    assert "Species named" not in llm.causal_prompt(["S. fuscum cover rose."])  # stage 1 unchanged


def test_detect_causal_retries_then_gives_up(run_corpus):
    ctx = extraction_pipeline(DocTable()).run(corpus.load("PEAT01", run_corpus))
    ctx.sentences = _sentences(3)
    DetectCausal(FakeClient(bad_replies=1), batch_size=12).run(ctx)  # one bad reply: retried
    assert ctx.sentences[0].annotations["causal"]["verdict"] == "yes"
    DetectCausal(FakeClient(bad_replies=2), batch_size=12).run(ctx)  # two: marked failed
    assert ctx.sentences[0].annotations["causal"]["verdict"] is None
    assert "no JSON" in ctx.sentences[0].annotations["causal"]["error"]


# --- CLI -----------------------------------------------------------------------------

def test_cli_run(run_corpus, tmp_path, monkeypatch, capsys):
    client = FakeClient()
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: client))
    out = tmp_path / "out"
    rc = cli.main(["run", str(run_corpus / "PEAT01.md"), "--corpus", str(run_corpus), "-o", str(out),
                   "--sentence-batch-size", "2", "--filter"])
    assert rc == 0
    assert {p.name for p in out.iterdir()} == {"PEAT01", "docids.json"}  # doc table is shared
    assert {p.name for p in (out / "PEAT01").iterdir()} == {"PEAT01.claims.json", "PEAT01.camo.yaml"}
    assert client.calls == [2, 2, 1]
    assert client.filter_calls == [2, 1]  # only the 3 yes/maybe sentences go to the filter
    assert client.extract_calls == [2]  # the filter rejected the Sphagnum sentence
    claims = json.loads((out / "PEAT01" / "PEAT01.claims.json").read_text())
    assert claims["format"] == "ecolink-claims" and claims["format_version"] == 2
    assert [(c["id"].split("-", 1)[1], c["source"]) for c in claims["claims"]] == [
        ("2-1-c1", "this_study"), ("2-2-c1", "cited_work")]
    assert claims["claims"][0]["sentence_id"] == claims["sentences"][0]["id"]
    assert claims["sentences"][0]["extract"]["claims"][0]["effect"] == WATER_TABLE
    assert claims["pipeline"]["causal"] == {"model": "fake", "sentence_batch_size": 2, "batches": 3,
                                            "sentences": 5, "reused": 0}
    assert claims["pipeline"]["filter"]["sentences"] == 3
    s1 = claims["sentences"][0]
    assert s1["causal"]["verdict"] == "yes" and s1["ends_with_citation"] and len(s1["citations"]) == 3
    assert s1["filter"] == {"keep": True, "reason": None, "source": "this_study",
                            "cause": "ditch blocking", "effect": "water table depth"}
    assert "filter" not in claims["sentences"][2]  # stage 1 said no: never filtered
    graph = yaml.safe_load((out / "PEAT01" / "PEAT01.camo.yaml").read_text())
    assert graph["source_document"]["document_id"] == claims["document"]["doc_id"]
    # only the this_study claim is projected
    assert [n["name"] for n in graph["nodes"]] == ["ditch blocking", "water table level"]
    (edge,) = graph["edges"]
    assert edge["predicate"] == "causes" and edge["original_sentence"].startswith("Ditch blocking raises")
    assert claims["pipeline"]["build"] == {"claims": 2, "this_study": 1, "skipped": {"cited_work": 1},
                                           "nodes": 2, "edges": 1, "nodes_with_ids": 0}
    printed = capsys.readouterr().out
    assert "extract: 2 claims from 2 sentences (0 with none, 0 failed)" in printed
    assert "graph: 2 nodes, 1 edges (this_study claims only)" in printed
    assert "causal: 2 yes, 1 maybe, 2 no, 0 failed" in printed
    assert "filter: 2 kept, 1 rejected (vague_effect 1), 0 failed" in printed
    assert "kept by source: this_study 1, cited_work 1, background 0" in printed

    # --reuse causal: stage 1 comes from the file, only the later stages call the model again
    client.calls.clear(), client.filter_calls.clear(), client.extract_calls.clear()
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "causal",
                     "--filter"]) == 0
    assert client.calls == [] and client.filter_calls == [3]
    assert "causal: 2 yes, 1 maybe, 2 no, 0 failed (5 reused)" in capsys.readouterr().out
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "causal,filter",
                     "--filter"]) == 0
    assert client.calls == [] and client.filter_calls == [3]  # filter reused...
    assert client.extract_calls == [2, 2]  # ...but extract wasn't named, so it re-ran
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse",
                     "causal,filter,extract", "--filter"]) == 0
    assert client.calls == [] and client.filter_calls == [3] and client.extract_calls == [2, 2]  # nothing new
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "nope"]) == 2

    # a second run reuses the saved table: same IDs
    cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--no-llm"])
    again = json.loads((out / "PEAT01" / "PEAT01.claims.json").read_text())
    assert [s["id"] for s in again["sentences"]] == [s["id"] for s in claims["sentences"]]
    assert "causal" not in again["sentences"][0]


def test_cli_run_needs_credentials(run_corpus, tmp_path, monkeypatch):
    monkeypatch.delenv("BRINE_URI", raising=False)
    monkeypatch.delenv("BRINE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(tmp_path / "o")]) == 2


def test_cli_rejects_bad_batch_size(run_corpus):
    with pytest.raises(SystemExit):
        cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "--sentence-batch-size", "0"])


# --- reference annotations / HTML sidebar ----------------------------------------------

GOLD = """\
format: interstitial-camo-graphs/1
graphs:
- finding_id: f1
  sentence: Blocking ditches raised the water table in the peat.
  graph: {}
- finding_id: f2
  sentence: Brown et al. found that higher water table increased methane flux.
  graph: {}
- finding_id: f3
  sentence: Seed rain of orchids from distant meadows was unrelated to anything here.
  graph: {}
"""


def _claims(tmp_path, verdicts=True):
    sents = [
        # d-2-1 uses the pre-verdict boolean shape: still read as "yes"
        {"id": "d-2-1", "text": "Ditch blocking raises the water table (doc:1).", "causal": {"causal": True}},
        {"id": "d-2-2", "text": "Brown et al. (doc:2) found that a higher water table increased CH4 flux.",
         "causal": {"verdict": "maybe", "cues": []}},
        {"id": "d-3-1", "text": "Fluxes were measured with closed chambers.", "causal": {"verdict": "no", "cues": []}},
    ]
    if not verdicts:
        for x in sents:
            del x["causal"]
    p = tmp_path / "X.claims.json"
    p.write_text(json.dumps({"sentences": sents}))
    return p


def test_false_positives_are_unmatched_yes_sentences(tmp_path):
    root = tmp_path / "annotations"
    (root / "gold").mkdir(parents=True)
    (root / "gold" / "X.yaml").write_text(yaml.safe_dump({"graphs": [
        {"finding_id": "f1", "sentence": "Ditch blocking raised the water table."}]}))
    claims = tmp_path / "X.claims.json"
    claims.write_text(json.dumps({
        "sections": [{"number": 2, "title": "Results"}, {"number": 3, "title": "Introduction"}],
        "sentences": [
            {"id": "d-2-1", "section": 2, "text": "Ditch blocking raises the water table.",
             "causal": {"verdict": "yes", "cues": []}},
            {"id": "d-3-1", "section": 3, "text": "Grazing reduces shrub cover (doc:1).",
             "causal": {"verdict": "yes", "cues": []}},
            {"id": "d-3-2", "section": 3, "text": "Peat was sampled in June.", "causal": {"verdict": "no", "cues": []}},
        ]}))
    comp = annotations.compare("X", claims, root)
    assert [x["id"] for x in comp.unmatched_yes] == ["d-3-1"]
    html = render_html({"nodes": [], "edges": []}, comparison=comp, slug="X")
    assert "Possible false positives" in html and '1 <span class="of">/ 2' in html
    assert "By section: Introduction 1" in html
    fp_group = html.split("Possible false positives (")[1].split("</details>")[0]
    assert 'title="d-3-1"' in fp_group and 'title="d-2-1"' not in fp_group


def test_page_with_filter_stage(tmp_path):
    root = tmp_path / "annotations"
    (root / "gold").mkdir(parents=True)
    (root / "gold" / "X.yaml").write_text(yaml.safe_dump({"graphs": [
        {"finding_id": "f1", "sentence": "Ditch blocking raised the water table."},
        {"finding_id": "f2", "sentence": "Rewetting improved peatland condition overall."}]}))

    def sent(i, text, verdict, keep=True, source="this_study", reason=None):
        return {"id": f"d-2-{i}", "section": 2, "text": text, "causal": {"verdict": verdict, "cues": []},
                "filter": {"keep": keep, "reason": reason, "source": source, "cause": "c", "effect": "e"}}

    claims = tmp_path / "X.claims.json"
    claims.write_text(json.dumps({"sections": [{"number": 2, "title": "Results"}], "sentences": [
        sent(1, "Ditch blocking raises the water table.", "yes"),
        sent(2, "Rewetting improved peatland condition overall.", "yes", keep=False, reason="vague_effect"),
        sent(3, "Grazing reduces shrub cover (doc:1).", "yes", source="cited_work"),
        sent(4, "Mowing increased forb seedling density.", "yes"),
        sent(5, "Sphagnum cover may track hummock height.", "maybe"),
        {"id": "d-2-6", "section": 2, "text": "Plots were 1 m2.", "causal": {"verdict": "no", "cues": []}},
    ]}))
    comp = annotations.compare("X", claims, root)
    assert comp.filter_available and (comp.found, comp.total) == (1, 2)
    m = {x.finding.id: x for x in comp.matches}
    assert m["f2"].rejected and not m["f2"].found  # lost at the filter, not at stage 1
    assert [x["id"] for x in comp.unmatched_yes] == ["d-2-4"]  # cited work is not a false positive
    assert [x["id"] for x in comp.other_work] == ["d-2-3"]
    assert [x["id"] for x in comp.rejected] == ["d-2-2"]
    assert annotations.own_yes_count(comp) == 2  # 4 yes - 1 cited - 1 rejected
    assert comp.filter_counts == {"kept": 4, "failed": 0, "vague_effect": 1}

    html = render_html({"nodes": [], "edges": []}, comparison=comp, slug="X")
    assert '<div class="split">' in html and 'class="pane graph-pane"' in html and 'class="pane stages-pane"' in html
    assert "Possible false positives" in html and '1 <span class="of">/ 2' in html
    stage2 = html.split("Stage 2 · filter")[1]
    assert "4 kept, 1 rejected" in stage2 and "Kept · cited work (1)" in stage2
    assert "Rejected · vague effect (1)" in stage2 and "1 rejected sentence(s) match a reference finding" in stage2
    assert "c &rarr; e" in stage2
    assert "lost at the filter (vague effect)" in html  # the missed list says where f2 was lost


def test_compare_with_gold(tmp_path):
    (tmp_path / "ann" / "gold").mkdir(parents=True)
    (tmp_path / "ann" / "gold" / "X.yaml").write_text(GOLD)
    comp = annotations.compare("X", _claims(tmp_path), tmp_path / "ann")
    assert (comp.kind, comp.found, comp.potential, comp.total) == ("gold", 1, 1, 3)
    m = {x.finding.id: x for x in comp.matches}
    assert m["f1"].sentence_id == "d-2-1" and m["f1"].found
    assert m["f2"].sentence_id == "d-2-2" and m["f2"].potential and not m["f2"].found
    assert m["f3"].sentence_id is None and not m["f3"].potential  # nothing similar enough
    assert comp.verdict_counts == {"sentences": 3, "yes": 1, "maybe": 1, "no": 1, "failed": 0}

    html = render_html({"nodes": [], "edges": [], "source_document": {"title": "t"}}, comparison=comp, slug="X")
    assert 'class="badge gold">GOLD' in html and "Missed (1)" in html
    found_at, potential_at = html.index("<h3>Claims found"), html.index("Potential claims found")
    assert found_at < potential_at  # potential sits underneath
    assert html.count('1 <span class="of">/ 3') == 2  # 1/3 found, 1/3 potential
    stage1 = html.split("Stage 1 · causal")[1]
    assert "1 yes, 1 maybe, 1 no" in stage1
    maybe_group = stage1.split("Maybe (1)")[1].split("</details>")[0]
    assert '<span class="chip ref">f2</span>' in maybe_group  # finding tag follows the sentence
    assert comp.unmatched_yes == []  # the one yes sentence matches f1
    assert "Possible false positives" in html and '0 <span class="of">/ 1' in html


def test_gold_beats_silver_and_missing_states(tmp_path):
    root = tmp_path / "ann"
    for kind in ("gold", "silver"):
        (root / kind).mkdir(parents=True)
    (root / "silver" / "X.yaml").write_text(
        "edges:\n- id: e1\n  original_sentence: Blocking ditches raised the water table in the peat.\n")
    comp = annotations.compare("X", _claims(tmp_path), root)
    assert (comp.kind, comp.found, comp.total) == ("silver", 1, 1)
    (root / "gold" / "X.yaml").write_text(GOLD)
    assert annotations.compare("X", _claims(tmp_path), root).kind == "gold"

    no_run = annotations.compare("X", _claims(tmp_path, verdicts=False), root)
    assert not no_run.claims_available and no_run.total == 3
    html = render_html({"nodes": [], "edges": []}, comparison=no_run, slug="X")
    assert "ecolink run X" in html and "&ndash; <span" in html

    none = annotations.compare("Y", None, root)
    assert none.kind is None and "NO REFERENCE" in render_html({"nodes": [], "edges": []}, comparison=none)
    assert "Potential claims found" not in render_html({"nodes": [], "edges": []}, comparison=none)

    # no reference, but a run exists: plain counts, no "/ total"
    unref = annotations.compare("Y", _claims(tmp_path), root)
    html = render_html({"nodes": [], "edges": []}, comparison=unref, slug="Y")
    assert "NO REFERENCE" in html and 'class="of"' not in html and "chip ref" not in html
    assert "Stage 1 · causal" in html and "Maybe (1)" in html


def test_cli_graph_sidebar_uses_run_output(run_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: FakeClient()))
    ann = tmp_path / "ann"
    (ann / "gold").mkdir(parents=True)
    (ann / "gold" / "PEAT01.yaml").write_text(GOLD)
    out = tmp_path / "out"
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out)]) == 0
    assert cli.main(["graph", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "-f", "html",
                     "--annotations", str(ann)]) == 0
    html = (out / "PEAT01" / "PEAT01.html").read_text()
    assert 'class="badge gold"' in html and '2 <span class="of">/ 3' in html


HAND_YAML = """\
format: "interstitial-camo-graphs/1"
article: "PEAT01"
graphs:
  - finding_id: "f1"
    sentence_id: "SID"
    sentence: "Blocking ditches raised the water table."
    graph:
      nodes:
        - {id: "n1", name: "ditch blocking", entity_type: "management_intervention", entity_term: "ditch blocking",
           state_or_change_qualifier: "occurred"}
        - {id: "n2", name: "water table level", entity_type: "environmental_variable", entity_term: "water table",
           measured_attribute: "level", state_or_change_qualifier: "increased"}
      edges:
        - {id: "e1", subject: "n1", predicate: "causes", object: "n2", causal_language: "direct_causal",
           dose_level: "high", dose: {verbatim: "every 50 m"}}
"""


def test_hand_annotate_writes_form_and_resumes(run_corpus, tmp_path):
    from ecolink import annotate

    out = tmp_path / "out"
    args = ["hand-annotate", "PEAT01", "--corpus", str(run_corpus), "-o", str(out),
            "--annotations", str(tmp_path / "ann"), "--no-open"]
    assert cli.main(args) == 0
    page = (out / "PEAT01" / "PEAT01.annotate.html").read_text()
    assert "Blocking ditches in peat" in page and '"findings": []' in page
    sents = json.loads(page.split("const D = ", 1)[1].split(";\nconst KEY", 1)[0])["sentences"]
    assert sents and all(s["id"].count("-") == 2 for s in sents)  # same IDs as `ecolink run`
    assert (out / "docids.json").is_file()

    gold = tmp_path / "ann" / "gold"
    gold.mkdir(parents=True)
    (gold / "PEAT01.yaml").write_text(HAND_YAML.replace("SID", sents[0]["id"]))
    assert cli.main(args) == 0  # an existing gold file is loaded into the form
    page = (out / "PEAT01" / "PEAT01.annotate.html").read_text()
    (f,) = json.loads(page.split("const D = ", 1)[1].split(";\nconst KEY", 1)[0])["findings"]
    (e,) = f["edges"]
    assert e["cause"] == {"entity": "ditch blocking", "attribute": "", "type": "management_intervention",
                          "change": "occurred"}
    assert e["effect"]["attribute"] == "level" and e["dose_level"] == "high" and e["amount"] == "every 50 m"
    assert cli.main(args + ["--fresh"]) == 0
    assert '"findings": []' in (out / "PEAT01" / "PEAT01.annotate.html").read_text()


def test_hand_annotation_yaml_is_read_by_the_scorer(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text(HAND_YAML)
    ((fid, text, graph),) = score.reference_graphs(p)
    (edge,) = score.reference_edges(graph)
    assert (fid, edge.cause, edge.effect, edge.change) == ("f1", "ditch blocking", "water table level", "increased")


# --- study card and details stage ----------------------------------------------------------

def test_parse_details_reply_normalises():
    reply = json.dumps({"results": [
        {"n": 2, "details": [{"claim": 1, "mediator": "", "mediator_change": "increased", "pathway": "stray",
                              "evidence_type": "made_up", "comparator_type": "untreated_control",
                              "dose_level": "high", "significance": "significant", "analysis_method": "anova",
                              "scope": "assertional", "accounts": ["interventionist", "bogus", "interventionist"]}]},
        {"n": 1, "details": [{"claim": 2, "mediator": "light", "mediator_change": "increased",
                              "pathway": "more light", "evidence_type": "randomized_experiment",
                              "accounts": "mechanistic"}, {"claim": "x"}]}]})
    first, second = llm.parse_details_reply(reply, 2)
    (d1,) = first["details"]
    assert (d1["claim"], d1["mediator"], d1["pathway"], d1["evidence_type"]) == (2, "light", "more light",
                                                                                   "randomized_experiment")
    assert d1["accounts"] == ["mechanistic"] and d1["comparator_type"] is None
    (d2,) = second["details"]
    assert d2["mediator"] is None and d2["pathway"] is None and d2["mediator_change"] is None  # no mediator
    assert d2["evidence_type"] is None  # not a CAMO evidence type
    assert d2["accounts"] == ["interventionist"] and d2["dose_level"] == "high"
    with pytest.raises(ValueError):
        llm.parse_details_reply(json.dumps({"results": [{"n": 1, "details": []}]}), 2)


def test_details_schema_matches_camo_vocabulary():
    props = llm.DETAILS_SCHEMA["properties"]["results"]["items"]["properties"]["details"]["items"]["properties"]
    assert set(props["evidence_type"]["anyOf"][0]["enum"]) == set(camo.EVIDENCE_TYPES)
    assert set(props["accounts"]["items"]["enum"]) == set(camo.PHILOSOPHICAL_ACCOUNTS)
    assert set(llm.CARD_SCHEMA["properties"]["study_design"]["anyOf"][0]["enum"]) <= set(camo.EVIDENCE_TYPES)
    assert set(camo.DIRECTION_EVIDENCE) <= set(camo.EVIDENCE_TYPES)


def test_build_graph_writes_mechanism_and_evidence():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    base = {"predicate": "causes", "negated": False, "causal_language": "uncertain_causal", "hedge": "may",
            "source": "this_study", "cause": DITCH_BLOCKING, "effect": WATER_TABLE}
    full = {"mediator": "drainage", "mediator_change": "decreased", "pathway": "blocking slows drainage",
            "evidence_type": None, "comparator_type": "untreated_control", "dose_level": None,
            "significance": "significant", "analysis_method": "anova", "scope": "contingent",
            "accounts": ["interventionist", "mechanistic"]}
    claims = [
        {**base, "sentence_id": "a", "sentence": "S1.", "amount": "intermediate", "condition": "in wet years",
         "compared_to": "open ditches", "details": full},
        {**base, "sentence_id": "b", "sentence": "S2.", "causal_language": "direct_causal",
         "details": {**full, "mediator": None, "pathway": None, "evidence_type": "expert_judgment",
                     "comparator_type": None, "significance": None, "analysis_method": None,
                     "scope": "prototypical", "accounts": ["agency"]}},
        {**base, "sentence_id": "c", "sentence": "S3.", "causal_language": "direct_causal"},  # no details
    ]
    stats = camo.build_graph(graph, claims, card={"study_design": "quasi_experiment"})
    assert stats["nodes"] == 3 and stats["edges"] == 3  # cause, effect and the mediator
    mediator = graph["nodes"][2]
    assert (mediator["name"], mediator["entity_type"], mediator["state_or_change_qualifier"]) == (
        "drainage", "environmental_process", "decreased")
    e1, e2, e3 = graph["edges"]
    assert e1["mediation"] == {"status": "explicitly_asserted", "mediator_node_ids": [mediator["id"]],
                               "pathway_description": "blocking slows drainage"}
    assert e1["evidential_basis"] == {"evidence_types": ["quasi_experiment"], "evidence_objects": ["mechanism"]}
    assert e1["direction"] == {"status": "uncertain", "evidence_for_direction": "experimental"}
    assert e1["comparator"] == [{"status": "explicitly_asserted", "comparator_type": "untreated_control",
                                 "comparator_description": "open ditches"}]
    assert e1["dose_level"] == "intermediate"  # from the amount's level word
    assert e1["strength"] == {"status": "explicitly_asserted", "significance": "significant",
                              "analysis_method": "anova"}
    assert e1["context_dependence"] == {"status": "explicitly_asserted", "scope_conditions": ["in wet years"]}
    assert e1["scope"] == "contingent" and e1["philosophical_accounts"] == ["interventionist", "mechanistic"]
    assert "placeholder" not in e1["annotation_notes"]
    assert e2["evidential_basis"] == {"evidence_types": ["expert_judgment"], "evidence_objects": ["correlation"]}
    assert e2["direction"] == {"status": "asserted", "evidence_for_direction": "theoretical"}
    assert "mediation" not in e2 and "comparator" not in e2 and e2["philosophical_accounts"] == ["agency"]
    # no details: the card still gives the evidence type, accounts fall back to the placeholder
    assert e3["evidential_basis"]["evidence_types"] == ["quasi_experiment"]
    assert e3["philosophical_accounts"] == ["counterfactual"] and "placeholder" in e3["annotation_notes"]


def test_parse_details_keeps_optional_keys_only_when_valid():
    reply = json.dumps({"results": [{"n": 1, "details": [
        {"claim": 1, "mediator": None, "mediator_change": None, "pathway": None, "evidence_type": None,
         "comparator_type": None, "dose_level": None, "significance": None, "analysis_method": None,
         "scope": "assertional", "accounts": ["interventionist"], "dose_min": 5, "dose_max": "11",
         "dose_unit": " ramets/m2 ", "p_value": 0.01, "effect_metric": "made_up", "seasons": ["spring", "monsoon"],
         "necessity": "explicitly_denied", "determinism": "not_addressed", "interaction_type": "synergistic",
         "duration": ""}]}]})
    ((d,),) = [r["details"] for r in llm.parse_details_reply(reply, 1)]
    assert d["dose_min"] == 5 and "dose_max" not in d and d["dose_unit"] == "ramets/m2" and d["p_value"] == 0.01
    assert d["seasons"] == ["spring"] and d["necessity"] == "explicitly_denied"
    for absent in ("effect_metric", "determinism", "interaction_type", "duration"):  # invalid / no moderator / empty
        assert absent not in d


def test_details_prompt_lists_species_and_optional_keys_are_not_required():
    item = ("Results", None, "S. fuscum cover rose.", [(1, {"cause": WATER_TABLE, "effect": WATER_TABLE})])
    sp = [{"name": "Sphagnum fuscum", "abbrev": "S. fuscum", "curie": None}]
    assert llm.details_prompt(None, [item], sp).startswith("Species named in this paper.")
    schema = llm.DETAILS_SCHEMA["properties"]["results"]["items"]["properties"]["details"]["items"]
    assert not set(llm.OPTIONAL_DETAILS) & set(schema["required"])
    assert set(llm.OPTIONAL_DETAILS) <= set(schema["properties"])


def test_build_graph_writes_the_remaining_camo_slots():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    details = {"accounts": ["interventionist"], "scope": "contingent", "significance": "significant",
               "dose_min": 5, "dose_max": 11, "dose_unit": "ramets/m2", "dose_text": "5 to 11 ramets/m2",
               "p_value": 0.003, "effect_size": "40% lower", "effect_value": 40, "effect_metric": "percent_change",
               "strength": "strong", "dose_response_shape": "threshold", "duration": "over three seasons",
               "duration_months": 36, "time_since": "in year 2", "time_since_months": 24, "seasons": ["summer"],
               "moderator": "soil moisture", "interaction_type": "quantitative", "geographic_scope": "lowland bogs",
               "contributing_sole": "contributing_cause", "proximate_distal": "proximate",
               "reversibility": "partially_reversible", "determinism": "indeterministic_process",
               "necessity": "explicitly_asserted", "stability": "explicitly_denied"}
    claim = {"predicate": "causes", "negated": False, "causal_language": "direct_causal", "source": "this_study",
             "cause": DITCH_BLOCKING, "effect": WATER_TABLE, "sentence_id": "a", "sentence": "S1.",
             "details": details}
    camo.build_graph(graph, [claim], card={"study_design": "randomized_experiment",
                                           "ecosystem": "boreal_temperate_and_montane_peat_bogs"})
    (edge,) = graph["edges"]
    moderator = next(n for n in graph["nodes"] if n["name"] == "soil moisture")
    assert edge["dose"] == {"minimum_value": 5.0, "maximum_value": 11.0, "unit_text": "ramets/m2",
                            "verbatim": "5 to 11 ramets/m2"}
    assert edge["strength"] == {"status": "explicitly_asserted", "significance": "significant",
                                "effect_metric": "percent_change", "qualitative_descriptor": "strong",
                                "dose_response_shape": "threshold", "p_value": 0.003,
                                "quantitative_value": "40% lower", "quantitative_numeric": 40.0, "dose_response": True}
    assert edge["temporal_extent"] == {"duration_text": "over three seasons", "time_since_intervention_text": "in year 2",
                                       "duration_months": 36.0, "time_since_intervention_months": 24.0,
                                       "observation_seasons": ["summer"]}
    assert edge["moderation"] == {"status": "explicitly_asserted", "moderator_node_ids": [moderator["id"]],
                                  "interaction_type": "quantitative"}
    assert edge["context_dependence"] == {"status": "explicitly_asserted", "geographic_scope": "lowland bogs"}
    assert (edge["contributing_sole"], edge["proximate_distal"], edge["reversibility"], edge["determinism"],
            edge["necessity"], edge["stability"]) == ("contributing_cause", "proximate", "partially_reversible",
                                                      "indeterministic_process", "explicitly_asserted",
                                                      "explicitly_denied")
    assert edge["ecosystem_context"] == "boreal_temperate_and_montane_peat_bogs"
    single = camo.detail_slots({"details": {"dose_min": 9}}, None, None, "causes", "direct_causal")
    assert single["dose"] == {"numeric_value": 9.0}


def test_run_edges_reads_details_keyed_by_claim_number():
    claim = {"source": "this_study", "cause": DITCH_BLOCKING, "effect": WATER_TABLE, "predicate": "causes",
             "negated": False, "id": "s-c2"}
    other = {**claim, "source": "cited_work", "id": "s-c1"}
    sentence = {"extract": {"claims": [other, claim]},
                "details": {"details": [{"claim": 2, "significance": "significant"}], "claims": ["2|x|causes|y|None"]}}
    (edge,) = score.run_edges(sentence)
    assert edge.edge == {"claim": 2, "significance": "significant"}
    old_shape = {"extract": {"claims": [claim]}, "details": {"claims": {"s-c2": {"significance": "marginal"}}}}
    assert score.run_edges(old_shape)[0].edge == {"significance": "marginal"}


def test_build_graph_skips_direction_for_associations_and_nulls():
    graph = {"source_document": {"document_id": "abc"}, "nodes": [], "edges": []}
    base = {"source": "this_study", "cause": DITCH_BLOCKING, "effect": WATER_TABLE, "hedge": None}
    camo.build_graph(graph, [
        {**base, "sentence_id": "a", "predicate": "associated_with", "negated": False,
         "causal_language": "associational"},
        {**base, "sentence_id": "b", "predicate": "causes", "negated": True, "causal_language": "no_relationship"},
    ])
    assert ["direction" in e for e in graph["edges"]] == [False, False]


def test_card_reads_abstract_and_methods_only(run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable(), client).run(corpus.load("PEAT01", run_corpus))
    (prompt,) = client.card_prompts
    assert "closed chambers" in prompt  # methods
    assert "Ditch blocking raises" not in prompt  # introduction
    assert ctx.info["card"]["card"] == {"study_design": "quasi_experiment",
                                        "design_summary": "Blocked vs open ditches.",
                                        "ecosystem": "boreal_temperate_and_montane_peat_bogs"}


def test_details_stage_asks_about_this_study_claims_only(run_corpus):
    client = FakeClient()
    ctx = extraction_pipeline(DocTable(), client).run(corpus.load("PEAT01", run_corpus))
    assert client.details_calls == [1]  # the cited_work sentence is not asked about
    (prompt,) = client.details_prompts
    assert prompt.startswith("Study design: quasi_experiment. Blocked vs open ditches.")
    assert "1. ditch blocking (occurred) --causes--> water table level (increased)" in prompt
    assert "found that" not in prompt
    assert ctx.info["details"]["claims"] == 1 and ctx.info["details"]["claims_with_details"] == 1
    (edge,) = ctx.graph["edges"]
    assert edge["evidential_basis"]["evidence_types"] == ["quasi_experiment"]
    assert edge["philosophical_accounts"] == ["interventionist"] and edge["scope"] == "assertional"


def test_details_stage_drops_answers_about_claims_not_asked(run_corpus):
    class Chatty(FakeClient):
        def _details(self, user):
            reply = json.loads(super()._details(user))
            reply["results"][0]["details"].append({**reply["results"][0]["details"][0], "claim": 7})
            return json.dumps(reply)

    ctx = extraction_pipeline(DocTable(), Chatty()).run(corpus.load("PEAT01", run_corpus))
    (s,) = [s for s in ctx.sentences if "details" in s.annotations]
    assert [d["claim"] for d in s.annotations["details"]["details"]] == [1]


def test_cli_details_reuse_and_no_details(run_corpus, tmp_path, monkeypatch, capsys):
    client = FakeClient()
    monkeypatch.setattr(llm.BrineClient, "from_env", classmethod(lambda cls, **kw: client))
    out = tmp_path / "out"
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "card: study design quasi_experiment" in printed
    assert "details: 1 of 1 this_study claims (0 with a mechanism), 0 sentences failed" in printed
    claims = json.loads((out / "PEAT01" / "PEAT01.claims.json").read_text())
    assert claims["claims"][0]["details"]["evidence_type"] == "quasi_experiment"
    assert "details" not in claims["claims"][1]  # cited_work: never asked
    # reuse: nothing new is asked
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse",
                     "causal,extract,card,details"]) == 0
    assert len(client.card_prompts) == 1 and client.details_calls == [1]
    assert "(1 reused)" in capsys.readouterr().out
    # extract re-run with the same claims: details still reused; card not named, so asked again
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "causal,details"]) == 0
    assert len(client.card_prompts) == 2 and client.details_calls == [1]
    # --no-details: no card, no details, placeholder accounts
    assert cli.main(["run", "PEAT01", "--corpus", str(run_corpus), "-o", str(out), "--reuse", "causal,extract",
                     "--no-details"]) == 0
    assert len(client.card_prompts) == 2 and client.details_calls == [1]
    graph = yaml.safe_load((out / "PEAT01" / "PEAT01.camo.yaml").read_text())
    (edge,) = graph["edges"]
    assert "evidential_basis" not in edge and "placeholder" in edge["annotation_notes"]
