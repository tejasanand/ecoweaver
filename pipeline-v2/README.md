ecolink
=======

Turns restoration-ecology papers in ./corpus into causal knowledge graphs in
the CAMO format (Causal Mosaic schema, ../causalmosaic/causalmosaic.yaml).

Setup:   uv sync
Usage:   uv run ecolink run <paper>      extraction pipeline -> claims + CAMO graph
         uv run ecolink graph <paper>    render a graph (yaml/svg/png/html)
         uv run ecolink score [<paper>]  score a run against annotations/ (edge level)
         uv run ecolink hand-annotate <paper>
                                         HTML form for writing a gold annotation by hand:
                                         pick sentences, add edges; the YAML for
                                         annotations/gold/<slug>.yaml builds at the bottom
                                         (autosaved in the browser; an existing gold file
                                         is loaded back in, --fresh to start empty)

<paper> can be a slug (2F76GVEE), a filename (2F76GVEE.md) or a path
(corpus/2F76GVEE.md). Both `run` and `graph` write into a folder named after
the paper, ./out/<slug>/ (change the root with -o); `graph` writes:

  <slug>.camo.yaml   the CAMO CausalGraph
  <slug>.svg         causal diagram (browser or image viewer)
  <slug>.png         raster of the same (needs rsvg-convert or ImageMagick)
  <slug>.html        interactive diagram + node/edge tables + raw YAML

Pick outputs with -f, e.g. `-f svg,html`. Add --open to open the result.

The HTML page is split in half. Left: the graph (interactive diagram drawn
with force-graph: hover a node or edge to see all its CAMO fields, drag nodes,
scroll to zoom; then node and edge tables, YAML). Right: what each pipeline stage produced, read from
<slug>.claims.json, with scores against a reference on top:
  scores vs reference   GOLD (human) or SILVER (machine) badge; claims found
                        (findings whose sentence got "yes"), potential claims
                        found (same for "maybe"), possible false positives, and
                        the missed findings with the stage that lost them
  preprocessing         doc ID, sections, sentences, citations
  stage 1 causal        sentences by verdict, with cues
  stage 2 filter        (parked) kept by source, rejected by reason
  stage 3 extract       claims as cause -> effect arrows, by source
  ontology              species with NCBITaxon IDs, entity names changed or grounded
Sentences matching a reference finding carry its ID (e.g. f12) in every list.
References live in annotations/gold/<slug>.yaml and annotations/silver/<slug>.yaml
(gold wins; see annotations/README.md). Run `ecolink run <paper>` into the same
-o directory first: `graph` draws the graph `run` wrote and reads the claims file.

ecolink run
  Needs BRINE_API_KEY (environment or .env); BRINE_URL defaults to
  https://brine.sharcnet.ca (BRINE_URI also accepted). Any OpenAI-compatible
  endpoint works the same way. Brine serves Qwen3.8-27B (default) and
  DeepSeek-V4-Flash-0731. Replies are schema-constrained JSON, as in
  ../ecoweaver/pipeline/camo_pipeline/llm.py. Options:
    --sentence-batch-size N   sentences per LLM request (default 12)
    --extract-batch-size N    sentences per extract request (default 6)
    --details-batch-size N    sentences per details request (default 4)
    --no-details              skip the study card and details stage (no mechanism or
                              evidence in CAMO; accounts fall back to a placeholder)
    --provider NAME           brine (default), regolo or openrouter (OPENROUTER_API_KEY;
                              model qwen/qwen3.8-27b, the same model as Brine's default)
    --offline                 skip the NCBITaxon lookups (species get no IDs)
    --workers N               concurrent LLM requests (default 4)
    --model NAME              Brine model (default $BRINE_MODEL or Qwen3.8-27B)
    --doc-table PATH          document-ID table (default <out>/docids.json)
    --no-llm                  preprocessing only
    --filter                  also run the stage-2 filter (experimental, TODO)
    --reuse STAGES            take these LLM stages (causal,filter,extract,card,details) from
                              the existing claims file instead of re-running
                              them, e.g. --reuse causal to re-run only extract
  Writes out/<slug>/<slug>.claims.json (intermediate: every sentence with its
  ID, citations and LLM results, plus a flat "claims" list),
  out/<slug>/<slug>.camo.yaml, and updates the shared document-ID table.

  Stages: register (doc ID) -> clean (markdown -> prose sections, split off
  references) -> cite (in-text citations -> doc:<id>) -> segment (sentence
  IDs <doc-id>-<section>-<sentence>; section = heading number in file order,
  0 = before the first heading) -> species (no LLM: species named in the paper,
  italic binomials plus plain ones whose "G. epithet" abbreviation also appears,
  looked up in NCBITaxon via EBI's OLS4, exact unique match only, cached in
  <out>/ncbitaxon_cache.json; runs before the LLM stages so the details prompt can
  list them, telling the model to write those species by their full name) -> causal (LLM pass 1, every sentence: does it
  contain a causal claim? yes / maybe / no, where maybe = annotators could go
  either way) -> filter (TODO, off by default; `--filter` runs it: LLM pass 2, yes/maybe sentences only, with the section
  title and previous sentence as context: keep the claim if both ends name an
  identifiable thing (taxon, variable, process, intervention), else reject as
  vague_cause / vague_effect / about_the_study; it never re-judges whether
  there is a claim; label the source this_study /
  cited_work / background; name the cause and effect) -> extract (LLM pass 3,
  yes/maybe sentences, same context: every claim as cause -> effect, each side
  an entity + entity type + measured attribute + change, plus predicate,
  negation, causal language, hedge words and source this_study / cited_work /
  background) -> card (LLM, once per paper: the study design, a CAMO evidence type,
  and the ecosystem (IUCN GET level 3) from the abstract and methods) -> details
  (LLM pass 4, sentences with this_study claims, same context plus the card and the
  species list: per claim the mechanism (mediator, its change, pathway), evidence
  type, comparator type, dose level, significance, analysis method, scope and
  philosophical accounts; plus, only when the sentence states them, dose numbers and
  unit, P value, effect size and metric, qualitative strength, dose-response shape,
  timing (duration, time since the cause, lag, grain, seasons), a moderator and its
  interaction type, geographic/temporal scope, and the framing slots
  contributing_sole, proximate_distal, reversibility, determinism, necessity,
  sufficiency, temporal_ordering, specificity, stability, proportionality) -> ground (no LLM:
  abbreviations like "S. canadensis" are written out in node names (mediators too),
  and an entity that is exactly a species gets its NCBITaxon ID as entity_term)
  -> build (no LLM: this_study claims become CAMO nodes and edges;
  nodes merge on entity + attribute + change + type; cited and background claims
  stay in claims.json only; a mediator becomes its own node, referenced by the
  edge's mediation; camo.detail_slots maps details, the card's design and
  extract's condition / compared_to / amount to CAMO's mediation,
  evidential_basis, direction, comparator, dose_level, strength, scope and
  context_dependence).
  Still placeholders in CAMO: entity_term holds the entity text for anything that
  isn't exactly a species; philosophical_accounts falls back to a fixed rule
  (regularity for associations and null results, else counterfactual) only for
  claims without details, noted in annotation_notes. TODO: an ontology stage.

  Document IDs: 10 hex chars of sha1 of the first match key. The table maps
  every key (doi:..., t:<surname>|<year>|<title words>, raw:..., slug:...) to
  an ID, so one work cited in differently formatted reference lists gets one
  ID. Corpus papers are registered from corpus/index.csv on every run.

Layout
  src/ecolink/corpus.py      find papers, read corpus/index.csv metadata
  src/ecolink/pipeline.py    paper -> CAMO graph; ordered list of stages
  src/ecolink/doctable.py    document-ID hash table
  src/ecolink/textclean.py   markdown -> prose sections
  src/ecolink/citations.py   reference-list parsing, in-text citation rewriting
  src/ecolink/segment.py     sentence splitting and IDs
  src/ecolink/llm.py         Brine client, prompts, reply parsing
  src/ecolink/intermediate.py  <slug>.claims.json format
  src/ecolink/camo.py        CAMO graph construction + vocab tables
  src/ecolink/render/        visualisation layer (layout, SVG, HTML, PNG; force.py =
                             interactive graph, force-graph vendored in render/vendor/, MIT)
  src/ecolink/cli.py         `ecolink` command

Add a stage by implementing `name` and `run(ctx)` and appending it in
`extraction_pipeline()`.

Tests: uv run pytest
