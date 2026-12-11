ecolink: project handover
=========================

Read this, then notes/OPEN_ISSUES.md (decisions still open) and README.md (commands).

1. What it does
---------------
ecolink turns restoration-ecology papers into causal knowledge graphs. Input is a
corpus of papers as markdown (corpus/<slug>.md, 308 papers, metadata in
corpus/index.csv). Output, per paper, is a graph in the Causal Mosaic (CAMO) schema
(../causalmosaic/causalmosaic.yaml): nodes are ecological variables (a species, a soil
property, a management action), edges are causal claims the authors make (cause ->
effect, with direction, negation, strength of language, dose and the source sentence).
The goal is to make findings scattered across hundreds of papers queryable: which
interventions have been shown to affect which outcomes.

2. How it works
---------------
`ecolink run <paper>` runs a staged pipeline (src/ecolink/pipeline.py). Cheap
deterministic steps first, an LLM only where language understanding is needed:

  register   give the paper a stable document ID (doctable.py, out/docids.json)
  clean      markdown -> numbered sections of prose; references split off (textclean.py)
  cite       parse the reference list; in-text citations become doc:<id> (citations.py)
  segment    sentences with IDs <doc-id>-<section>-<n> (segment.py)
  species    no LLM: species named in the paper get NCBITaxon IDs via the OLS4 service
             (taxa.py). Runs before the LLM stages so the extract prompt can list them.
  causal     LLM stage 1: does each sentence contain a causal claim? yes/maybe/no.
             Deliberately generous (recall first).
  filter     LLM stage 2, PARKED (off unless --filter): reject vague claims.
  extract    LLM stage 3 on yes/maybe sentences: every claim as structured JSON
             (cause and effect each with entity, entity type, attribute, change;
             predicate, negated, causal language, hedge, amount, levels, condition,
             compared_to, source = this_study / cited_work / background).
             (No species list: it cost Qwen ~8 Murphy gold edges; ground expands names.)
             Replies are constrained to a JSON schema and validated (llm.py).
  card       LLM, once per paper: the study design (a CAMO evidence type) from the abstract
             and methods, shown to the details stage and used as the default evidence type.
  details    LLM stage 4 on sentences with this_study claims: per claim the mechanism
             (mediator, its change, pathway), evidence type, comparator type, dose level,
             significance, analysis method, scope and philosophical accounts (always), plus
             optional keys given only when the sentence states them (llm.OPTIONAL_DETAILS):
             dose numbers, P value, effect size, dose-response shape, timing, moderator,
             geographic/temporal scope and the framing slots (contributing_sole, necessity,
             ...). The card also gives the ecosystem. camo.detail_slots writes them all to
             CAMO. `--no-details` skips card and details.
  ground     no LLM: abbreviated names ("S. canadensis") in entities are expanded; an
             entity that is exactly a listed species gets its NCBITaxon ID.
  build      no LLM: this_study claims become CAMO nodes and edges (camo.py). Claims
             from cited work stay in the claims file but are not graphed.

Outputs in out/<slug>/: <slug>.claims.json (every sentence with every stage's result,
i.e. the full audit trail) and <slug>.camo.yaml (the graph). `ecolink graph` renders
it (svg/png/html, plus an interactive force-directed view in render/force.py).

Code map:
  src/ecolink/   pipeline.py, llm.py (prompts, schemas, parsing, client), camo.py,
                 taxa.py, score.py (scorer), annotate.py (hand-annotation form),
                 render/ (graph pages), cli.py (run | graph | score | hand-annotate)
  tools/         scorer_ecoweaver.py (second scorer), claude_extract.py (run the
                 extract stage with replies written elsewhere), make_results.py,
                 pipeline_page.py (out/pipeline.html: every stage in a sidebar tab, with
                 the current prompts, a real batch and reply, and why each stage is built so)
  tests/         `uv run pytest`

LLM access: llm.BrineClient, an OpenAI-compatible client. Providers:
  brine   (default) SHARCNET's Brine: BRINE_URL or BRINE_URI, BRINE_API_KEY, BRINE_MODEL
  regolo  `--provider regolo` or ECOLINK_PROVIDER=regolo: REGOLO_API_KEY, REGOLO_MODEL
  openrouter `--provider openrouter`: OPENROUTER_API_KEY, OPENROUTER_MODEL (default
          qwen/qwen3.8-27b, the same model; reasoning off, routed only to hosts that honour
          the JSON schema)
Default model on both: Qwen 3.8 27B (thinking off). Keys go in .env (never commit it).
LLM stages can reuse stored results (`--reuse causal` re-runs only extract onward), so
a prompt change re-runs only the stage it affects. Each stage records the model and
endpoint in the claims file.

3. Key design decisions (and why)
---------------------------------
- Every edge keeps its exact source sentence and ID, so any claim can be audited.
- Rules that can be deterministic live in code, not in the prompt. Example: dose
  splitting. The model only lists the levels the sentence names (`levels`, a list of
  lists, one per way the sentence enumerates them); llm.split_levels makes one claim
  per level using the shortest (least specific) list, and a lone list of bare numbers
  ("densities of 9 and 11 ramets/m2") stays one claim. Claims differing only in amount
  stay separate graph edges.
- Attribute rule: an attribute (what is measured: cover, survival) is filled only if
  the sentence names it; without the rule the model invented generic words like
  "abundance" for about half of all attributes.
- Recall first: stage 1 and extract are generous; precision is meant to come later
  from the (parked) filter, which can only remove claims.
- Prompt examples are invented, never copied from an evaluation paper.
- One change at a time, measured before and after on the same papers.

4. Evaluation
-------------
References (annotations/; `gold` wins over `silver` for the same paper):
  gold/YKQQZV93.yaml   Murphy 2005, the only human gold so far: 25 findings, 72 edges.
                       Known inconsistency: it splits claims by dose level in one
                       sentence but not in an equivalent one (OPEN_ISSUES 1).
  silver/              7 machine-made annotations from the ecoweaver project, written
                       by Claude, NOT human. 4CB9X9XE, 3KPITIV3, 6HKWT4QG and ITXNQ843
                       had their claims reviewed by a person; 2F76GVEE, 4C479SU8 and
                       V3H4MP29 got mechanical clean-up only. Because Claude wrote them,
                       they flatter Claude runs; the human gold is the fair test.
  planned gold         Q52CJEGH (prairie restoration, factorial experiment) and 5PA9W896
                       (lake benthos recovery, observational), being annotated by hand.

`ecolink hand-annotate <paper>` makes new gold: an HTML form listing every sentence
(same IDs as `run`); pick sentences, add edges; the YAML at the bottom is in the gold
format and is read by the scorer as is. It shows no pipeline output, so the annotation
is not anchored on what the pipeline found. Autosaves in the browser; an existing gold
file is loaded back in (--fresh to start empty).

Scorers:
  `ecolink score <paper> [-v]` (score.py), the main one. Edge level, same sentence
     only: each reference finding is aligned to a run sentence by word overlap, and
     the run's edges for it are that sentence's this_study claims. An edge matches when
     the causes share a content word and the effects share at least half of the
     smaller side's content words (species names ignored), after expanding the paper's
     abbreviations, mapping chemical names to formulas and stripping suffixes. Greedy
     one-to-one pairing. Reports recall, precision (on reference sentences only) and
     agreement on change and negation. Every reference edge counts as annotated; an
     earlier version that merged repeated edges was dropped as confusing. Word matching
     makes it approximate: use it for before/after comparisons.
  tools/scorer_ecoweaver.py: the ecoweaver project's scorer (embedding similarity,
     Hungarian pairing), reported alongside as a check. Use its embedding mode; its
     word-only mode is far too strict on silver.

results/: one file per design (results/<design>.md: every paper x every scorer),
a summary table in results/README.md, the runs themselves in results/runs/, and each
prompt version in results/prompts/. Regenerate with
  uv run --with numpy --with scipy python tools/make_results.py --copy
after adding a design to DESIGNS in that script.

5. Results so far (our edge scorer: matched / reference edges, precision)
-------------------------------------------------------------------------
                          Murphy (gold)   2F76GVEE (silver)   4CB9X9XE (reviewed silver)
  Qwen, attribute rule    39/72  .91      67/105 .79          21/48 .60
  Qwen, + levels rule     47/72  .89      65/105 .77          22/48 .65
  Claude, attribute rule  47/72  .89      74/105 .77          26/48 .62
  Claude, + levels rule   54/72  .81      74/105 .77          29/48 .66

- Claude extracts noticeably more than Qwen with the same prompt, mainly by splitting
  lists and catching claims stated inside noun phrases. The Claude runs were made
  without an API: tools/claude_extract.py dumps the exact extract requests, a Claude
  instance answers each request seeing only the system prompt, the batch and the
  schema, and the replies are replayed through the pipeline. Replaying Qwen's own
  stored replies reproduces the Qwen run exactly, which validates the harness.
- The levels rule only changes Murphy; it split nothing on the silver papers. Murphy
  reports results dose by dose, which few other papers do, so the gain says little
  about the corpus (OPEN_ISSUES 1.1).
- Run-to-run variation is about 1-3 edges per paper.
- Earlier designs (first extract prompt, a list-splitting rule, compact replies,
  DeepSeek as the model, the filter) are in results/ for reference; all were superseded
  or dropped.
- Where Murphy recall is still lost: the gold repeats claims per dose/comparison level;
  edges the annotator inferred from reasoning sentences rather than stated; one clause
  read two ways; stage 1 rejecting 2 gold sentences; scorer word-matching misses
  (leaf/leaves, count/number, fruits/siliques).

6. Open issues and next steps
-----------------------------
See notes/OPEN_ISSUES.md for detail. In short:
  - Keep or drop the levels rule (gain is Murphy-only).
  - Long extract replies can exceed the 4096-token reply limit and fail a whole batch.
    Workaround: re-run with --reuse causal,extract --extract-batch-size 2. Real fix:
    raise max_tokens or retry failed batches one sentence at a time.
  - Scorer improvements (proposed, not built): irregular plurals, synonyms the paper
    defines in brackets, requiring negation to agree when pairing, optimal instead of
    greedy pairing. Decide first whether count/number/abundance count as one
    measurement. Rescore every design after any scorer change.
  - Source labelling: in discussion-heavy papers the authors' own interpretations that
    cite support get labelled cited_work and never reach the graph.
  - More human gold (the two planned papers), then score every design on them and on
    the four reviewed silver papers.
  - Run the full corpus (308 papers): ~15-40 min per paper on Brine; Regolo is faster
    (check it scores the same as Brine on Murphy before switching).
  - Filter stage: parked until recall is as high as it will go.
  - Not yet measured: share of species nodes grounded to NCBITaxon; accuracy of the
    source label.

7. Working on it
----------------
  uv sync; uv run pytest
  uv run ecolink run <slug> [-o <dir>] [--reuse causal] [--provider regolo]
  uv run ecolink score <slug> -o <dir> -v
  uv run ecolink graph <slug> --open
  uv run ecolink hand-annotate <slug>
To try a prompt change: copy the paper's out/<slug>/ (plus out/docids.json and
out/ncbitaxon_cache.json) into a new output dir, run there with --reuse causal, score,
and add the dir as a design in tools/make_results.py. Never present silver scores as
accuracy, and never present machine annotations as human. Branch scratch/end-to-end
holds unmerged exploration (a details stage for CAMO edge slots, corpus batch/merge,
silver generation); treat it as reference only.

8. Details stage (added 2026-12-11)
-----------------------------------
The card and details stages fill the CAMO slots that were placeholders: mechanism
(mediation + a mediator node), evidence (evidential_basis, direction.evidence_for_direction),
comparator, dose_level, strength, scope, context_dependence and philosophical_accounts.
Measured on Murphy with levels-qwen's claims reused (results/details-qwen.md; ecoweaver
scorer, same-sentence, word overlap only): claim F1 0.73 -> 0.73, partial-credit F1
0.39 -> 0.51; retention of confidence 0.59 -> 0.72, mechanism 0.00 -> 0.29, context
0.00 -> 0.49, evidence 0.06 -> 0.46. The card and details calls went through OpenRouter
(~25 s per paper). Silver rows are in the same file but rest on few pairs in word mode;
rescore them with embeddings (tools/make_results.py) before reading them.
This is separate from the details stage on scratch/end-to-end; compare before merging.
