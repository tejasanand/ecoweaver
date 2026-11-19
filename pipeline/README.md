# From FACETS to CAMO: extraction pipeline and evaluation harness

GENE 403 capstone, team ECO-01 (Eddie Luan, Tanveer Gill, Tejas Singh Anand, Devon Kisob,
Dang Le), for EcoWeaver.

This turns causal claims in the 308 Canadian restoration studies mapped by Alamenciak et al.
(2023, *FACETS*) into CAMO (Causal Mosaic) graphs, and measures how much nuance survives.
The evaluation harness, EcoWeaver's top priority, is the core of the project: every design
choice here was made by running it.

* **Plain-language walk-through:** [docs/PIPELINE.md](docs/PIPELINE.md)
* **How scoring works:** [docs/EVALUATION.md](docs/EVALUATION.md)
* **Latest numbers:** [reports/comparison.md](reports/comparison.md) and [docs/RESULTS.md](docs/RESULTS.md)
* **Credits** (BirdOfPray, EcoWeaver, data and licences): [CREDITS.md](CREDITS.md)

## Results at a glance (Murphy 2005 gold, 72 edges)

Scored sentence by sentence: a claim counts only when it matches Tim's claim from the same
sentence (the `same_sentence` block in each score file).

| design (Qwen3.8-27B) | claims found (F1) | partial-credit F1 | hedges kept | context kept |
|---|---|---|---|---|
| generic "cause → effect" baseline | 0.42 | 0.17 | 0.42 | 0.00 |
| A, schema-guided | **0.77** | 0.53 | 0.67 | 0.44 |
| B, staged | 0.75 | 0.49 | 0.65 | 0.33 |
| H, A + nuance pass | **0.77** | **0.54** | **0.72** | **0.55** |

The looser whole-paper view gives B 0.95 claims found, but 24 of its 70 pairs there match a
gold claim from another sentence.

These are development numbers: prompt p1 quoted two dose phrases from Murphy, and design
choices were made while looking at these scores (docs/RESULTS.md, "Contamination"). All outputs
are 100% schema-valid with exact source spans. The calibrated judge estimates
design A's precision at 0.61 with no gold, close to the gold-based 0.56. Details, caveats and
the silver results: [docs/RESULTS.md](docs/RESULTS.md).

## Setup

```bash
cd pipeline
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put the Brine credentials in `pipeline/.env` (never commit this file; `.gitignore` excludes it):

```
BRINE_URL=https://brine.sharcnet.ca
BRINE_API_KEY=<key from EcoWeaver>
```

The corpus is read from `../corpus` (override with `CAMO_CORPUS_DIR`).

## Run it

All commands are run from `pipeline/` with `PYTHONPATH=.`:

```bash
export PYTHONPATH=.
.venv/bin/python -m camo_pipeline extract --design H --papers gold --run H_gold
.venv/bin/python -m camo_pipeline check   --run H_gold
.venv/bin/python -m camo_pipeline score   --run H_gold --ref gold
.venv/bin/python -m camo_pipeline judge   --run H_gold
.venv/bin/python -m camo_pipeline report  --runs generic_gold A_gold H_gold
```

* `--design`: `generic` (baseline), `A` (schema-guided), `B` (staged), `H` (A, then a
  per-sentence nuance pass).
* `--papers`: `gold`, `silver`, `dev` (both), `all` (308 papers) or slugs `YKQQZV93,4CB9X9XE`.
* Model: `CAMO_EXTRACT_MODEL` (default `Qwen3.8-27B`); judge: `CAMO_JUDGE_MODEL` (default
  `DeepSeek-V4-Flash-0731`). Keep the two from different model families.
* Every model answer is cached in `.cache/`, so re-running or rebuilding is free. `--tag NAME`
  draws fresh samples (for the stability check). `--force` rebuilds outputs from the cache.
* `CAMO_OFFLINE=1` makes every model and embedding call cache-only: a miss raises an error
  instead of calling Brine.
* Whole corpus: `extract --design H --papers all --run H_all --parallel 2`, then `check --run H_all`
  and `judge --run H_all --limit 300`. No gold is needed for those two.

Tests (no endpoint needed): `.venv/bin/python -m pytest -q`

## Output

`runs/<run>/` holds, per paper:

* `<slug>.yaml`: one CAMO graph per finding (sentence), in the same `interstitial-camo-graphs/1`
  layout as EcoWeaver's gold file. Every edge carries `original_sentence` and `source_spans` with
  exact character offsets into the corpus file.
* `<slug>.graph.yaml`: the merged per-paper `CausalGraph` with `source_documents`.
* `<slug>.claims.json`: the model's raw claims, study card and species list.
* `run.json` (tokens, time, dropped chunks), `checks.json`, `score_gold.json`,
  `score_silver.json`, `judge.json`, `stability.json`.

## Layout

```
camo_pipeline/
  corpus.py      sections, sentences with offsets, chunks
  taxa.py        species list, NCBITaxon grounding (table, then OLS4 exact match)
  claims.py      JSON Schemas for model answers, built from CAMO's enums
  prompts/       rules.txt (annotation rules in plain English), example.txt (invented paper)
  extract.py     designs generic, A, B, H and the study card
  build.py       claims -> CAMO (no model calls)
  llm.py         Brine client, caching, retries, token accounting, embeddings
  evaluate/      load, similarity, score, checks, judge, report
data/gold        Murphy 2005, human gold
data/silver      seven machine-made, hand-cleaned references (BirdOfPray, MIT)
schema/          CAMO 0.10.0 (vendored)
third_party/     BirdOfPray scorer (MIT), used as a cross-check
tools/           birdofpray_score.py
```

## What is not done

* **Design C (fine-tuning)** needs GPU training time on Nibi and many more annotated papers
  than the one gold file. Inference-only access through Brine cannot do it.
* **One gold paper.** Silver references stand in for more, but they are machine-drafted. Two
  annotators on a handful of new papers would give both more gold and an agreement ceiling.
* **Ontology grounding beyond taxa.** Attributes, processes and interventions stay as text,
  which the schema allows. ENVO, PATO and ELMO lookups (BirdOfPray's committed indexes are a
  starting point) are the next step.
* **Whole-corpus run.** The code supports it. On the shared endpoint it takes hours, so it
  should be run as a batch job.
