# How the evaluation harness works

The harness answers one question: **how much of what a paper says about cause and effect
survived the trip into CAMO?** It is built to be re-run unchanged every session, on any
design, so that design choices are made by measurement rather than taste.

It has four parts. Parts 1 and 2 need a reference annotation. Parts 3 and 4 run on any
paper, which matters because only one of the 308 papers has a human annotation.

| part | needs a reference? | command |
|---|---|---|
| 1. Claim alignment and partial credit | yes | `score` |
| 2. Nuance retention by type | yes | `score` |
| 3. Deterministic checks | no | `check` |
| 4. LLM judge with a measured error rate | no (calibrated once on gold) | `calibrate-judge`, `judge` |

## References

* **Gold:** Murphy (2005), annotated by hand by Tim Alamenciak (25 findings, 72 edges, 97
  nodes). `data/gold/YKQQZV93.yaml`, the file EcoWeaver sent on 2026-11-16.
* **Silver:** seven papers annotated by Claude and then cleaned and checked by hand by the
  BirdOfPray team at Evidence Jam 2026 (`data/silver/`, MIT licence, see
  `data/silver/BIRDOFPRAY_NOTES.md`). Machine-made, so they are reported separately and never
  mixed with gold numbers.

No annotation from the gold or silver files is ever sent to the model, and nothing is
fine-tuned. The worked example in the prompt is an invented paper. **Two leaks were found
afterwards** (see `docs/RESULTS.md`, "Contamination"): prompt p1 quoted two dose phrases from
the gold paper, and p2's new rule used an example from a silver paper. p3, the default, removes
both.

## 1. Claim alignment and partial credit (RQ1)

Each predicted edge is paired with at most one reference edge by a one-to-one assignment
(Hungarian algorithm). Two edges can be paired only if their causes are the same kind of
thing and their effects are the same kind of thing (entity similarity at least 0.5). Shared
NCBITaxon IDs decide this outright. Otherwise the stronger of two signals counts: word
overlap, or the cosine similarity of `qwen3-embed` vectors, rescaled so unrelated phrases
score near 0. The pair score is 0.45 x cause similarity + 0.45 x effect similarity + 0.10 x
sentence overlap, and a pair needs at least 0.5.

An aligned pair is a **found claim**. That gives claim precision, recall and F1.

Each aligned pair is then scored **field by field**. A field counts only if the reference
fills it, so a prediction is not punished for detail the annotator left out (the gold file
marks every finding `fit: lossy`). Extra detail is counted separately as
`added_not_in_reference`.

| group | field | weight | score |
|---|---|---|---|
| core | effect direction | 1 | 1 same, 0.5 one side unstated, 0 opposite |
| core | cause direction | 0.5 | as above |
| core | predicate | 1 | 1 same, 0.5 same family (causes / contributes_to / enables) |
| core | null result | 1 | 1 if both agree it is (or is not) a null result |
| confidence | causal language | 1 | 1 same, 0.5 neighbours (direct vs hedged, hedged vs associational) |
| confidence | significance | 0.5 | exact |
| mechanism | mediation | 1 | similarity of mediator names |
| context | dose | 0.5 | overlap of the numbers, plus unit |
| context | dose level, comparator, scope | 0.5 each | exact or set overlap |
| context | conditions, time | 0.5 each | presence (conditions graded by text similarity) |
| evidence | evidence type | 1 | set overlap |
| evidence | analysis method | 0.5 | exact |
| evidence | philosophical accounts | 0.5 | set overlap |

A pair's **credit** is the weighted mean of its applicable fields. Summing credit over pairs
gives **partial-credit precision, recall and F1**. **Exact-match F1** counts only pairs with
every field right. The gap between the two is the answer to RQ1: exact match throws away
claims that are mostly right.

**Same-sentence view.** The alignment above leans on entities, so when a paper keeps linking
the same species, a claim can pair with a reference claim from another sentence. Every score
file therefore also has a `same_sentence` block. It keeps only predicted edges on a sentence
the reference annotated (others are counted in `pred_edges_elsewhere` and not scored), runs the
same alignment but allows a pair only within one sentence, and scores the pairs field by field
as above. It reports claim and partial-credit precision, recall and F1, core-exact F1, nuance
retention, and `cross_sentence_pairs`: how many pairs in the standard alignment come from
different sentences. Two sentences count as the same when at least 70% of the shorter one's
words appear in the other (`SAME_SENTENCE`, override with `CAMO_SAME_SENTENCE`), after an
abbreviated binomial ("A. petiolata") is expanded to the genus the document spells out.
Reference sentences need this tolerance because Tim's gold sentences are lightly edited. The
threshold was set by looking at Murphy and the silver papers; 0.6 and 0.8 change the scores by
0.03 or less. The standard numbers are unchanged by this block.

**Compatibility levels.** `compat_loose`, `compat_standard` and `compat_strict` follow the
definitions of the BirdOfPray scorer, so our numbers can be set beside theirs. For an exact
cross-check, `tools/birdofpray_score.py` runs their own scorer (vendored, MIT) on our output.

## 2. Nuance retention (RQ2, RQ3)

Fields are grouped into the four kinds of nuance from our problem statement, plus the arrow:

* **confidence:** causal language, significance
* **mechanism:** mediation
* **context:** dose, dose level, comparator, conditions, time, scope
* **evidence:** evidence type, analysis method, philosophical accounts
* **core:** directions, predicate, null result

Retention is the share of reference values kept, on found claims. Comparing the `generic`
baseline with designs A and B answers RQ3: does a causal schema keep more nuance than
generic extraction?

## 3. Deterministic checks (no reference needed)

`check` runs on every output file:

* **schema:** every finding graph passes `linkml` validation against CAMO 0.10.0, closed world;
* **spans:** every source span equals the paper text at its character offsets;
* **IDs:** ontology-looking terms use known prefixes; taxon IDs are in the NCBITaxon table;
* **consistency:** `no_relationship` if and only if `negated`; associational claims use
  associational predicates; mediator IDs point at nodes; no self-loops or duplicates;
* **lint:** the sentence's wording disagrees with the annotation: a hedge word ("may",
  "suggests", "appears", "recommend") but `direct_causal`, a null-result phrase but no
  negation, or a negation with no null-result phrase. The cue lists come from the corpus scan
  behind the poster (`poster/analysis/corpus_scan.py`). Lint flags are prompts to look, not
  verdicts.

## 4. LLM judge with a measured error rate

The judge (DeepSeek-V4-Flash) reads the source sentence and a plain rendering of one edge and
answers: is it supported, are cause and effect the right way round, are the directions right,
does the stated strength match the wording, is it correctly marked as a null result.

Two guards against judge bias and circular validation (an LLM grading an LLM):

1. **A different model family.** The extractor is Qwen. Judges favour output from their own
   family (Zheng et al. 2023).
2. **Calibration against planted errors.** `calibrate-judge` shows the judge every gold edge
   (it should accept them) and copies of each with one known error planted: flipped
   direction, flipped null result, hedge removed, cause and effect swapped, wrong effect. The
   result is the judge's sensitivity and its catch rate per error type. When the judge then
   scores a prediction set, its accept rate is corrected for its own error rate
   (Rogan-Gladen: `(accepted + specificity - 1) / (sensitivity + specificity - 1)`).

A judge that misses an error type (say, dropped hedges) is reported as blind to it, and its
verdicts are not trusted for that type.

## Stability

`stability --runs X Y` scores run Y against run X as if X were the reference. Use a new
`--tag` on `extract` to draw fresh model samples instead of cached answers. BirdOfPray
reported run-to-run noise of about +/-0.04 F1 on Murphy, which sets how big a difference
between designs needs to be before it means anything.

## Reproducibility

The same files give the same score file on every run, whatever Python's hash seed (a test
checks this). Scoring calls Brine only for embeddings of phrases it has not seen. With
`CAMO_OFFLINE=1` it uses the cache alone and stops with an error on a miss.

## Limits

* One gold paper. Differences of a few points between designs are within run-to-run noise.
* The standard alignment leans on entities (90%) over the sentence (10%). When most claims in
  a paper link the same entities, as in Murphy, a claim can pair with a gold claim from another
  sentence (16 of 59 pairs for Qwen design A p3, 24 of 70 for design B). Standard claim recall
  is optimistic for that reason; read it beside the `same_sentence` block (docs/RESULTS.md,
  section 3b). That block has its own limit: it cannot judge claims on sentences the reference
  left out, and the reference is lossy by design.
* Silver references were drafted by a model, so they may share a model's blind spots.
* Node similarity uses an embedding model; its rescaling (0.55 to 0.85 cosine) was set by hand
  before any scoring and has not been tuned or validated against data.
* Field credit only checks fields the reference filled. A prediction can add wrong detail
  without losing credit; `added_not_in_reference`, the lint and the judge are there to catch it.
