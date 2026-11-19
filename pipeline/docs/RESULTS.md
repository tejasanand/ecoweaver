# Results, 18 November 2026

All numbers come from `python -m camo_pipeline score / check / judge / stability`. The full
tables are in [../reports/comparison.md](../reports/comparison.md). Prompt version p1 unless
stated. Endpoint: Brine (SHARCNET), shared, so speed varied from about 5 to 90 tokens per
second during the day.

## Contamination: read this before the numbers

No gold or silver annotation was given to the model, and nothing was fine-tuned. But these
are development numbers, not a clean test, for three reasons:

1. **Prompt p1 quoted the gold paper.** Its dose instruction used "9 and 11 ramets/m2" and "as
   little as 5 ramets/m2", both from Murphy (2005). Every p1 run below saw them. Found on
   18 November; p3 (now the default) replaces them with invented examples. **Measured effect:
   negligible.** Qwen design A with the clean p3 scores 0.85 claim F1 and 0.53 partial-credit
   F1 on Murphy, against 0.85 and 0.54 with p1.
2. **Prompt p2's new rule used a silver example** ("frost ring frequency in white spruce", from
   3KPITIV3), so p2's gain on that paper is partly leakage.
3. **Design choices were made while looking at these scores.** Optional nuance fields, design H,
   the judge rubric, the scorer's taxon fix and prompt p2 all followed Murphy or silver results.
   With one gold paper there is no held-out set, so every number here is optimistic in the same
   way BirdOfPray's development numbers were (their prompt's examples were drawn from Murphy).

The clean test: freeze the pipeline (prompt p3), then score it on papers annotated afterwards
that nobody has looked at while building it.

## 1. On the human gold paper (Murphy 2005, 72 edges)

| design | model | edges | claim F1 | partial-credit F1 | core-exact F1 | BirdOfPray scorer, standard F1 | confidence | mechanism | context | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| generic baseline | Qwen | 39 | 0.52 | 0.21 | 0.04 | 0.14 | 0.38 | 0.00 | 0.00 | 0.03 |
| A schema-guided | Qwen | 66 | 0.85 | 0.54 | 0.28 | **0.45** | 0.57 | 0.12 | 0.38 | **0.48** |
| B staged | Qwen | 75 | **0.95** | 0.54 | **0.33** | 0.41 | 0.54 | 0.08 | 0.25 | 0.39 |
| H (A + nuance pass) | Qwen | 66 | 0.85 | **0.55** | 0.28 | **0.45** | 0.61 | 0.15 | 0.48 | 0.41 |
| A schema-guided | DeepSeek | 65 | 0.73 | 0.49 | 0.20 | 0.34 | 0.60 | 0.23 | 0.60 | 0.48 |
| B staged | DeepSeek | 41 | 0.67 | 0.44 | 0.21 | 0.35 | 0.60 | 0.34 | **0.72** | 0.36 |
| H (A + nuance pass) | DeepSeek | 65 | 0.73 | 0.50 | 0.20 | 0.34 | **0.65** | **0.51** | 0.64 | 0.41 |

Nuance columns: the share of the gold annotation's values kept, on claims that were found.
Every output passes LinkML validation (100% of findings) and every source span matches the
paper at its character offsets (100%).

## 2. On the silver papers (7 papers, 487 edges, machine-made references)

| design | model | edges | claim F1 | partial-credit F1 | confidence | mechanism | context | evidence |
|---|---|---|---|---|---|---|---|---|
| generic baseline | DeepSeek | 362 | 0.36 | 0.14 | 0.34 | 0.00 | 0.00 | 0.02 |
| A schema-guided | DeepSeek | 540 | 0.56 | 0.30 | 0.50 | 0.20 | 0.41 | 0.24 |
| H (A + nuance pass) | DeepSeek | 540 | 0.56 | 0.30 | 0.51 | 0.24 | 0.41 | 0.22 |

**The H row is incomplete.** 147 of its 416 nuance calls (35%) failed while the DeepSeek
endpoint was down, so a third of the sentences never got the nuance pass. The run record
(`runs/H_silver_ds/run.json`, `dropped`) shows this; earlier code dropped failed calls
silently, which is why the counter was added. Do not read "H equals A on silver" from it.

## What this answers

**RQ1, how to score a nested claim.** All-or-nothing scoring is useless here: every design
scores 0.00 when every field must be right, so it cannot tell a good design from a bad one.
Field-level partial credit separates them (0.21 generic vs 0.55 best), and "core-exact" (the
arrow, both directions, null flag and hedge all exactly right) is a useful middle ground.

**RQ2, which nuance is lost most.** For every design: **mechanism** is lost most (gold has
21 to 25 mediated edges; the best run kept half), then **context** (comparators, conditions,
doses). Confidence (hedging) is kept 54 to 65% of the time. Mechanisms are also the least
stable field: two runs of the same design agree on only half of them.

**RQ3, does a causal schema keep more nuance than generic extraction.** Yes, by a wide
margin. On gold, partial-credit F1 is 0.21 for the generic baseline and 0.54 to 0.55 for the
schema designs. The generic baseline keeps no mechanisms, no context and none of the 15 null
results. 54% of its edges come from sentences with a hedge word yet are marked as direct causes
(lint), against 5 to 8% for the schema designs. The same gap holds on silver (0.14 vs 0.30).

**RQ4, generalisation.** Scores on the seven silver papers are lower than on Murphy (claim F1
0.56 vs 0.73 for the same design and model). Part of that is a convention gap rather than an
error: the silver annotations treat a measured property as belonging to a species ("frost ring
frequency" of *Picea glauca*), while the model often made the phenomenon the entity ("frost
rings"). The scorer now also compares whole node names when only one side is grounded to a
taxon, and prompt p2 states the rule (section 3).

## 3. Prompt p2: one rule, measured

p2 adds one rule to the prompt: when a property belongs to a species, the species is the
entity and the property is the attribute.

| run (Qwen, design A) | Murphy claim F1 | Murphy partial-credit F1 | 3KPITIV3 claim F1 |
|---|---|---|---|
| p1 | **0.86** | **0.54** | 0.10 (DeepSeek run) |
| p2 | 0.82 | 0.51 | **0.35** |

p2 fixed the paper it was written for, but cost 0.03 to 0.04 on the gold paper, which is at
the edge of run-to-run noise. The 3KPITIV3 comparison mixes models, so it is not clean. **p1
stays the default** (`CAMO_PROMPT=p2` to opt in) until p2 is run on all seven silver papers
with the same model.

## 3b. Claude as the annotator (clean room)

Eight fresh Claude instances (Opus 5.5, one per paper) annotated the gold and silver papers.
None had seen any reference annotation. Each got one self-contained input file
(`tools/external_annotator.py prepare`): the same rules, worked example, species list and
numbered sentences design A gets, with the clean prompt p3. Their answers went through the same
builder and scorer (`tools/external_annotator.py ingest`). All 815 claims were usable and
every finding is schema-valid.

| annotator | reference | claims | precision | recall | claim F1 | partial-credit F1 | null recall | confidence | mechanism | context | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen, design A (p1) | gold | 66 | **0.89** | 0.82 | 0.85 | 0.54 | 0.47 | 0.57 | 0.12 | 0.38 | **0.48** |
| Qwen, design B (p1) | gold | 75 | **0.93** | 0.97 | **0.95** | 0.54 | 0.53 | 0.54 | 0.08 | 0.25 | 0.39 |
| Qwen, design H (p1) | gold | 66 | 0.89 | 0.82 | 0.85 | **0.55** | 0.47 | **0.61** | 0.15 | 0.48 | 0.41 |
| Qwen, design A (p3, same prompt as Claude) | gold | 66 | 0.89 | 0.82 | 0.85 | 0.53 | 0.47 | 0.56 | 0.12 | 0.39 | 0.47 |
| **Claude (p3)** | gold | 104 | 0.69 | **1.00** | 0.82 | 0.53 | **0.60** | 0.59 | **0.21** | **0.55** | 0.44 |
| DeepSeek, design A (p1) | silver | 540 | 0.53 | 0.59 | 0.56 | 0.30 | 0.06 | 0.50 | 0.20 | 0.41 | 0.24 |
| Qwen, design A (p3) | silver | 561 | 0.53 | 0.61 | 0.56 | 0.34 | 0.14 | 0.54 | 0.21 | 0.40 | 0.47 |
| Claude (p3) | silver | 809 | 0.52 | **0.86** | **0.65** | **0.45** | **0.43** | **0.64** | **0.56** | **0.51** | **0.55** |

**On the gold paper the headline score ties, for different reasons** (partial-credit F1 0.53
vs 0.54 to 0.55). Claude earned more credit (47 of a possible 72, against 37 for Qwen p3) but
wrote 104 claims where Tim wrote 72. 30 of its 32 unmatched claims come from sentences Tim did
not annotate (28 of its off-gold claims are in the discussion), and each one counts against
precision. F1 trades the higher recall against the lower precision and lands on a tie. Claude
also kept more null results, mechanisms and context.

**Scored sentence by sentence, Claude leads.** The standard alignment pairs claims by their
entities (90% of the pair score) and gives the sentence 10%. In Murphy almost every claim links
the same two species, so a claim can pair with a gold claim from another sentence. `score` also
reports a `same_sentence` block (docs/EVALUATION.md, part 1): it scores only predictions on
sentences the reference annotated, and pairs a claim only with reference claims from its own
sentence.

| annotator | reference | edges on reference sentences | standard pairs from another sentence | claim precision | claim recall | claim F1 | partial-credit F1 |
|---|---|---|---|---|---|---|---|
| Qwen, design A (p1) | gold | 48 of 66 | 17 of 59 | **0.96** | 0.64 | 0.77 | 0.53 |
| Qwen, design B (p1) | gold | 58 of 75 | 24 of 70 | 0.84 | 0.68 | 0.75 | 0.49 |
| Qwen, design H (p1) | gold | 48 of 66 | 17 of 59 | **0.96** | 0.64 | 0.77 | 0.54 |
| Qwen, design A (p3) | gold | 48 of 66 | 16 of 59 | **0.96** | 0.64 | 0.77 | 0.53 |
| **Claude (p3)** | gold | 59 of 104 | 20 of 72 | 0.93 | **0.76** | **0.84** | **0.62** |
| DeepSeek, design A (p1) | silver | 331 of 540 | 130 of 286 | 0.54 | 0.37 | 0.44 | 0.27 |
| Qwen, design A (p3) | silver | 366 of 561 | 117 of 296 | 0.55 | 0.41 | 0.47 | 0.31 |
| Claude (p3) | silver | 521 of 809 | 90 of 421 | **0.67** | **0.71** | **0.69** | **0.51** |

* **Gold.** At about the same precision, Claude finds more of Tim's claims (recall 0.76 against
  0.64 for Qwen A p3) and keeps more of their nuance (mechanism 0.30 against 0.15, context 0.67
  against 0.47). "Recall 1.00" in the standard view overstated Claude.
* **Design B.** 24 of its 70 standard pairs came from another sentence. Its same-sentence claim
  F1 (0.75) is level with A and H, so most of its lead in finding claims (0.95) was loose
  matching.
* **Silver.** The gap widens: 40% of Qwen's standard pairs came from another sentence, against
  21% of Claude's. Per paper (same-sentence partial-credit F1, differences under 0.03 counted
  as ties), Claude scores higher on six papers and ties the seventh. The silver caveat below
  applies with more force here.
* **Threshold.** Two sentences count as the same at 0.7 token containment, after expanding
  abbreviated binomials (*A. petiolata*) to the genus the document spells out. 0.7 was set by
  looking at these papers. At 0.6 or 0.8, partial-credit F1 for Qwen A p3 and Claude moves by
  0.02 or less and claim F1 by 0.03 or less.

Whether Claude's extra discussion claims are errors is a convention to settle with Tim.

**Read the silver row with care.** The silver references were drafted by Claude (Opus 5.5)
before the BirdOfPray team cleaned them, so Claude shares their annotation habits. Its lead
there is partly self-agreement, not accuracy. Per paper, Claude beat DeepSeek on four silver
papers and lost on three.

Other differences in the comparison:

* **Prompt.** The same-prompt rows (p3) are the fair comparison. On gold they tie on standard
  partial credit (0.53 each); Qwen is more precise there and scores higher on BirdOfPray's
  scorer (0.51 vs 0.43). Scored sentence by sentence, Claude leads (0.62 vs 0.53). On silver,
  by claim F1 Claude is ahead on four papers, Qwen on two, one tied; by same-sentence partial
  credit Claude is ahead on six, one tied (differences under 0.03 count as ties).
* **Input shape.** Claude saw the whole paper at once with the abstract and methods as
  background. Qwen design A sees about a dozen sentences per call with a one-line study card.
* **Cost.** Each Claude annotator used about 105k to 125k tokens per paper (reading, reasoning
  and writing), and Claude is not on Brine. Qwen design A used about 42k per paper.

## 4. The judge, calibrated

| rubric | accepts correct gold edges | rejects planted errors | flipped direction | flipped null | dropped hedge | swapped roles | wrong effect |
|---|---|---|---|---|---|---|---|
| v1 (default) | 0.60 | **0.88** | 0.67 | 0.96 | **0.86** | 0.97 | 0.88 |
| v2 (adds "reading notes") | 0.76 | 0.57 | 0.59 | 0.67 | 0.29 | 0.49 | 0.65 |

Adding three friendly sentences to the judge's instructions made it accept more correct
edges but miss 71% of dropped hedges. A judge's wording changes what it can see, so a judge
must be calibrated before its verdicts are used. v1 is the default.

On design A (Qwen) the v1 judge accepted 41% of edges. Corrected for its own error rate, that
estimates precision at **0.61**, close to the gold-based partial-credit precision (0.56). That
agreement is what makes the judge useful on the 307 papers with no gold.

## 5. Stability and cost

* Two runs of design A (DeepSeek) agree on 94% of claims (89% with partial credit) and score
  within 0.01 F1 of each other against gold. Differences between designs smaller than about
  0.03 should not be read as real.
* Tokens per paper (Murphy, Qwen): generic about 14k in / 8k out; A about 26k / 16k; B about
  81k / 20k; H about 94k / 24k. JSON answers are verbose. BirdOfPray's one-line-per-claim format used about 9k / 2k, so
  output tokens (and energy) are a real cost of our approach.

## Recommendation

1. **Use Qwen3.8-27B** (EcoWeaver's chosen model) for extraction and **DeepSeek as the judge**.
   On Murphy, Qwen finds 12 to 28 points more claims than DeepSeek.
2. **Next design: B's claim finding with H's nuance pass.** B finds the most claims, though
   its lead shrinks when a claim must come from the same sentence (recall 0.68 against A's
   0.64, section 3b); H keeps the most hedges and context. Both already exist in `extract.py`.
3. **Grow the gold set before tuning further.** With one gold paper, most design differences
   are within a few points. Two annotators on five more papers would give both more gold and an
   agreement ceiling.
4. **Keep the scorer fixed between sessions.** Every number above comes from the same command,
   so the next session's changes can be compared with these.
