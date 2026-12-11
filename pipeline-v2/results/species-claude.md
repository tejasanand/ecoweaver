Design: species-claude
======================

Claude subagents (as levels-claude) on the levels prompt plus the species list: a species
stage now runs before stage 1 and the extract prompt starts with the paper's species (full
name + abbreviation, "write its full name as listed"). Prompt: results/prompts/
llm_species_legend.py; system prompt and batches identical to levels-claude, only the species
block added. Stage 1 reused. Compare with levels-claude. Requests/replies:
scratch/claude_extract_species/.

Runs: results/runs/species-claude/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    55/72 = 0.76
    precision 55/64 = 0.86   (run edges on reference sentences only)
    change agrees 38/47, negation agrees 53/55
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 69/72 = 0.96  P 69/110 = 0.63  F1 0.76   partial-credit F1 0.38
    same-sentence            R 61/72 = 0.85  P 61/67 = 0.91  F1 0.88   partial-credit F1 0.47
  ecoweaver scorer, words only:
    standard (any sentence)  R 67/72 = 0.93  P 67/110 = 0.61  F1 0.74   partial-credit F1 0.36
    same-sentence            R 60/72 = 0.83  P 60/67 = 0.90  F1 0.86   partial-credit F1 0.47
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 110 run edges):
      loose     R 66/72 = 0.92  P 66/110 = 0.60  F1 0.73
      standard  R 36/72 = 0.50  P 36/110 = 0.33  F1 0.40
      strict    R 30/72 = 0.42  P 30/110 = 0.27  F1 0.33
    collapse (64 reference / 95 run edges):
      loose     R 58/64 = 0.91  P 58/95 = 0.61  F1 0.73
      standard  R 29/64 = 0.45  P 29/95 = 0.31  F1 0.36
      strict    R 25/64 = 0.39  P 25/95 = 0.26  F1 0.31

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    73/105 = 0.69
    precision 73/94 = 0.78   (run edges on reference sentences only)
    change agrees 31/41, negation agrees 73/73
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 54/105 = 0.51  P 54/103 = 0.52  F1 0.52   partial-credit F1 0.28
    same-sentence            R 46/105 = 0.44  P 46/90 = 0.51  F1 0.47   partial-credit F1 0.27
  ecoweaver scorer, words only:
    standard (any sentence)  R 19/105 = 0.18  P 19/103 = 0.18  F1 0.18   partial-credit F1 0.10
    same-sentence            R 18/105 = 0.17  P 18/90 = 0.20  F1 0.18   partial-credit F1 0.10
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (105 reference / 103 run edges):
      loose     R 19/105 = 0.18  P 19/103 = 0.18  F1 0.18
      standard  R 17/105 = 0.16  P 17/103 = 0.17  F1 0.16
      strict    R 14/105 = 0.13  P 14/103 = 0.14  F1 0.13
    collapse (83 reference / 102 run edges):
      loose     R 18/83 = 0.22  P 18/102 = 0.18  F1 0.19
      standard  R 16/83 = 0.19  P 16/102 = 0.16  F1 0.17
      strict    R 14/83 = 0.17  P 14/102 = 0.14  F1 0.15

4CB9X9XE  (ecoweaver silver (machine-made, claim-reviewed); reference annotations/silver/4CB9X9XE.yaml)
  stage 1: 27 of 34 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    28/48 = 0.58
    precision 28/39 = 0.72   (run edges on reference sentences only)
    change agrees 18/27, negation agrees 28/28
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 33/48 = 0.69  P 33/52 = 0.64  F1 0.66   partial-credit F1 0.35
    same-sentence            R 25/48 = 0.52  P 25/38 = 0.66  F1 0.58   partial-credit F1 0.34
  ecoweaver scorer, words only:
    standard (any sentence)  R 2/48 = 0.04  P 2/52 = 0.04  F1 0.04   partial-credit F1 0.02
    same-sentence            R 2/48 = 0.04  P 2/38 = 0.05  F1 0.05   partial-credit F1 0.02
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (48 reference / 52 run edges):
      loose     R 2/48 = 0.04  P 2/52 = 0.04  F1 0.04
      standard  R 2/48 = 0.04  P 2/52 = 0.04  F1 0.04
      strict    R 2/48 = 0.04  P 2/52 = 0.04  F1 0.04
    collapse (41 reference / 52 run edges):
      loose     R 2/41 = 0.05  P 2/52 = 0.04  F1 0.04
      standard  R 2/41 = 0.05  P 2/52 = 0.04  F1 0.04
      strict    R 2/41 = 0.05  P 2/52 = 0.04  F1 0.04
