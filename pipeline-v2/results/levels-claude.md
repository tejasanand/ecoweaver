Design: levels-claude
=====================

Claude subagents (as claude-extract) on the levels prompt and split code; same stage 1 and
batches. Compare with claude-extract (one Claude run each; Murphy shows ~1-2 edges of
run-to-run variation). Requests/replies: scratch/claude_extract_levels/.

Runs: results/runs/levels-claude/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    54/72 = 0.75
    precision 54/67 = 0.81   (run edges on reference sentences only)
    change agrees 39/47, negation agrees 51/54
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 71/72 = 0.99  P 71/116 = 0.61  F1 0.76   partial-credit F1 0.35
    same-sentence            R 57/72 = 0.79  P 57/69 = 0.83  F1 0.81   partial-credit F1 0.41
  ecoweaver scorer, words only:
    standard (any sentence)  R 68/72 = 0.94  P 68/116 = 0.59  F1 0.72   partial-credit F1 0.34
    same-sentence            R 50/72 = 0.69  P 50/69 = 0.72  F1 0.71   partial-credit F1 0.36
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 116 run edges):
      loose     R 67/72 = 0.93  P 67/116 = 0.58  F1 0.71
      standard  R 40/72 = 0.56  P 40/116 = 0.34  F1 0.43
      strict    R 35/72 = 0.49  P 35/116 = 0.30  F1 0.37
    collapse (64 reference / 100 run edges):
      loose     R 59/64 = 0.92  P 59/100 = 0.59  F1 0.72
      standard  R 33/64 = 0.52  P 33/100 = 0.33  F1 0.40
      strict    R 30/64 = 0.47  P 30/100 = 0.30  F1 0.37

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    74/105 = 0.70
    precision 74/96 = 0.77   (run edges on reference sentences only)
    change agrees 31/40, negation agrees 74/74
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 61/105 = 0.58  P 61/107 = 0.57  F1 0.57   partial-credit F1 0.30
    same-sentence            R 49/105 = 0.47  P 49/92 = 0.53  F1 0.50   partial-credit F1 0.27
  ecoweaver scorer, words only:
    standard (any sentence)  R 22/105 = 0.21  P 22/107 = 0.21  F1 0.21   partial-credit F1 0.10
    same-sentence            R 21/105 = 0.20  P 21/92 = 0.23  F1 0.21   partial-credit F1 0.12
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (105 reference / 107 run edges):
      loose     R 22/105 = 0.21  P 22/107 = 0.21  F1 0.21
      standard  R 17/105 = 0.16  P 17/107 = 0.16  F1 0.16
      strict    R 11/105 = 0.10  P 11/107 = 0.10  F1 0.10
    collapse (83 reference / 105 run edges):
      loose     R 21/83 = 0.25  P 21/105 = 0.20  F1 0.22
      standard  R 16/83 = 0.19  P 16/105 = 0.15  F1 0.17
      strict    R 11/83 = 0.13  P 11/105 = 0.10  F1 0.12

4CB9X9XE  (ecoweaver silver (machine-made, claim-reviewed); reference annotations/silver/4CB9X9XE.yaml)
  stage 1: 27 of 34 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    29/48 = 0.60
    precision 29/44 = 0.66   (run edges on reference sentences only)
    change agrees 18/25, negation agrees 29/29
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 38/48 = 0.79  P 38/61 = 0.62  F1 0.70   partial-credit F1 0.34
    same-sentence            R 25/48 = 0.52  P 25/43 = 0.58  F1 0.55   partial-credit F1 0.32
  ecoweaver scorer, words only:
    standard (any sentence)  R 2/48 = 0.04  P 2/61 = 0.03  F1 0.04   partial-credit F1 0.02
    same-sentence            R 2/48 = 0.04  P 2/43 = 0.05  F1 0.04   partial-credit F1 0.02
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (48 reference / 61 run edges):
      loose     R 5/48 = 0.10  P 5/61 = 0.08  F1 0.09
      standard  R 2/48 = 0.04  P 2/61 = 0.03  F1 0.04
      strict    R 2/48 = 0.04  P 2/61 = 0.03  F1 0.04
    collapse (41 reference / 61 run edges):
      loose     R 5/41 = 0.12  P 5/61 = 0.08  F1 0.10
      standard  R 2/41 = 0.05  P 2/61 = 0.03  F1 0.04
      strict    R 2/41 = 0.05  P 2/61 = 0.03  F1 0.04
