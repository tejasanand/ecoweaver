Design: list-rule
=================

Qwen3.8-27B. Baseline (v2) + list-splitting rule in the extract prompt (one claim per
listed item). DROPPED: no recall gain, lower precision.

Runs: results/runs/list-rule/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    42/72 = 0.58
    precision 42/49 = 0.86   (run edges on reference sentences only)
    change agrees 33/41, negation agrees 42/42
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 66/72 = 0.92  P 66/93 = 0.71  F1 0.80   partial-credit F1 0.39
    same-sentence            R 46/72 = 0.64  P 46/52 = 0.89  F1 0.74   partial-credit F1 0.40
  ecoweaver scorer, words only:
    standard (any sentence)  R 59/72 = 0.82  P 59/93 = 0.63  F1 0.71   partial-credit F1 0.34
    same-sentence            R 45/72 = 0.62  P 45/52 = 0.86  F1 0.73   partial-credit F1 0.39
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 93 run edges):
      loose     R 60/72 = 0.83  P 60/93 = 0.65  F1 0.73
      standard  R 29/72 = 0.40  P 29/93 = 0.31  F1 0.35
      strict    R 25/72 = 0.35  P 25/93 = 0.27  F1 0.30
    collapse (64 reference / 90 run edges):
      loose     R 54/64 = 0.84  P 54/90 = 0.60  F1 0.70
      standard  R 26/64 = 0.41  P 26/90 = 0.29  F1 0.34
      strict    R 23/64 = 0.36  P 23/90 = 0.26  F1 0.30

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    66/105 = 0.63
    precision 66/84 = 0.79   (run edges on reference sentences only)
    change agrees 35/44, negation agrees 66/66
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 45/105 = 0.43  P 45/92 = 0.49  F1 0.46   partial-credit F1 0.21
    same-sentence            R 34/105 = 0.32  P 34/80 = 0.42  F1 0.37   partial-credit F1 0.19
  ecoweaver scorer, words only:
    standard (any sentence)  R 20/105 = 0.19  P 20/92 = 0.22  F1 0.20   partial-credit F1 0.10
    same-sentence            R 19/105 = 0.18  P 19/80 = 0.24  F1 0.20   partial-credit F1 0.11
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (105 reference / 92 run edges):
      loose     R 21/105 = 0.20  P 21/92 = 0.23  F1 0.21
      standard  R 14/105 = 0.13  P 14/92 = 0.15  F1 0.14
      strict    R 11/105 = 0.10  P 11/92 = 0.12  F1 0.11
    collapse (83 reference / 90 run edges):
      loose     R 21/83 = 0.25  P 21/90 = 0.23  F1 0.24
      standard  R 14/83 = 0.17  P 14/90 = 0.16  F1 0.16
      strict    R 11/83 = 0.13  P 11/90 = 0.12  F1 0.13
