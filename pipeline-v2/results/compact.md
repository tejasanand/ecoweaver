Design: compact
===============

Qwen3.8-27B. Baseline with compact extract replies (optional JSON keys left out,
one-line JSON). Tried for speed; no clear speedup, extract went back to v2.

Runs: results/runs/compact/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    43/72 = 0.60
    precision 43/45 = 0.96   (run edges on reference sentences only)
    change agrees 35/42, negation agrees 43/43
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 61/72 = 0.85  P 61/103 = 0.59  F1 0.70   partial-credit F1 0.34
    same-sentence            R 45/72 = 0.62  P 45/48 = 0.94  F1 0.75   partial-credit F1 0.40
  ecoweaver scorer, words only:
    standard (any sentence)  R 56/72 = 0.78  P 56/103 = 0.54  F1 0.64   partial-credit F1 0.32
    same-sentence            R 44/72 = 0.61  P 44/48 = 0.92  F1 0.73   partial-credit F1 0.40
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 103 run edges):
      loose     R 57/72 = 0.79  P 57/103 = 0.55  F1 0.65
      standard  R 32/72 = 0.44  P 32/103 = 0.31  F1 0.37
      strict    R 27/72 = 0.38  P 27/103 = 0.26  F1 0.31
    collapse (64 reference / 100 run edges):
      loose     R 54/64 = 0.84  P 54/100 = 0.54  F1 0.66
      standard  R 30/64 = 0.47  P 30/100 = 0.30  F1 0.37
      strict    R 25/64 = 0.39  P 25/100 = 0.25  F1 0.30
