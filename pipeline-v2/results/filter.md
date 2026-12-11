Design: filter
==============

Baseline run plus the stage-2 filter (basic committed filter prompt), only the
filter re-run. Filter is parked (off by default).

Runs: results/runs/filter/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: yes
  ecolink edge scorer (same sentence, word matching):
    recall    41/72 = 0.57
    precision 41/43 = 0.95   (run edges on reference sentences only)
    change agrees 36/40, negation agrees 41/41
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 53/72 = 0.74  P 53/66 = 0.80  F1 0.77   partial-credit F1 0.52
    same-sentence            R 45/72 = 0.62  P 45/47 = 0.96  F1 0.76   partial-credit F1 0.57
  ecoweaver scorer, words only:
    standard (any sentence)  R 52/72 = 0.72  P 52/66 = 0.79  F1 0.75   partial-credit F1 0.51
    same-sentence            R 44/72 = 0.61  P 44/47 = 0.94  F1 0.74   partial-credit F1 0.55
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 66 run edges):
      loose     R 53/72 = 0.74  P 53/66 = 0.80  F1 0.77
      standard  R 27/72 = 0.38  P 27/66 = 0.41  F1 0.39
      strict    R 24/72 = 0.33  P 24/66 = 0.36  F1 0.35
    collapse (64 reference / 62 run edges):
      loose     R 49/64 = 0.77  P 49/62 = 0.79  F1 0.78
      standard  R 24/64 = 0.38  P 24/62 = 0.39  F1 0.38
      strict    R 21/64 = 0.33  P 21/62 = 0.34  F1 0.33
