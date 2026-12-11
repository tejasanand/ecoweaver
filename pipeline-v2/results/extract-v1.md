Design: extract-v1
==================

Qwen3.8-27B. Extract prompt v1 (before the amount/condition/compared_to fields).
Snapshot taken before the v2 change (2026-12-09); prompt in scratch/llm_extract_v1.py.

Runs: results/runs/extract-v1/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    43/72 = 0.60
    precision 43/47 = 0.92   (run edges on reference sentences only)
    change agrees 36/42, negation agrees 42/43
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 59/72 = 0.82  P 59/91 = 0.65  F1 0.72   partial-credit F1 0.33
    same-sentence            R 46/72 = 0.64  P 46/50 = 0.92  F1 0.75   partial-credit F1 0.39
  ecoweaver scorer, words only:
    standard (any sentence)  R 42/72 = 0.58  P 42/91 = 0.46  F1 0.52   partial-credit F1 0.22
    same-sentence            R 31/72 = 0.43  P 31/50 = 0.62  F1 0.51   partial-credit F1 0.27
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 91 run edges):
      loose     R 54/72 = 0.75  P 54/91 = 0.59  F1 0.66
      standard  R 34/72 = 0.47  P 34/91 = 0.37  F1 0.42
      strict    R 31/72 = 0.43  P 31/91 = 0.34  F1 0.38
    collapse (64 reference / 91 run edges):
      loose     R 54/64 = 0.84  P 54/91 = 0.59  F1 0.70
      standard  R 33/64 = 0.52  P 33/91 = 0.36  F1 0.43
      strict    R 30/64 = 0.47  P 30/91 = 0.33  F1 0.39

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    71/105 = 0.68
    precision 71/87 = 0.82   (run edges on reference sentences only)
    change agrees 37/51, negation agrees 71/71
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 59/105 = 0.56  P 59/99 = 0.60  F1 0.58   partial-credit F1 0.27
    same-sentence            R 47/105 = 0.45  P 47/83 = 0.57  F1 0.50   partial-credit F1 0.25
  ecoweaver scorer, words only:
    standard (any sentence)  R 21/105 = 0.20  P 21/99 = 0.21  F1 0.21   partial-credit F1 0.10
    same-sentence            R 19/105 = 0.18  P 19/83 = 0.23  F1 0.20   partial-credit F1 0.10
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (105 reference / 99 run edges):
      loose     R 21/105 = 0.20  P 21/99 = 0.21  F1 0.21
      standard  R 17/105 = 0.16  P 17/99 = 0.17  F1 0.17
      strict    R 16/105 = 0.15  P 16/99 = 0.16  F1 0.16
    collapse (83 reference / 97 run edges):
      loose     R 21/83 = 0.25  P 21/97 = 0.22  F1 0.23
      standard  R 17/83 = 0.20  P 17/97 = 0.18  F1 0.19
      strict    R 16/83 = 0.19  P 16/97 = 0.16  F1 0.18
