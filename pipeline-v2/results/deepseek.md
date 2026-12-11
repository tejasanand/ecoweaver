Design: deepseek
================

DeepSeek-V4-Flash-0731 for every stage (stage 1 from an earlier DeepSeek run, reused),
extract and details one sentence per request. Model comparison; labels every claim
this_study.

Runs: results/runs/deepseek/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 20 of 25 reference sentences yes; details stage: yes
  ecolink edge scorer (same sentence, word matching):
    recall    28/72 = 0.39
    precision 28/33 = 0.85   (run edges on reference sentences only)
    change agrees 24/27, negation agrees 28/28
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 56/72 = 0.78  P 56/110 = 0.51  F1 0.61   partial-credit F1 0.38
    same-sentence            R 34/72 = 0.47  P 34/37 = 0.92  F1 0.62   partial-credit F1 0.47
  ecoweaver scorer, words only:
    standard (any sentence)  R 35/72 = 0.49  P 35/110 = 0.32  F1 0.39   partial-credit F1 0.25
    same-sentence            R 21/72 = 0.29  P 21/37 = 0.57  F1 0.39   partial-credit F1 0.29
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 110 run edges):
      loose     R 48/72 = 0.67  P 48/110 = 0.44  F1 0.53
      standard  R 27/72 = 0.38  P 27/110 = 0.25  F1 0.30
      strict    R 26/72 = 0.36  P 26/110 = 0.24  F1 0.29
    collapse (64 reference / 108 run edges):
      loose     R 46/64 = 0.72  P 46/108 = 0.43  F1 0.53
      standard  R 27/64 = 0.42  P 27/108 = 0.25  F1 0.31
      strict    R 26/64 = 0.41  P 26/108 = 0.24  F1 0.30
