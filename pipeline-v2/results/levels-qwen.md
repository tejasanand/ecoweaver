Design: levels-qwen
===================

Qwen3.8-27B. attribute-rule + dose splitting by levels: the model gives each claim once with
`levels` (every way the sentence lists the cause's levels); code (llm.split_levels) splits on
the shortest list, and a lone list of numbers does not split. See notes/OPEN_ISSUES.md 1.
Shaped on Murphy gold (f21, f22). Prompt + code copy: scratch/llm_levels_qwen_run.py.
Stage 1 reused from attribute-rule. Compare with attribute-rule.

Runs: results/runs/levels-qwen/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    47/72 = 0.65
    precision 47/53 = 0.89   (run edges on reference sentences only)
    change agrees 36/46, negation agrees 46/47
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 69/72 = 0.96  P 69/95 = 0.73  F1 0.83   partial-credit F1 0.41
    same-sentence            R 48/72 = 0.67  P 48/56 = 0.86  F1 0.75   partial-credit F1 0.40
  ecoweaver scorer, words only:
    standard (any sentence)  R 63/72 = 0.88  P 63/95 = 0.66  F1 0.75   partial-credit F1 0.37
    same-sentence            R 47/72 = 0.65  P 47/56 = 0.84  F1 0.73   partial-credit F1 0.39
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 95 run edges):
      loose     R 64/72 = 0.89  P 64/95 = 0.67  F1 0.77
      standard  R 30/72 = 0.42  P 30/95 = 0.32  F1 0.36
      strict    R 27/72 = 0.38  P 27/95 = 0.28  F1 0.32
    collapse (64 reference / 84 run edges):
      loose     R 54/64 = 0.84  P 54/84 = 0.64  F1 0.73
      standard  R 26/64 = 0.41  P 26/84 = 0.31  F1 0.35
      strict    R 23/64 = 0.36  P 23/84 = 0.27  F1 0.31

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    65/105 = 0.62
    precision 65/84 = 0.77   (run edges on reference sentences only)
    change agrees 34/45, negation agrees 65/65
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 57/105 = 0.54  P 57/96 = 0.59  F1 0.57   partial-credit F1 0.27
    same-sentence            R 48/105 = 0.46  P 48/80 = 0.60  F1 0.52   partial-credit F1 0.27
  ecoweaver scorer, words only:
    standard (any sentence)  R 21/105 = 0.20  P 21/96 = 0.22  F1 0.21   partial-credit F1 0.10
    same-sentence            R 19/105 = 0.18  P 19/80 = 0.24  F1 0.20   partial-credit F1 0.10
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (105 reference / 96 run edges):
      loose     R 21/105 = 0.20  P 21/96 = 0.22  F1 0.21
      standard  R 21/105 = 0.20  P 21/96 = 0.22  F1 0.21
      strict    R 17/105 = 0.16  P 17/96 = 0.18  F1 0.17
    collapse (83 reference / 91 run edges):
      loose     R 21/83 = 0.25  P 21/91 = 0.23  F1 0.24
      standard  R 21/83 = 0.25  P 21/91 = 0.23  F1 0.24
      strict    R 17/83 = 0.20  P 17/91 = 0.19  F1 0.20

4CB9X9XE  (ecoweaver silver (machine-made, claim-reviewed); reference annotations/silver/4CB9X9XE.yaml)
  stage 1: 27 of 34 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    22/48 = 0.46
    precision 22/34 = 0.65   (run edges on reference sentences only)
    change agrees 12/20, negation agrees 20/22
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 30/48 = 0.62  P 30/51 = 0.59  F1 0.61   partial-credit F1 0.31
    same-sentence            R 21/48 = 0.44  P 21/32 = 0.66  F1 0.53   partial-credit F1 0.28
  ecoweaver scorer, words only:
    standard (any sentence)  R 2/48 = 0.04  P 2/51 = 0.04  F1 0.04   partial-credit F1 0.01
    same-sentence            R 2/48 = 0.04  P 2/32 = 0.06  F1 0.05   partial-credit F1 0.02
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (48 reference / 51 run edges):
      loose     R 6/48 = 0.12  P 6/51 = 0.12  F1 0.12
      standard  R 3/48 = 0.06  P 3/51 = 0.06  F1 0.06
      strict    R 3/48 = 0.06  P 3/51 = 0.06  F1 0.06
    collapse (41 reference / 51 run edges):
      loose     R 6/41 = 0.15  P 6/51 = 0.12  F1 0.13
      standard  R 3/41 = 0.07  P 3/51 = 0.06  F1 0.07
      strict    R 3/41 = 0.07  P 3/51 = 0.06  F1 0.07

3KPITIV3  (ecoweaver silver (machine-made, claim-reviewed); reference annotations/silver/3KPITIV3.yaml)
  stage 1: 24 of 27 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    20/45 = 0.44
    precision 20/49 = 0.41   (run edges on reference sentences only)
    change agrees 5/18, negation agrees 20/20
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 11/45 = 0.24  P 11/81 = 0.14  F1 0.17   partial-credit F1 0.06
    same-sentence            R 7/45 = 0.16  P 7/48 = 0.15  F1 0.15   partial-credit F1 0.06
  ecoweaver scorer, words only:
    standard (any sentence)  R 0/45 = 0.00  P 0/81 = 0.00  F1 0.00   partial-credit F1 0.00
    same-sentence            R 0/45 = 0.00  P 0/48 = 0.00  F1 0.00   partial-credit F1 0.00
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (45 reference / 81 run edges):
      loose     R 5/45 = 0.11  P 5/81 = 0.06  F1 0.08
      standard  R 1/45 = 0.02  P 1/81 = 0.01  F1 0.02
      strict    R 0/45 = 0.00  P 0/81 = 0.00  F1 0.00
    collapse (45 reference / 80 run edges):
      loose     R 5/45 = 0.11  P 5/80 = 0.06  F1 0.08
      standard  R 1/45 = 0.02  P 1/80 = 0.01  F1 0.02
      strict    R 0/45 = 0.00  P 0/80 = 0.00  F1 0.00
