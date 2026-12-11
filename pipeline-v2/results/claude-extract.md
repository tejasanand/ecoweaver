Design: claude-extract
======================

Claude (claude-opus-5-5) as the extract model instead of Qwen; everything else identical
to attribute-rule (same prompt text, same stage-1 verdicts reused, same 6-sentence
batches). Each batch was answered by a separate Claude subagent that saw only the system
prompt, the batch and the JSON schema, then replayed through the pipeline
(tools/claude_extract.py; requests/replies in scratch/claude_extract/). Differences from
the Qwen call: Claude may reason before answering (Qwen thinking off), and no constrained
decoding (replies checked against the schema instead). Compare with attribute-rule.

Runs: results/runs/claude-extract/<slug>/ (claims.json + camo.yaml). Regenerate: tools/make_results.py

YKQQZV93  (Murphy 2005, gold (human); reference annotations/gold/YKQQZV93.yaml)
  stage 1: 23 of 25 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    47/72 = 0.65
    precision 47/53 = 0.89   (run edges on reference sentences only)
    change agrees 36/43, negation agrees 44/47
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 70/72 = 0.97  P 70/101 = 0.69  F1 0.81   partial-credit F1 0.36
    same-sentence            R 51/72 = 0.71  P 51/55 = 0.93  F1 0.80   partial-credit F1 0.41
  ecoweaver scorer, words only:
    standard (any sentence)  R 62/72 = 0.86  P 62/101 = 0.61  F1 0.72   partial-credit F1 0.33
    same-sentence            R 50/72 = 0.69  P 50/55 = 0.91  F1 0.79   partial-credit F1 0.41
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (72 reference / 101 run edges):
      loose     R 62/72 = 0.86  P 62/101 = 0.61  F1 0.72
      standard  R 33/72 = 0.46  P 33/101 = 0.33  F1 0.38
      strict    R 31/72 = 0.43  P 31/101 = 0.31  F1 0.36
    collapse (64 reference / 96 run edges):
      loose     R 57/64 = 0.89  P 57/96 = 0.59  F1 0.71
      standard  R 32/64 = 0.50  P 32/96 = 0.33  F1 0.40
      strict    R 30/64 = 0.47  P 30/96 = 0.31  F1 0.38

2F76GVEE  (ecoweaver silver (machine-made, not claim-reviewed); reference annotations/silver/2F76GVEE.yaml)
  stage 1: 49 of 54 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    74/105 = 0.70
    precision 74/96 = 0.77   (run edges on reference sentences only)
    change agrees 33/41, negation agrees 74/74
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 52/105 = 0.49  P 52/103 = 0.51  F1 0.50   partial-credit F1 0.26
    same-sentence            R 45/105 = 0.43  P 45/92 = 0.49  F1 0.46   partial-credit F1 0.25
  ecoweaver scorer, words only:
    standard (any sentence)  R 16/105 = 0.15  P 16/103 = 0.15  F1 0.15   partial-credit F1 0.09
    same-sentence            R 16/105 = 0.15  P 16/92 = 0.17  F1 0.16   partial-credit F1 0.09
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (105 reference / 103 run edges):
      loose     R 17/105 = 0.16  P 17/103 = 0.17  F1 0.16
      standard  R 15/105 = 0.14  P 15/103 = 0.15  F1 0.14
      strict    R 13/105 = 0.12  P 13/103 = 0.13  F1 0.12
    collapse (83 reference / 101 run edges):
      loose     R 16/83 = 0.19  P 16/101 = 0.16  F1 0.17
      standard  R 14/83 = 0.17  P 14/101 = 0.14  F1 0.15
      strict    R 13/83 = 0.16  P 13/101 = 0.13  F1 0.14

4CB9X9XE  (ecoweaver silver (machine-made, claim-reviewed); reference annotations/silver/4CB9X9XE.yaml)
  stage 1: 27 of 34 reference sentences yes; details stage: no (partial credit not comparable)
  ecolink edge scorer (same sentence, word matching):
    recall    26/48 = 0.54
    precision 26/42 = 0.62   (run edges on reference sentences only)
    change agrees 17/23, negation agrees 26/26
  ecoweaver scorer, embeddings:
    standard (any sentence)  R 35/48 = 0.73  P 35/63 = 0.56  F1 0.63   partial-credit F1 0.33
    same-sentence            R 24/48 = 0.50  P 24/41 = 0.58  F1 0.54   partial-credit F1 0.33
  ecoweaver scorer, words only:
    standard (any sentence)  R 4/48 = 0.08  P 4/63 = 0.06  F1 0.07   partial-credit F1 0.04
    same-sentence            R 4/48 = 0.08  P 4/41 = 0.10  F1 0.09   partial-credit F1 0.05
  birdOfPray scorer (document level, any sentence; gated levels):
    raw (48 reference / 63 run edges):
      loose     R 5/48 = 0.10  P 5/63 = 0.08  F1 0.09
      standard  R 3/48 = 0.06  P 3/63 = 0.05  F1 0.05
      strict    R 3/48 = 0.06  P 3/63 = 0.05  F1 0.05
    collapse (41 reference / 63 run edges):
      loose     R 5/41 = 0.12  P 5/63 = 0.08  F1 0.10
      standard  R 3/41 = 0.07  P 3/63 = 0.05  F1 0.06
      strict    R 3/41 = 0.07  P 3/63 = 0.05  F1 0.06
