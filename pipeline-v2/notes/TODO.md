TODO
====

Filtering
  The stage-2 filter is parked (off by default, `--filter`). Goal: raise
  precision after recall is as high as we can get it. Tuned prompts are in
  notes/tuned-prompts.patch.

Silver annotations
  annotations/silver/ holds the 7 ecoweaver files (machine-made, NOT human).
  Generating our own silver is still to do.

Claude for extraction
  First try done 2026-12-10 without an API key: Claude subagents answered the
  stored extract requests, replayed with tools/claude_extract.py (results/
  claude-extract.md). Murphy edges 47/72 P .89 vs Qwen 39/72 P .91 on the same
  prompt and stage 1. Still open: a second run to see run-to-run variation, and
  an API client if it should scale to the corpus.
  Try Claude as the model in the extract step and compare recall/precision
  with Qwen on Murphy and the silver papers. Reference point: ecoweaver
  reports Claude at same-sentence recall 0.76 / precision 0.93 on Murphy,
  against 0.64 / 0.96 for their Qwen pipeline (ours, edge scorer: 0.60 / 0.96;
  old arrow scorer: 0.66 / 0.93).
  NOT the same scorer: theirs is ecoweaver's own same-sentence mode (72
  edges, its own pairing rules); ours is src/ecolink/score.py (72 edges,
  word matching, greedy pairing). Treat the comparison as rough; for a clean one,
  score both pipelines' outputs with one scorer.
  Needs a Claude API client (BrineClient only talks to Brine), and an API
  key: there isn't one yet.

Run the remaining silver papers
  4CB9X9XE, 3KPITIV3, 6HKWT4QG, ITXNQ843 (claim-reviewed), 4C479SU8,
  V3H4MP29 have never been through the pipeline; needed for a fair
  comparison with ecoweaver (their silver average: recall 0.41, precision
  0.55, Qwen).

Details stage: measure the full slot set
  The details prompt now asks for every claim-level CAMO edge slot (optional keys
  only when the sentence states them; llm.OPTIONAL_DETAILS) and the card for the
  ecosystem. Not run on any paper yet. Reference to beat: details-qwen on Murphy
  (ecoweaver same-sentence words-only partial-credit F1 0.51; results/details-qwen.md).
  Run Claude (subagents, no key) or Qwen (Brine / OpenRouter key) with
  --reuse causal,extract and compare slot coverage and partial credit. Watch
  details reply length (cut-off risk, notes/OPEN_ISSUES.md 2) at batch size 4.
  Still not filled, by design: certainty_grade (a GRADE judgement over a body of
  evidence), fcm_weight (derived for rendering), source_spans, annotation_confidence,
  annotation_timestamp (bookkeeping the code could add), node ontology IDs beyond species.
