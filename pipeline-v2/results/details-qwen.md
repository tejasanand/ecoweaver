Design: details-qwen
====================

levels-qwen's stage 1 and extract (Qwen3.8-27B on Brine, reused with --reuse causal,extract), plus
the new study card and details stage run on Qwen3.8-27B through OpenRouter (qwen/qwen3.8-27b,
--provider openrouter). Details fill mechanism (mediator + pathway), evidence type, comparator type,
dose level, significance, analysis method, scope and philosophical accounts; the builder also maps
extract's condition / compared_to / amount to CAMO slots. Same claims as levels-qwen, so claim
matching should not move; partial credit and nuance retention should.

Runs: results/runs/details-qwen/<slug>/ (claims.json + camo.yaml).
Scored with tools/scorer_ecoweaver.py, same-sentence view, word overlap only (--no-embeddings):
the embedding rows need qwen3-embed on Brine and were not run. tools/make_results.py adds them.
Silver scores are agreement with Claude-made references, not accuracy, and word overlap is far
too strict on silver (see notes/KT.md): few claims pair there, so its nuance columns rest on the
handful of pairs in the 'pairs' column. Murphy (human gold) is the fair test.

  paper     design       pairs claim F1 partial F1 confid. mechan. context evidence
  YKQQZV93  levels-qwen     47     0.73       0.39    0.59    0.00    0.00     0.06
  YKQQZV93  details-qwen    47     0.73       0.51    0.72    0.29    0.49     0.46
  2F76GVEE  levels-qwen     19     0.20       0.10    0.49    0.00    0.00     0.00
  2F76GVEE  details-qwen    19     0.20       0.13    0.63    0.75    0.58     0.42
  4CB9X9XE  levels-qwen      2     0.05       0.02    0.17    0.00    0.00     0.00
  4CB9X9XE  details-qwen     2     0.05       0.03    0.50    0.33    0.32     0.65
  3KPITIV3  levels-qwen      0     0.00       0.00     -       -       -        -  
  3KPITIV3  details-qwen     0     0.00       0.00     -       -       -        -  

Papers: YKQQZV93 Murphy 2005, gold (human); 2F76GVEE ecoweaver silver (machine-made, not claim-reviewed); 4CB9X9XE ecoweaver silver (machine-made, claim-reviewed); 3KPITIV3 ecoweaver silver (machine-made, claim-reviewed)
