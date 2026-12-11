Design: regolo-full
===================

First end-to-end run of the current pipeline on the gold paper (Murphy 2005, YKQQZV93), every
stage live: species, causal (with the new procedural rule), extract (levels prompt + species
list), card, details (with the optional CAMO keys), ground, build. Model Qwen3.8-27B (qwen3.8-27b)
on Regolo, through the Brine-named variables. Prompts: results/prompts/llm_procedural.py.
Details stage ran (4 sentences failed on the first pass and were retried successfully).

Runs: results/runs/regolo-full/YKQQZV93/ (claims.json, camo.yaml, graph page .html), the pipeline
walkthrough page results/runs/regolo-full/pipeline.html, stage-1 comparison runs in
results/runs/regolo-full/stage1/. Control runs (extract only, details off, stage 1 reused from
regolo-full): regolo-full-rerun (same prompts), regolo-nospecies and regolo-nospecies-rerun (extract
prompt without the species list).

Not comparable with earlier designs on the provider: every earlier Qwen design ran on Brine.

Time
  Whole pipeline 244 s (stage 1 ~30 s, extract ~2 min, card + details ~1.5 min), against
  25-50 min per paper on Brine. Graph validates against CAMO 0.10.0.

Stage 1: the procedural rule (two Regolo runs per prompt, plus the stored Brine verdicts)
              yes maybe  no   gold sentences found
  new prompt   67    1   93   23/25 (f4, f32 missed, as before)
  new, rerun   68    1   92   23/25
  old prompt   70    1   90   23/25
  old, rerun   70    1   90   23/25
  Brine (old)  70    1   90   23/25
  Flips: old vs old 0, new vs new 1, old vs new 5-6. Dropped by both new runs and kept by both
  old runs: the three procedural sentences (6-9 transplant shock, 6-14 density choice, 7-11
  destructive sampling) and 10-7 (a cited aside). Gained: 9-21 (a result). Not dropped: 7-7
  (shading, background) and 5-5 (site speculation): those are not procedural and the rule does
  not target them.

Extract: the species list costs Qwen about 8 gold edges on Murphy
  ecolink edge scorer (same sentence), birdOfPray standard level (document level):
                              ours              birdOfPray std R / P / F1
  regolo-full (species)       37/72 P .76       .36 / .32 / .34
  regolo-full-rerun (species) 37/72 P .74       .38 / .32 / .34
  regolo-nospecies            45/72 P .90       .43 / .33 / .37
  regolo-nospecies-rerun      46/72 P .84       .51 / .39 / .44
  levels-qwen (Brine, no species list, earlier) 47/72 P .89
  The loss is stable across reruns and concentrated in f21 (levels written as one string
  "intermediate and higher densities", so no dose split), f30 (two null results not extracted
  at all), f18 (rosettes split by season instead of number/size) and f33 (split into a
  two-step chain). On Claude (species-claude) the list was neutral (54 -> 55/72). Cause not
  known yet; the list sits in the user message before the instruction line.

Details (regolo-full, 82 edges; gold 72 edges)
  ecolink scorer, details on matched edges: evidence type 7/7, significance 17/17, analysis
  method 2/2, comparator type 18/29 (gold not_reported -> run alternative_dose_level x11),
  scope 11/18, mediation present 30/37, accounts overlap 34/37.
  ecoweaver scorer, words only: standard claim F1 0.82 partial-credit F1 0.50; same-sentence
  claim F1 0.69, partial-credit F1 0.48 (details-qwen: 0.73 / 0.51 on more claims).
  Slot coverage (edges with the slot, run vs gold): dose 33 vs 36, temporal_extent 18 vs 17,
  context_dependence 42 vs 14, dose_level 47 vs 28, comparator 47 vs 67, strength 25 vs 72,
  mediation 11 vs 25, moderation 1 vs 3, contributing_sole 2 vs 9, proximate_distal 2 vs 4,
  temporal_ordering 9 vs 1, determinism 9 vs 1, ecosystem_context 82 vs 1, scope 82 vs 33,
  evidential_basis 82 vs 35. No P values or effect sizes were given (Murphy's sentences rarely
  state them). Some optional keys are over-filled (temporal_ordering, determinism on 9 edges
  each, mostly "implicitly_assumed" / "indeterministic_process").

Scores against other designs (Murphy)
  ecolink edge scorer: regolo-full 37/72 P .76; levels-qwen 47/72 P .89; details-qwen 47/72 P .89;
  species-claude 55/72 P .86.
  birdOfPray standard F1: regolo-full .34; details-qwen .36; species-claude .40.
