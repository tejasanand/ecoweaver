Open issues
===========

1. How to split claims on doses
-------------------------------

The gold annotation of Murphy (YKQQZV93) is not consistent about splitting a claim by
dose level. Two neighbouring Discussion sentences name the same levels ("intermediate and
higher densities"), and the annotator split one by dose but not the other.

  f20 (sentence 9-36):
    "The number of stem leaves, gross leaf area, number of flowers, number of siliques, and
    height at final flowering were all significantly suppressed by S. canadensis at
    intermediate and higher densities of 7, 9, 11, 15, and 20 ramets/m2 (Tables 1 & 3)."
    Gold: 5 edges, one per effect, no dose level. NOT split.

  f21 (sentence 9-38):
    "It appears that intermediate and higher densities of S. canadensis deprived A. petiolata
    of sufficient resources to produce large leaves, flowers, and fruits, indicating that both
    vegetative and reproductive allocations were affected."
    Gold: 12 edges, 6 effects x 2 dose levels (intermediate, high). Split.

  (f22, sentence 9-39, "under intermediate and higher densities", is split like f21.)

The only difference is that f20 also lists the numeric densities. Had the annotator split
f20 the same way as f21 and f22, f20 would have 10 edges (5 effects x 2 levels), not 5.
No rule that reads only the sentence can reproduce both, so our dose splitting is scored
against an inconsistent reference: with the current rule f20 counts 5 extra edges as
false positives.

Current rule (src/ecolink/llm.py, split_levels): the model gives each claim once with
`levels`, every way the sentence lists the cause's levels; code splits on the shortest
(least specific) list. For 9-36 that is [intermediate, higher], so 2 levels, not 5.

Still open: whether a sentence that lists only numbers ("densities of 9 and 11
ramets/m^2") should split. On Murphy (Claude extract), splitting them gives recall 55/72,
precision 55/88 = .63; leaving them unsplit gives 54/72, 54/67 = .81. The gold never splits
those sentences (f2, f5, f8, f9, f26).

Decided (2026-12-10): a lone list of numbers does NOT split; it is one treatment group.
Only named levels split, and when a sentence names the levels more than one way, the
shortest list is used. The one Murphy match lost (f13) was a coincidence: the gold's two
leaf-number edges there are two readings of one clause, not a dose split.

1.1 The dose rule is overfitting to Murphy
------------------------------------------

Fixing dose splitting in the extract prompt (the `levels` field and its rule) is
overfitting to Murphy. The rule was written after looking at Murphy's gold misses (f21,
f22), and most other papers don't write doses this way: they don't name several levels of
the cause in one sentence and report the same effect at each.

Evidence:
  - Reference edges that repeat the same cause, effect and negation within one finding
    (the signature of a dose split): Murphy gold 8, 2F76GVEE 2, 4CB9X9XE 0, 3KPITIV3 0,
    6HKWT4QG 0.
  - Claude with the levels rule split no claims at all on 2F76GVEE or 4CB9X9XE; all of
    the effect is on Murphy (47/72 -> 54/72 recall, precision .89 -> .81).

So the Murphy gain says little about the corpus, and the prompt now carries an extra
field and rule for a style of writing that is rare. Options: keep it (it costs nothing on
papers without dose lists, as far as the two silver papers show), or drop it and accept
the f21/f22 misses. Either way, report the Murphy number with and without the rule, and
check it on more papers before treating it as an improvement.

2. Long extract replies get cut off (Qwen, levels prompt)
---------------------------------------------------------

With the levels prompt, Qwen's reply for Murphy's batch of sentences 9-18 .. 9-36 broke
off mid-JSON ("Expecting ',' delimiter ... char 14743") in both the first dose-rule run
and the levels run, so 6 sentences failed, 5 of them gold findings (f16-f20). Likely
cause: the extra `levels` field makes replies longer than BrineClient's max_tokens
(4096). The failure is silent in the score (Qwen levels Murphy: 34/72, P .97).
Workaround used: re-run only the failed sentences with --reuse causal,extract
--extract-batch-size 2. Real fix (not done): raise max_tokens or retry a failed batch
one sentence at a time (that retry exists on the scratch branch, not on master).
