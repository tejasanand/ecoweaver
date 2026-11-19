# From FACETS to CAMO

GENE 403 capstone, team ECO-01 (Eddie Luan, Tanveer Gill, Tejas Singh Anand, Devon Kisob,
Dang Le), for EcoWeaver.

We turn the cause-and-effect claims in 308 Canadian restoration studies into CAMO (Causal
Mosaic) graphs, then measure how much of each claim survives. A language model (Qwen3.8-27B)
reads the sentences and lists claims; plain Python writes every ID, number and source span.

* `pipeline/`: the extraction pipeline and evaluation harness. Start with
  [pipeline/README.md](pipeline/README.md).
* `corpus/`: the 308 studies mapped by Alamenciak et al. (2023, *FACETS*), as markdown, read
  by the pipeline from `../corpus`.

Results: [pipeline/docs/RESULTS.md](pipeline/docs/RESULTS.md). Credits and licences, including
the BirdOfPray team's MIT-licensed work this builds on:
[pipeline/CREDITS.md](pipeline/CREDITS.md).
