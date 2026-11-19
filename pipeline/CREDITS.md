# Credits and third-party material

## BirdOfPray, Evidence Jam 2026 (Lane 1 winners)

Olha Vakulenko, Kseniia Buzko, Michael Pintur and Evangelia Bisketzi, team BirdOfPray, won
Lane 1 ("Turn papers into a causal graph") at Evidence Jam 2026: Causapalooza!, St. Jerome's
University, Waterloo, 13 to 16 November 2026. Their repository,
<https://github.com/evabisketzi/evidencejam2026-birdOfPray> (MIT licence, commit recorded in
`third_party/birdofpray/COMMIT`), shaped this project in three ways:

1. **Design idea.** "A language model reads; plain code writes the graph." Our pipeline follows
   it: the model fills small JSON records and `build.py` writes all IDs, offsets and CAMO
   structure.
2. **Data we reuse, unchanged:**
   * `data/taxa/ncbitaxon_names.tsv`: their 1,938-name NCBITaxon table, used for grounding.
   * `data/silver/*.yaml`: seven Claude-drafted, hand-cleaned annotations
     (`data/silver/BIRDOFPRAY_NOTES.md` explains how they were made and cleaned).
3. **Code we reuse, unchanged:** their scorer (`third_party/birdofpray/dev/score/`) runs on our
   output as an independent cross-check (`tools/birdofpray_score.py`, and automatically in
   `score`).

The MIT licence text is in `third_party/birdofpray/LICENSE`. Its copyright line names Tim
Alamenciak because the team forked the organisers' template repository.

## EcoWeaver

Tim Alamenciak (Bennett Lab, Carleton University; EcoWeaver co-lead) provided the CAMO
schema, the corpus, the Murphy (2005) gold annotation and access to the Brine endpoint.

* CAMO, the Causal Mosaic schema, <https://github.com/timalamenciak/causalmosaic>, CC0.
  Vendored copy: `schema/causalmosaic.yaml` (release 0.10.0, commit in `schema/REVISION`).
* Corpus: the 308 studies mapped by Alamenciak et al. (2023), *FACETS* 8: 1-11,
  doi:10.1139/facets-2022-0157.
* Gold: Murphy S.D. (2005) *Restoration Ecology*, doi:10.1111/j.1526-100X.2005.00075.x,
  annotated by hand in CAMO 0.10.0 (`data/gold/YKQQZV93.yaml`).

## Compute

Brine, SHARCNET's pilot LLM inference service (LiteLLM, OpenAI-compatible), serving
Qwen3.8-27B, DeepSeek-V4-Flash and qwen3-embed.

## Methods we cite

* Zheng L. et al. 2023. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena.
  arXiv:2306.05685 (judge biases, including self-enhancement).
* Caufield J.H. et al. 2023. SPIRES. arXiv:2304.02711 (schema-guided extraction, design A).
* Hodgson et al. 2026. *Environmental Evidence*, doi:10.1186/s13750-026-00381-0 (ontology
  grounding; LLM vs human extraction).
* Rogan W.J. and Gladen B. 1978. Estimating prevalence from the results of a screening test.
  *American Journal of Epidemiology* 107: 71-76 (correcting a judge's accept rate).
