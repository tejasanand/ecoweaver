# What the pipeline does, step by step

Written for ecologists, philosophers and programmers alike. No code needed to follow it.

## The job

A restoration paper says things like:

> "It appears that intermediate and higher densities of *S. canadensis* deprived
> *A. petiolata* of sufficient resources to produce large leaves, flowers, and fruits."
> (Murphy 2005)

A generic tool keeps one arrow: *bloodroot → garlic mustard*. That arrow reads as a proven
cause that works at any density. The sentence says more: the authors hedge ("it appears"),
name a mechanism (resource deprivation, which the author says the experiment did not test),
limit it to a dose (intermediate and higher densities), and rest it on a field experiment
described pages earlier. CAMO, the Causal Mosaic schema, has a place for each of these. The
pipeline's job is to fill those places from the text, and to say where in the text each
came from.

## The rule we follow: a language model reads, plain code writes

The model is good at reading messy prose and bad at bookkeeping. So the model only ever
answers small, checkable questions in a fixed format. Ordinary code does everything that must
be exact: IDs, character offsets, ontology codes, schema structure. This idea comes from the
BirdOfPray team, Lane 1 winners at Evidence Jam 2026, whose open-source pipeline (MIT
licence) we studied and credit.

## The steps

**1. Read and clean the paper** (`corpus.py`). The paper's sections are found from its
headings. The reference list, tables and figure captions are dropped. Citations like "(Smith
2001)" are removed from what the model sees, because they invite it to annotate other
people's findings. Every sentence gets an ID (`s155`) and keeps its exact position in the
original file, so any claim can later quote its source word for word.

**2. Choose what to annotate.** Only the abstract, results, discussion and conclusions. The
introduction mostly reports other studies, and the methods describe what was done, not what
was found. Our corpus scan found causal wording spread across all sections, so this choice is
a trade-off, measured by the harness.

**3. Write a study card** (one model call per paper). From the abstract and methods: the study
design (field experiment, survey, model ...), treatments, comparison, location and ecosystem.
A claim's evidence type is usually stated in the Methods, pages away from the claim, so every
later step is shown this card.

**4. List the species** (`taxa.py`). Scientific names are matched against an NCBITaxon table,
so *Sanguinaria canadensis* becomes `NCBITaxon:3472` and "S. canadensis" is recognised as the
same plant. A name not in the table is looked up in EBI's Ontology Lookup Service and
accepted only on an exact, unique match. A wrong ID is worse than none.

**5. Extract claims** (`extract.py`). Three designs answer the same question, so the harness
can compare them:

* **Generic baseline:** "list cause-and-effect pairs". What an off-the-shelf prompt does. It
  is here to measure what nuance is lost without a schema (RQ3).
* **Design A, schema-guided:** one call per dozen sentences returns complete claims: cause,
  effect, direction, predicate, how strongly it is stated, and any mechanism, dose, comparison,
  evidence type and conditions the sentence gives. The answer must fit a JSON Schema built
  from CAMO's own vocabulary, and the endpoint enforces that while the model writes.
* **Design B, staged:** three smaller questions in turn. Which sentences make claims? For each,
  what causes what? For each claim, what nuance does the sentence add?
* **Design C, a fine-tuned model,** needs GPU time for training and more annotated papers
  than exist today. It is left for when both are available.

**6. Build CAMO** (`build.py`, no model). Claims become nodes (a thing, its measured
property, its change) and edges (the causal claim with all its annotations), following the
conventions of the human gold annotation. A null result becomes `negated: true` with
`causal_language: no_relationship`. A mechanism becomes its own node, referenced by the edge.
Each edge carries the original sentence and its exact character span.

**7. Validate** (`evaluate/checks.py`). Every graph is checked against the CAMO LinkML
schema and for internal consistency, with no gold needed. See `EVALUATION.md`.

## What a philosopher should check

CAMO separates *how strongly a claim is stated* (`causal_language`) from *what kind of
evidence supports it* (`evidential_basis`) and *which ideas of causation it relies on*
(`philosophical_accounts`: interventionist, counterfactual, mechanistic, probabilistic,
regularity, agency ...). The model proposes all three. The prompt's definitions of each are in
`camo_pipeline/prompts/rules.txt`, in plain English, and are the place to argue about them.

## What an ecologist should check

Open any output file in `runs/<run>/<paper>.yaml`. Each finding shows the sentence and the
small graph made from it. Ask: is this the authors' own finding? Is the direction right? Is
the hedge kept? Is the dose or site condition there? Those are exactly the questions the
evaluation harness scores.
