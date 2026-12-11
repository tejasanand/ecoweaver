Reference annotations, one file per paper: <kind>/<slug>.yaml

  gold/     human annotations
  silver/   machine annotations (NOT human)

gold/YKQQZV93.yaml is Murphy 2005, copied from
../ecoweaver/pipeline/data/gold/YKQQZV93.yaml (format interstitial-camo-graphs/1).

silver/ holds the 7 cleaned files from ../ecoweaver/pipeline/data/silver/
(CAMO CausalGraph format), made by Claude and cleaned by ecoweaver; see
silver/BIRDOFPRAY_NOTES.md. 4CB9X9XE, 3KPITIV3, 6HKWT4QG and ITXNQ843 had
their claims reviewed against the papers; 2F76GVEE, 4C479SU8 and V3H4MP29
got the mechanical clean-up only. Generating our own silver is a TODO.

`ecolink graph` compares the run's claims against these in the HTML sidebar.

New gold files are written with `ecolink hand-annotate <slug>` (HTML form; save the
YAML it builds as gold/<slug>.yaml). Those files carry sentence_id and annotator, and
the form shows no pipeline output, so they are plain human annotation. Planned:
Q52CJEGH (prairie restoration, factorial experiment) and 5PA9W896 (lake benthos
recovery, observational): neither has silver and neither was used for tuning.
