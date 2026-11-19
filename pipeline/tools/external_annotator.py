"""Score any outside annotator (a person, Claude, another model) with the same harness.

    prepare  writes one self-contained input file per paper: the annotation rules, the worked
             example, the species list, background text and the numbered sentences. Exactly the
             rules and sentences the pipeline's design A sees. No reference annotation is included.
    ingest   reads the annotator's JSON answers, builds CAMO with the pipeline's own builder and
             writes a normal run folder, so `check`, `score` and `report` work on it unchanged.

    .venv/bin/python tools/external_annotator.py prepare --papers dev --out /path/to/room
    .venv/bin/python tools/external_annotator.py ingest  --dir /path/to/room --run claude_dev --label claude

Answer format, one file per paper, ``<dir>/output/<slug>.json``:
    {"card": {"study_design": <EvidenceTypeEnum or "none">, "ecosystem": <EcosystemFunctionalGroupEnum or "none">},
     "claims": [ ...same claim objects as design A... ]}
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from camo_pipeline import claims as C          # noqa: E402
from camo_pipeline import corpus, extract, taxa  # noqa: E402
from camo_pipeline.__main__ import dump_yaml, resolve_papers  # noqa: E402
from camo_pipeline.build import Builder        # noqa: E402

FORMAT = """ANSWER FORMAT
Write one JSON object to the output file:
{"card": {"study_design": "<one EvidenceType value or none>", "ecosystem": "<one ecosystem value or none>"},
 "claims": [ <claim>, <claim>, ... ]}
Each claim has the same fields as the EXAMPLE below. Required in every claim: sentence_ids, cause, predicate,
effect, negated, causal_language, accounts. Every other nuance field is optional: write it only when the
sentence states it. Use only sentence ids from the SENTENCES list and only values from the ALLOWED VALUES lists.
"""


def allowed_values() -> str:
    E = C.enums()
    lines = ["ALLOWED VALUES"]
    for label, name in [("entity_type", "EntityTypeEnum"), ("life_stage", "LifeStageEnum"),
                        ("causal_language", "ClaimStrengthEnum"), ("dose_level", "DoseLevelEnum"),
                        ("comparator_type", "ComparatorTypeEnum"), ("evidence_type / study_design", "EvidenceTypeEnum"),
                        ("significance", "SignificanceEnum"), ("analysis_method", "AnalysisMethodEnum"),
                        ("scope", "ScopeEnum"), ("seasons", "SeasonEnum"), ("accounts", "PhilosophicalAccountEnum"),
                        ("ecosystem", "EcosystemFunctionalGroupEnum")]:
        lines.append(f"- {label}: {', '.join(E[name])}")
    lines.append(f"- predicate: {', '.join(C.PREDICATES)}")
    lines.append(f"- change: {', '.join(C.CHANGES)}")
    return "\n".join(lines)


def cmd_prepare(a):
    out = Path(a.out)
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "output").mkdir(parents=True, exist_ok=True)
    for slug in resolve_papers(a.papers):
        p = corpus.load_paper(slug)
        legend = taxa.legend(p.raw)
        text = "\n\n".join([
            extract.RULES, FORMAT, allowed_values(), extract.EXAMPLE,
            "=" * 80, f"PAPER {slug}", f"TITLE: {p.title}",
            "SPECIES:\n" + taxa.render_legend(legend),
            "STUDY CONTEXT (abstract and methods; background for study_design and evidence_type, do not annotate):\n"
            + p.context_text(),
            "SENTENCES (annotate these):\n" + corpus.render(p.selected()),
        ])
        (out / "input" / f"{slug}.txt").write_text(text)
        print(slug, len(p.selected()), "sentences", len(text) // 4, "tokens approx")
    (out / "PROMPT_VERSION").write_text(extract.PROMPT_VERSION)


def cmd_ingest(a):
    room = Path(a.dir)
    run = HERE / "runs" / a.run
    run.mkdir(parents=True, exist_ok=True)
    done = []
    for f in sorted((room / "output").glob("*.json")):
        slug = f.stem
        p = corpus.load_paper(slug)
        ans = json.loads(f.read_text())
        legend = taxa.legend(p.raw)
        card = extract.C_card(ans.get("card") or {})
        kept, lost = [], []
        for c in ans.get("claims", []):
            ids = [i for i in dict.fromkeys(c.get("sentence_ids") or []) if i in p.by_id]
            if not ids or not (c.get("cause") or {}).get("entity") or not (c.get("effect") or {}).get("entity"):
                lost.append(c)
                continue
            c["sentence_ids"] = ids
            c["cause"] = extract._norm_var(c["cause"], legend)
            c["effect"] = extract._norm_var(c["effect"], legend)
            kept.append(c)
        res = {"slug": slug, "design": "A", "card": card, "legend": [t.__dict__ for t in legend],
               "claims": kept, "lost": lost}
        b = Builder(p, res, model=a.label)
        doc = b.interstitial()
        dump_yaml(doc, run / f"{slug}.yaml")
        dump_yaml(b.merged(doc["graphs"]), run / f"{slug}.graph.yaml")
        (run / f"{slug}.claims.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        done.append(slug)
        print(slug, len(kept), "claims kept,", len(lost), "unusable")
    meta = {"design": "A", "model": a.label, "papers": done, "usage": {},
            "prompt": (room / "PROMPT_VERSION").read_text().strip() if (room / "PROMPT_VERSION").exists() else ""}
    (run / "run.json").write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare"); pr.add_argument("--papers", default="dev"); pr.add_argument("--out", required=True)
    pr.set_defaults(fn=cmd_prepare)
    ig = sub.add_parser("ingest"); ig.add_argument("--dir", required=True); ig.add_argument("--run", required=True)
    ig.add_argument("--label", default="external"); ig.set_defaults(fn=cmd_ingest)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
