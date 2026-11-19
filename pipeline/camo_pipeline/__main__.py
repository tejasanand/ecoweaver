"""Command line.

    python -m camo_pipeline extract   --design A --papers gold --run A_gold
    python -m camo_pipeline check     --run A_gold
    python -m camo_pipeline score     --run A_gold --ref gold
    python -m camo_pipeline calibrate-judge
    python -m camo_pipeline judge     --run A_gold
    python -m camo_pipeline stability --runs A_gold A_gold_rerun
    python -m camo_pipeline report    --runs generic_gold A_gold B_gold

``--papers`` takes ``gold`` (the hand-annotated paper), ``silver`` (seven machine-made,
hand-checked references from the BirdOfPray team), ``dev`` (gold + silver), ``all`` (all
308 papers) or a comma-separated list of corpus slugs.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import yaml

from . import config, corpus, extract, llm
from .build import Builder

log = logging.getLogger("camo")
REPORTS = config.PIPELINE_DIR / "reports"


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s,
                                                              style="|" if "\n" in s else None))


def dump_yaml(obj, path: Path) -> None:
    path.write_text(yaml.dump(obj, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120))


def ref_dir(name: str) -> Path:
    return config.DATA_DIR / name


def ref_slugs(name: str) -> List[str]:
    return sorted(p.stem for p in ref_dir(name).glob("*.yaml"))


def resolve_papers(spec: str) -> List[str]:
    if spec == "gold":
        return ref_slugs("gold")
    if spec == "silver":
        return ref_slugs("silver")
    if spec == "dev":
        return ref_slugs("gold") + ref_slugs("silver")
    if spec == "all":
        return sorted(corpus.index())
    return [s.strip() for s in spec.split(",") if s.strip()]


# ------------------------------------------------------------------------------------- extract
def cmd_extract(a) -> None:
    out = config.RUNS_DIR / a.run
    out.mkdir(parents=True, exist_ok=True)
    slugs = resolve_papers(a.papers)
    if a.limit:
        slugs = slugs[: a.limit]
    llm.reset_usage()
    kw = {"cache_tag": a.tag} if a.tag else {}
    timings: Dict[str, float] = {}

    def one(slug: str) -> None:
        target = out / f"{slug}.yaml"
        if target.exists() and not a.force:
            return
        t0 = time.time()
        try:
            paper = corpus.load_paper(slug)
            res = extract.extract(paper, a.design, **kw)
            b = Builder(paper, res)
            doc = b.interstitial()
            dump_yaml(doc, target)
            dump_yaml(b.merged(doc["graphs"]), out / f"{slug}.graph.yaml")
            (out / f"{slug}.claims.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
            edges = sum(len(g["graph"]["edges"]) for g in doc["graphs"])
            timings[slug] = round(time.time() - t0, 1)
            log.info("%s: %d claims -> %d findings, %d edges (%.0fs)", slug, len(res["claims"]),
                     len(doc["graphs"]), edges, timings[slug])
        except Exception as exc:                    # one bad paper must not stop a corpus run
            log.exception("%s failed: %s", slug, exc)
            (out / f"{slug}.error.txt").write_text(repr(exc))

    # papers run a couple at a time; each paper already runs its chunks in parallel
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        list(ex.map(one, slugs))
    meta_path = out / "run.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    import hashlib
    prompt_sha = hashlib.sha1((extract.RULES + extract.EXAMPLE).encode()).hexdigest()[:8]
    meta.update({"design": a.design, "model": config.EXTRACT_MODEL, "prompt": extract.PROMPT_VERSION,
                 "prompt_sha": prompt_sha, "papers": sorted(set(meta.get("papers", [])) | set(slugs)),
                 "tag": a.tag})
    # Usage of this invocation only (cached answers count at their original token cost), so a
    # rebuild with --force does not double-count. Runs are meant to be extracted in one go.
    usage = llm.usage_summary()
    meta["usage"] = usage
    meta.setdefault("seconds", {}).update(timings)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(json.dumps({"run": a.run, "papers": len(slugs), "usage": llm.usage_summary()}, indent=1))


# ------------------------------------------------------------------------------------- check
def cmd_check(a) -> None:
    from .evaluate import checks
    out = config.RUNS_DIR / a.run
    results, total = [], {}
    for f in sorted(p for p in out.glob("*.yaml") if not p.name.endswith(".graph.yaml")):
        r = checks.check_file(f)
        results.append(r)
        for k, v in r["counts"].items():
            total[k] = total.get(k, 0) + v
    summary = {"papers": len(results), "counts": total, "rates": checks.rates(total)}
    (out / "checks.json").write_text(json.dumps({"summary": summary, "papers": results}, indent=1))
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------------------------- score
def _score(run: str, ref: str, use_embeddings: bool = True) -> Dict:
    from .evaluate import load, score
    from .evaluate.similarity import Similarity
    pred_dir = config.RUNS_DIR / run
    sim = Similarity(use_embeddings=use_embeddings)
    docs = []
    for slug in ref_slugs(ref):
        pf = pred_dir / f"{slug}.yaml"
        if not pf.exists():
            continue
        G = load.load_file(ref_dir(ref) / f"{slug}.yaml", slug)
        P = load.load_file(pf, slug)
        docs.append(score.score_doc(slug, G, P, sim))
    if not docs:
        return {}
    summ = score.summarise(docs)
    summ["per_document"] = {}
    for d in docs:
        one = score.summarise([d])
        summ["per_document"][d.doc] = one["partial_credit"] | {
            "claims_f1": one["claim_match"]["f1"],
            "same_sentence_partial_f1": one["same_sentence"]["partial_credit"]["f1"]}
    summ["missed_reference_claims"] = [
        {"doc": d.doc, "cause": G_.subj.get("name"), "effect": G_.obj.get("name"), "sentence": G_.sentence[:200]}
        for d in docs for G_ in [load.load_file(ref_dir(ref) / f"{d.doc}.yaml", d.doc)[i] for i in d.unmatched_gold[:8]]][:30]
    return summ


def birdofpray_scores(run: str, ref: str) -> Dict:
    """Independent cross-check with the BirdOfPray scorer (vendored, MIT), pooled over documents."""
    tp_dir = config.PIPELINE_DIR / "third_party" / "birdofpray"
    if str(tp_dir) not in sys.path:
        sys.path.insert(0, str(tp_dir))
    from dev.score.load import load_graph          # type: ignore
    from dev.score.metrics import score as bop_score  # type: ignore
    G_e, G_f, P_e = {}, {}, {}
    for slug in ref_slugs(ref):
        pf = config.RUNS_DIR / run / f"{slug}.yaml"
        if not pf.exists():
            continue
        g = load_graph(ref_dir(ref) / f"{slug}.yaml", slug)
        p = load_graph(pf, slug)
        G_e.update(g.edges_by_doc)
        G_f.update(g.findings_by_doc)
        P_e.update(p.edges_by_doc)
    if not G_e:
        return {}
    micro = bop_score(G_e, G_f, P_e)["modes"]["raw"]["micro"]
    return {lv: round(v["f1"], 3) for lv, v in micro["levels"].items()} | {
        "null_recall": micro.get("null", {}).get("recall")}


def cmd_score(a) -> None:
    out = config.RUNS_DIR / a.run
    refs = ["gold", "silver"] if a.ref == "both" else [a.ref]
    for ref in refs:
        s = _score(a.run, ref, not a.no_embeddings)
        if not s:
            print(f"{ref}: no overlapping papers")
            continue
        try:
            s["birdofpray_scorer"] = birdofpray_scores(a.run, ref)
        except Exception as exc:                        # the cross-check must never block our own score
            log.warning("BirdOfPray scorer failed: %s", exc)
        (out / f"score_{ref}.json").write_text(json.dumps(s, indent=1, default=str))
        brief = {k: s.get(k) for k in ("documents", "gold_edges", "pred_edges", "claim_match", "partial_credit",
                                       "exact_match", "core_exact", "compat_standard", "nuance_retention", "birdofpray_scorer")}
        ss = s.get("same_sentence") or {}
        brief["same_sentence"] = {k: ss.get(k) for k in ("pred_edges_on_reference_sentences", "cross_sentence_pairs",
                                                          "claim_match", "partial_credit")}
        print(f"== {a.run} vs {ref}\n" + json.dumps(brief, indent=1))


# ------------------------------------------------------------------------------------- judge
def cmd_calibrate(a) -> None:
    from .evaluate import judge, load
    gold = {s: load.load_file(ref_dir("gold") / f"{s}.yaml", s) for s in ref_slugs("gold")}
    res = judge.calibrate(gold, model=a.model)
    REPORTS.mkdir(exist_ok=True)
    name = f"judge_calibration_{(a.model or config.JUDGE_MODEL).replace('/', '_')}_{judge.RUBRIC_VERSION}.json"
    (REPORTS / name).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))


def cmd_judge(a) -> None:
    from .evaluate import judge, load
    out = config.RUNS_DIR / a.run
    model = a.model or config.JUDGE_MODEL
    calib_path = REPORTS / f"judge_calibration_{model.replace('/', '_')}_{judge.RUBRIC_VERSION}.json"
    calib = json.loads(calib_path.read_text()) if calib_path.exists() else None
    pred = load.load_dir(out)
    res = judge.judge_predictions(pred, calib, model=model, limit=a.limit)
    (out / "judge.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rejected_examples"}, indent=1))


# ---------------------------------------------------------------------------------- stability
def cmd_stability(a) -> None:
    """Score the second run against the first, as if the first were the reference."""
    from .evaluate import load, score
    from .evaluate.similarity import Similarity
    r1, r2 = (config.RUNS_DIR / r for r in a.runs)
    sim = Similarity()
    docs = []
    for f in sorted(p for p in r1.glob("*.yaml") if not p.name.endswith(".graph.yaml")):
        g = r2 / f.name
        if g.exists():
            docs.append(score.score_doc(f.stem, load.load_file(f, f.stem), load.load_file(g, f.stem), sim))
    s = score.summarise(docs)
    res = {"runs": a.runs, "claim_agreement_f1": s["claim_match"]["f1"],
           "partial_credit_agreement_f1": s["partial_credit"]["f1"], "nuance_agreement": s["nuance_retention"]}
    (r2 / "stability.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_report(a) -> None:
    from .evaluate.report import write_report
    path = write_report(a.runs, REPORTS / (a.out or "comparison.md"))
    print(f"wrote {path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="camo_pipeline", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--design", choices=extract.DESIGNS, required=True)
    e.add_argument("--papers", default="gold")
    e.add_argument("--run", required=True)
    e.add_argument("--tag", default="", help="new tag = fresh model samples instead of cached answers")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--parallel", type=int, default=2)
    e.add_argument("--force", action="store_true")
    e.set_defaults(fn=cmd_extract)
    c = sub.add_parser("check"); c.add_argument("--run", required=True); c.set_defaults(fn=cmd_check)
    s = sub.add_parser("score"); s.add_argument("--run", required=True)
    s.add_argument("--ref", choices=["gold", "silver", "both"], default="both")
    s.add_argument("--no-embeddings", action="store_true"); s.set_defaults(fn=cmd_score)
    k = sub.add_parser("calibrate-judge"); k.add_argument("--model", default=None); k.set_defaults(fn=cmd_calibrate)
    j = sub.add_parser("judge"); j.add_argument("--run", required=True); j.add_argument("--model", default=None)
    j.add_argument("--limit", type=int, default=150); j.set_defaults(fn=cmd_judge)
    st = sub.add_parser("stability"); st.add_argument("--runs", nargs=2, required=True); st.set_defaults(fn=cmd_stability)
    r = sub.add_parser("report"); r.add_argument("--runs", nargs="+", required=True); r.add_argument("--out", default="")
    r.set_defaults(fn=cmd_report)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "linkml", "linkml_runtime"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args.fn(args)


if __name__ == "__main__":
    main()
