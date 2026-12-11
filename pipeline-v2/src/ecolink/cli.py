"""Command-line interface: `ecolink run <paper>`, `ecolink graph <paper>`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

from ecolink import __version__, annotations, corpus, intermediate, llm, render, score, taxa
from ecolink.doctable import DocTable
from ecolink.pipeline import default_pipeline, extraction_pipeline, sentence_claims, stderr_progress

FORMATS = ("yaml", "svg", "png", "html")
LLM_STAGES = ("causal", "filter", "extract", "card", "details")


def paper_dir(out: str | Path, slug: str) -> Path:
    """Per-paper output folder: <out>/<slug>/ (the shared doc table stays in <out>/)."""
    return Path(out) / slug


def cmd_graph(args: argparse.Namespace) -> int:
    try:
        paper = corpus.load(args.paper, Path(args.corpus))
    except corpus.PaperNotFound as exc:
        print(f"ecolink: {exc}", file=sys.stderr)
        return 2

    out_dir = paper_dir(args.out, paper.slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / paper.slug
    camo_path = base.with_suffix(".camo.yaml")
    if camo_path.is_file():  # the graph `ecolink run` built
        graph = yaml.safe_load(camo_path.read_text(encoding="utf-8"))
        stages = f"from {camo_path.name} (ecolink run)"
    else:
        ctx = default_pipeline().run(paper)
        graph = ctx.graph
        stages = ", ".join(ctx.log) or "none: no run output, empty graph"
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        print(f"ecolink: unknown format(s) {', '.join(bad)}; choose from {', '.join(FORMATS)}", file=sys.stderr)
        return 2

    written: list[Path] = []
    if "yaml" in formats:
        p = base.with_suffix(".camo.yaml")
        p.write_text(yaml.safe_dump(graph, sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append(p)
    svg_path = base.with_suffix(".svg")
    if "svg" in formats or "png" in formats:
        svg_path.write_text(render.render_svg(graph, paper.title), encoding="utf-8")
        if "svg" in formats:
            written.append(svg_path)
    if "png" in formats:
        if render.png_available():
            p = base.with_suffix(".png")
            render.svg_to_png(svg_path, p)
            written.append(p)
        else:
            print("ecolink: skipping png (install librsvg or ImageMagick)", file=sys.stderr)
        if "svg" not in formats:
            svg_path.unlink()
    if "html" in formats:
        p = base.with_suffix(".html")
        comparison = annotations.compare(paper.slug, out_dir / f"{paper.slug}.claims.json", Path(args.annotations))
        p.write_text(render.render_html(graph, paper.title, comparison, slug=paper.slug), encoding="utf-8")
        written.append(p)

    n_nodes, n_edges = len(graph["nodes"]), len(graph["edges"])
    print(f"{paper.slug}: {paper.title}")
    print(f"  graph {stages}  ->  {n_nodes} nodes, {n_edges} edges")
    for p in written:
        print(f"  wrote {p}")

    if args.open and written:
        target = next((p for p in written if p.suffix == ".html"), written[-1])
        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        paper = corpus.load(args.paper, Path(args.corpus))
    except corpus.PaperNotFound as exc:
        print(f"ecolink: {exc}", file=sys.stderr)
        return 2

    client = None
    if not args.no_llm:
        try:
            client = llm.BrineClient.from_env(model=args.model, provider=args.provider, thinking=args.thinking)
        except llm.LLMError as exc:
            print(f"ecolink: {exc}", file=sys.stderr)
            return 2

    reuse = frozenset(x.strip() for x in (args.reuse or "").split(",") if x.strip())
    bad = sorted(reuse - set(LLM_STAGES))
    if bad:
        print(f"ecolink: unknown stage(s) for --reuse: {', '.join(bad)}; choose from {', '.join(LLM_STAGES)}",
              file=sys.stderr)
        return 2
    out_dir = paper_dir(args.out, paper.slug)
    claims_path = out_dir / f"{paper.slug}.claims.json"
    prior, prior_info = {}, {}
    if reuse and claims_path.is_file():
        old = json.loads(claims_path.read_text(encoding="utf-8"))
        prior = {x["id"]: x for x in old.get("sentences", [])}
        prior_info = old.get("pipeline") or {}

    table_path = Path(args.doc_table) if args.doc_table else Path(args.out) / "docids.json"
    table = DocTable.load(table_path)
    table.register_corpus(corpus.load_index(Path(args.corpus)))
    pipe = extraction_pipeline(table, client, sentence_batch_size=args.sentence_batch_size,
                               workers=args.workers, progress=stderr_progress(paper.slug),
                               prior=prior, reuse=reuse, filter=args.filter,
                               extract_batch_size=args.extract_batch_size,
                               details=not args.no_details, details_batch_size=args.details_batch_size,
                               prior_info=prior_info,
                               lookup=None if args.offline else taxa.OLSLookup(Path(args.out) / "ncbitaxon_cache.json"))
    try:
        ctx = pipe.run(paper)
    except llm.LLMError as exc:
        print(f"\necolink: {exc}", file=sys.stderr)
        return 1
    table.save()

    out_dir.mkdir(parents=True, exist_ok=True)
    claims_path.write_text(json.dumps(intermediate.build(ctx), indent=1, ensure_ascii=False), encoding="utf-8")
    camo_path = out_dir / f"{paper.slug}.camo.yaml"
    camo_path.write_text(yaml.safe_dump(ctx.graph, sort_keys=False, allow_unicode=True), encoding="utf-8")

    sents = ctx.sentences
    print(f"{paper.slug} [{ctx.doc_id}]: {paper.title}")
    print(f"  pipeline stages: {', '.join(ctx.log)}")
    print(f"  {len(sents)} sentences, {sum(bool(s.citations) for s in sents)} with citations "
          f"({ctx.info.get('references', 0)} references, "
          f"{len(ctx.info.get('unresolved_citations', []))} unresolved citations)")
    if client is not None:
        verdicts = [llm.verdict_of(s.annotations.get("causal")) for s in sents]
        print(f"  causal: {verdicts.count('yes')} yes, {verdicts.count('maybe')} maybe, "
              f"{verdicts.count('no')} no, {verdicts.count(None)} failed{_reused(ctx, 'causal')}")
        judged = [s.annotations["filter"] for s in sents if "filter" in s.annotations]
    if client is not None and args.filter:
        kept = [f for f in judged if f.get("keep") is True]
        rejected = Counter(f["reason"] for f in judged if f.get("keep") is False)
        sources = Counter(f.get("source") for f in kept)
        print(f"  filter: {len(kept)} kept, {sum(rejected.values())} rejected"
              + (f" ({', '.join(f'{k} {v}' for k, v in rejected.most_common())})" if rejected else "")
              + f", {sum(1 for f in judged if f.get('keep') is None)} failed{_reused(ctx, 'filter')}")
        print("  kept by source: " + ", ".join(f"{k} {sources.get(k, 0)}" for k in llm.SOURCES))
    if client is not None:
        results = [s.annotations["extract"] for s in sents if "extract" in s.annotations]
        claims = [c for r in results for c in r.get("claims") or []]
        by_source = Counter(c.get("source") for c in claims)
        empty = sum(1 for r in results if r.get("claims") == [])
        failed = sum(1 for r in results if r.get("claims") is None)
        print(f"  extract: {len(claims)} claims from {len(results)} sentences "
              f"({empty} with none, {failed} failed){_reused(ctx, 'extract')}; by source: "
              + ", ".join(f"{k} {by_source.get(k, 0)}" for k in llm.SOURCES))
    card = ctx.info.get("card")
    if card is not None:
        design = (card.get("card") or {}).get("study_design")
        print(f"  card: study design {design or 'not found'}"
              + (" (failed)" if card.get("card") is None else "") + _reused(ctx, "card"))
    det = ctx.info.get("details")
    if det is not None:
        with_mediator = sum(1 for c in sentence_claims(ctx.sentences) if (c.get("details") or {}).get("mediator"))
        failed = sum(1 for s in ctx.sentences if (s.annotations.get("details") or {}).get("error"))
        print(f"  details: {det['claims_with_details']} of {det['claims']} this_study claims "
              f"({with_mediator} with a mechanism), {failed} sentences failed{_reused(ctx, 'details')}")
    onto = ctx.info.get("ontology")
    if onto is not None:
        sp = onto["species"]
        print(f"  species: {len(sp)} ({sum(1 for x in sp if x['curie'])} with NCBITaxon IDs"
              + ("" if onto["lookup"] else ", lookup off") + ")"
              + (f"; {onto['grounded']} of {len(onto['entities'])} entity names grounded"
                 if "entities" in onto else ""))
    print(f"  graph: {len(ctx.graph['nodes'])} nodes, {len(ctx.graph['edges'])} edges"
          + (" (this_study claims only)" if "build" in ctx.info else ""))
    for p in (claims_path, camo_path, table_path):
        print(f"  wrote {p}")
    return 0


def _reused(ctx, stage: str) -> str:
    n = ctx.info.get(stage, {}).get("reused", 0)
    return f" ({n} reused)" if n else ""


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ecolink", description=__doc__)
    parser.add_argument("--version", action="version", version=f"ecolink {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("graph", help="build a CAMO causal graph for a paper and render it")
    g.add_argument("paper", help="paper path, filename or slug, e.g. 2F76GVEE or corpus/2F76GVEE.md")
    g.add_argument("--corpus", default=str(corpus.DEFAULT_CORPUS), help="corpus directory (default: ./corpus)")
    g.add_argument("-o", "--out", default="out", help="output root; files go to <out>/<slug>/ (default: ./out)")
    g.add_argument(
        "-f", "--format", default="yaml,svg,png,html",
        help=f"comma-separated outputs from {{{','.join(FORMATS)}}} (default: all)",
    )
    g.add_argument("--open", action="store_true", help="open the result (HTML if produced) with xdg-open")
    g.add_argument("--annotations", default=str(annotations.DEFAULT_DIR),
                   help="reference annotations dir with gold/ and silver/ (default: ./annotations)")
    g.set_defaults(func=cmd_graph)

    r = sub.add_parser("run", help="run the extraction pipeline on a paper (no rendering)")
    r.add_argument("paper", help="paper path, filename or slug")
    r.add_argument("--corpus", default=str(corpus.DEFAULT_CORPUS), help="corpus directory (default: ./corpus)")
    r.add_argument("-o", "--out", default="out",
                   help="output root; files go to <out>/<slug>/, the doc table to <out>/docids.json "
                        "(default: ./out)")
    r.add_argument("--sentence-batch-size", type=positive_int, default=12,
                   help="sentences per LLM request (default: 12)")
    r.add_argument("--offline", action="store_true",
                   help="don't look species up in NCBITaxon (OLS4); cached answers are not used either")
    r.add_argument("--details-batch-size", type=positive_int, default=4,
                   help="sentences per details request (default 4)")
    r.add_argument("--no-details", action="store_true",
                   help="skip the study card and details stage (no mechanism or evidence in CAMO)")
    r.add_argument("--extract-batch-size", type=positive_int, default=6,
                   help="sentences per request in the extract stage (default: 6; replies are long)")
    r.add_argument("--workers", type=positive_int, default=4, help="concurrent LLM requests (default: 4)")
    r.add_argument("--provider", default=None, choices=("brine", "regolo", "openrouter"),
                   help="LLM endpoint (default: $ECOLINK_PROVIDER or brine); regolo needs REGOLO_API_KEY")
    r.add_argument("--model", default=None,
                   help=f"model name (default: $BRINE_MODEL or {llm.DEFAULT_MODEL} on brine, "
                        f"$REGOLO_MODEL or {llm.REGOLO_MODEL} on regolo)")
    r.add_argument("--thinking", action="store_true", help="let Qwen3 think before answering (slower)")
    r.add_argument("--doc-table", default=None, help="document-ID table (default: <out>/docids.json)")
    r.add_argument("--no-llm", action="store_true", help="preprocessing only: skip the LLM stages")
    r.add_argument("--filter", action="store_true",
                   help="also run the stage-2 filter (experimental, off by default: TODO)")
    r.add_argument("--reuse", default="", metavar="STAGES",
                   help=f"comma-separated LLM stages ({','.join(LLM_STAGES)}) whose results are taken from "
                        "the existing claims file instead of re-run, e.g. --reuse causal to re-run only the "
                        "later stages. Sentences whose text changed, or that failed before, are re-run.")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("score", help="score runs against reference annotations (edge level, same sentence)")
    s.add_argument("paper", nargs="?", help="paper slug (default: every paper with a reference and a run)")
    s.add_argument("--corpus", default=str(corpus.DEFAULT_CORPUS), help="corpus directory (default: ./corpus)")
    s.add_argument("-o", "--out", default="out", help="output root with <slug>/<slug>.claims.json (default: ./out)")
    s.add_argument("--annotations", default=str(annotations.DEFAULT_DIR),
                   help="reference annotations dir with gold/ and silver/ (default: ./annotations)")
    s.add_argument("-v", "--verbose", action="store_true", help="per-finding edges (+ matched, - missed, ? extra)")
    s.add_argument("--json", default=None, help="also write the summaries to this JSON file")
    s.set_defaults(func=cmd_score)

    h = sub.add_parser("hand-annotate",
                       help="write an HTML form for annotating a paper by hand; it builds the gold YAML")
    h.add_argument("paper", help="paper path, filename or slug")
    h.add_argument("--corpus", default=str(corpus.DEFAULT_CORPUS), help="corpus directory (default: ./corpus)")
    h.add_argument("-o", "--out", default="out",
                   help="output root; the form goes to <out>/<slug>/<slug>.annotate.html (default: ./out)")
    h.add_argument("--annotations", default=str(annotations.DEFAULT_DIR),
                   help="annotations dir; an existing gold/<slug>.yaml is loaded into the form (default: ./annotations)")
    h.add_argument("--resume", default=None, help="load this YAML (written by the form) instead of the gold file")
    h.add_argument("--fresh", action="store_true", help="start empty even if a gold file exists")
    h.add_argument("--annotator", default="", help="your name or initials, recorded on every edge")
    h.add_argument("--no-open", action="store_true", help="don't open the form in the browser")
    h.set_defaults(func=cmd_hand_annotate)
    return parser


def cmd_hand_annotate(args: argparse.Namespace) -> int:
    from ecolink import annotate

    try:
        paper = corpus.load(args.paper, Path(args.corpus))
    except corpus.PaperNotFound as exc:
        print(f"ecolink: {exc}", file=sys.stderr)
        return 2
    table = DocTable.load(Path(args.out) / "docids.json")  # same doc IDs, so the same sentence IDs as `run`
    table.register_corpus(corpus.load_index(Path(args.corpus)))
    sents = annotate.sentences(paper, table)
    table.save()
    resume = Path(args.resume) if args.resume else Path(args.annotations) / "gold" / f"{paper.slug}.yaml"
    findings = []
    if args.resume and not resume.is_file():
        print(f"ecolink: no such file: {resume}", file=sys.stderr)
        return 2
    if resume.is_file() and not args.fresh:
        findings = annotate.load_findings(resume)
    out_dir = paper_dir(args.out, paper.slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    page = out_dir / f"{paper.slug}.annotate.html"
    page.write_text(annotate.render_form(paper, sents, findings, args.annotator), encoding="utf-8")
    print(f"{paper.slug}: {paper.title}")
    print(f"  {len(sents)} sentences" + (f"; loaded {len(findings)} annotated sentences from {resume}" if findings else ""))
    print(f"  wrote {page}")
    print(f"  save the YAML from the bottom of the page as {Path(args.annotations) / 'gold' / (paper.slug + '.yaml')}")
    if not args.no_open:
        subprocess.Popen(["xdg-open", str(page)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    root = Path(args.annotations)
    if args.paper:
        slugs = [corpus.load(args.paper, Path(args.corpus)).slug]
    else:  # every paper with a reference and a run
        slugs = sorted({p.stem for kind in annotations.KINDS for p in (root / kind).glob("*.yaml")})
    results = {}
    for slug in slugs:
        claims_path = paper_dir(args.out, slug) / f"{slug}.claims.json"
        if not claims_path.is_file():
            print(f"{slug}: no run output ({claims_path}); run `ecolink run {slug}` first")
            continue
        sc = score.score(slug, claims_path, root)
        if sc is None:
            print(f"{slug}: no reference in {root}/gold or {root}/silver")
            continue
        print(f"{slug}: " + score.report(sc, verbose=args.verbose))
        results[slug] = sc.summary()
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0 if results else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
