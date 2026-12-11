"""Write results/<design>.md: every stored run of a design, scored with every scorer.

Usage (ecolink root):
  uv run --with numpy --with scipy python tools/make_results.py           # score + write
  uv run --with numpy --with scipy python tools/make_results.py --copy    # first copy the runs in

--copy copies each run's <slug>.claims.json and <slug>.camo.yaml from where it was made
(out/ or ~/.hermes/cache/scratch, which is pruned) into results/runs/<design>/<slug>/;
scoring always reads those copies, so results can be regenerated later.

Scorers:
  ecolink edge      `ecolink score` (src/ecolink/score.py): same sentence, edge level, word matching
  ecoweaver         tools/scorer_ecoweaver.py, standard and same-sentence views, with qwen3-embed
                    embeddings (Brine, cached) and with word overlap only (--no-embeddings)
  birdOfPray        tools/scorer_birdofpray.py: document level (any sentence), gated levels
                    loose / standard / strict, raw (edges as annotated) and collapse (repeats merged)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import scorer_birdofpray as bop  # noqa: E402
import scorer_ecoweaver as ew  # noqa: E402

from ecolink import annotations, score  # noqa: E402

SCRATCH = Path.home() / ".hermes/cache/scratch"
RESULTS = ROOT / "results"

# name -> (what it is, {slug: run dir holding <slug>/<slug>.claims.json})
DESIGNS: dict[str, tuple[str, dict[str, Path]]] = {
    "extract-v1": (
        "Qwen3.8-27B. Extract prompt v1 (before the amount/condition/compared_to fields).\n"
        "Snapshot taken before the v2 change (2026-12-09); prompt in scratch/llm_extract_v1.py.",
        {"YKQQZV93": SCRATCH / "extract_v1", "2F76GVEE": SCRATCH / "extract_v1"}),
    "baseline": (
        "Qwen3.8-27B. Extract prompt v2 (amount/condition/compared_to, bare entity rule).\n"
        "Built on the scratch/end-to-end branch (has the details stage); the reference point\n"
        "for every later extract change. Stored in out/ (2026-12-10 00:06).",
        {"YKQQZV93": ROOT / "out", "2F76GVEE": ROOT / "out"}),
    "compact": (
        "Qwen3.8-27B. Baseline with compact extract replies (optional JSON keys left out,\n"
        "one-line JSON). Tried for speed; no clear speedup, extract went back to v2.",
        {"YKQQZV93": SCRATCH / "eco_compact"}),
    "deepseek": (
        "DeepSeek-V4-Flash-0731 for every stage (stage 1 from an earlier DeepSeek run, reused),\n"
        "extract and details one sentence per request. Model comparison; labels every claim\n"
        "this_study.",
        {"YKQQZV93": SCRATCH / "eco_ds"}),
    "filter": (
        "Baseline run plus the stage-2 filter (basic committed filter prompt), only the\n"
        "filter re-run. Filter is parked (off by default).",
        {"YKQQZV93": SCRATCH / "eco_filt"}),
    "list-rule": (
        "Qwen3.8-27B. Baseline (v2) + list-splitting rule in the extract prompt (one claim per\n"
        "listed item). DROPPED: no recall gain, lower precision.",
        {"YKQQZV93": SCRATCH / "eco_lists", "2F76GVEE": SCRATCH / "eco_lists"}),
    "attribute-rule": (
        "Qwen3.8-27B. Baseline (v2) + attribute rule in the extract prompt (attribute only if the\n"
        "sentence names it, never generic words like abundance/level). Current src/ecolink/llm.py\n"
        "(uncommitted); copy in scratch/llm_at_4CB9X9XE_run.py. 4CB9X9XE is a full fresh run\n"
        "(stage 1 too); the other two reuse the baseline stage 1. Keep/drop undecided.",
        {"YKQQZV93": SCRATCH / "eco_attr", "2F76GVEE": SCRATCH / "eco_attr", "4CB9X9XE": ROOT / "out",
         **{p: SCRATCH / "eco_attr" for p in ("3KPITIV3", "6HKWT4QG", "ITXNQ843")}}),
    "claude-extract": (
        "Claude (claude-opus-5-5) as the extract model instead of Qwen; everything else identical\n"
        "to attribute-rule (same prompt text, same stage-1 verdicts reused, same 6-sentence\n"
        "batches). Each batch was answered by a separate Claude subagent that saw only the system\n"
        "prompt, the batch and the JSON schema, then replayed through the pipeline\n"
        "(tools/claude_extract.py; requests/replies in scratch/claude_extract/). Differences from\n"
        "the Qwen call: Claude may reason before answering (Qwen thinking off), and no constrained\n"
        "decoding (replies checked against the schema instead). Compare with attribute-rule.",
        {p: SCRATCH / "eco_claude" for p in ("YKQQZV93", "2F76GVEE", "4CB9X9XE", "3KPITIV3", "6HKWT4QG", "ITXNQ843")}),
    "levels-qwen": (
        "Qwen3.8-27B. attribute-rule + dose splitting by levels: the model gives each claim once with\n"
        "`levels` (every way the sentence lists the cause's levels); code (llm.split_levels) splits on\n"
        "the shortest list, and a lone list of numbers does not split. See notes/OPEN_ISSUES.md 1.\n"
        "Shaped on Murphy gold (f21, f22). Prompt + code copy: scratch/llm_levels_qwen_run.py.\n"
        "Stage 1 reused from attribute-rule. Compare with attribute-rule.",
        {p: SCRATCH / "eco_levels" for p in ("YKQQZV93", "2F76GVEE", "4CB9X9XE", "3KPITIV3", "6HKWT4QG", "ITXNQ843")}),
    "levels-claude": (
        "Claude subagents (as claude-extract) on the levels prompt and split code; same stage 1 and\n"
        "batches. Compare with claude-extract (one Claude run each; Murphy shows ~1-2 edges of\n"
        "run-to-run variation). Requests/replies: scratch/claude_extract_levels/.",
        {p: SCRATCH / "eco_claude_levels" for p in ("YKQQZV93", "2F76GVEE", "4CB9X9XE", "3KPITIV3", "6HKWT4QG",
                                                     "ITXNQ843")}),
    "details-qwen": (
        "levels-qwen (stage 1 and extract reused) + the study card and details stage, run on\n"
        "Qwen3.8-27B through OpenRouter (--provider openrouter). Details fill mechanism, evidence type,\n"
        "comparator type, dose level, statistics, scope and accounts. Same claims as levels-qwen, so only\n"
        "partial credit should move. Compare with levels-qwen.",
        {p: SCRATCH / "eco_details" for p in ("YKQQZV93", "2F76GVEE", "4CB9X9XE", "3KPITIV3")}),
    "species-claude": (
        "Claude subagents (as levels-claude) on the levels prompt plus the species list: a species\n"
        "stage now runs before stage 1 and the extract prompt starts with the paper's species (full\n"
        "name + abbreviation, \"write its full name as listed\"). Prompt: results/prompts/\n"
        "llm_species_legend.py; system prompt and batches identical to levels-claude, only the species\n"
        "block added. Stage 1 reused. Compare with levels-claude. Requests/replies:\n"
        "scratch/claude_extract_species/.",
        {p: SCRATCH / "eco_claude_species" for p in ("YKQQZV93", "2F76GVEE", "4CB9X9XE")}),
    "regolo-full": (
        "Whole pipeline live on Regolo (Qwen3.8-27B): procedural stage-1 rule, extract with species\n"
        "list, card + details with the optional CAMO keys. See results/regolo-full-notes.md.",
        {"YKQQZV93": SCRATCH / "eco_regolo_full"}),
    "regolo-nospecies": (
        "regolo-full's stage 1, extract without the species list (details off). Control for the\n"
        "species-list loss on Qwen. See results/regolo-full-notes.md.",
        {"YKQQZV93": SCRATCH / "eco_regolo_C"}),
}

PAPERS = {
    "YKQQZV93": "Murphy 2005, gold (human)",
    "2F76GVEE": "ecoweaver silver (machine-made, not claim-reviewed)",
    "4CB9X9XE": "ecoweaver silver (machine-made, claim-reviewed)",
    "3KPITIV3": "ecoweaver silver (machine-made, claim-reviewed)",
    "6HKWT4QG": "ecoweaver silver (machine-made, claim-reviewed)",
    "ITXNQ843": "ecoweaver silver (machine-made, claim-reviewed)",
}


def copy_runs() -> None:
    for design, (_, runs) in DESIGNS.items():
        for slug, src in runs.items():
            if not (src / slug / f"{slug}.camo.yaml").is_file():
                continue  # run not made yet
            dst = RESULTS / "runs" / design / slug
            dst.mkdir(parents=True, exist_ok=True)
            for ext in ("claims.json", "camo.yaml"):
                shutil.copy2(src / slug / f"{slug}.{ext}", dst / f"{slug}.{ext}")


def ecoweaver(ref: Path, pred: Path, slug: str, embeddings: bool) -> dict:
    G, P = ew.load_file(ref, slug), ew.load_file(pred, slug)
    return ew.summarise([ew.score_doc(slug, G, P, ew.Similarity(use_embeddings=embeddings))])


def _ew_row(label: str, block: dict, gold: int, pred: int) -> str:
    cm, pc = block["claim_match"], block["partial_credit"]
    tp = round(cm["recall"] * gold)
    return (f"    {label:24} R {tp}/{gold} = {cm['recall']:.2f}  P {tp}/{pred} = {cm['precision']:.2f}"
            f"  F1 {cm['f1']:.2f}   partial-credit F1 {pc['f1']:.2f}")


def paper_block(design: str, slug: str) -> tuple[list[str], dict]:
    run = RESULTS / "runs" / design / slug
    found = annotations.find_reference(slug, ROOT / "annotations")
    assert found, f"no reference for {slug}"
    kind, ref = found
    sc = score.score(slug, run / f"{slug}.claims.json", ROOT / "annotations")
    assert sc
    s = sc.summary()
    stages = (json.loads((run / f"{slug}.claims.json").read_text()).get("pipeline") or {}).get("stages") or []
    lines = [
        f"{slug}  ({PAPERS.get(slug, kind)}; reference {ref.relative_to(ROOT)})",
        f"  stage 1: {s['sentences_yes']} of {s['findings']} reference sentences yes;"
        f" details stage: {'yes' if 'details' in stages else 'no (partial credit not comparable)'}",
        "  ecolink edge scorer (same sentence, word matching):",
        f"    recall    {s['matched']}/{s['reference_edges']} = {s['recall']:.2f}",
        f"    precision {s['matched']}/{s['run_edges_on_reference_sentences']} = {s['precision']:.2f}"
        "   (run edges on reference sentences only)",
        f"    change agrees {s['change_agreement']}, negation agrees {s['negation_agreement']}",
    ]
    row = {"ours": f"{s['matched']}/{s['reference_edges']} {s['recall']:.2f} / {s['precision']:.2f}"}
    for emb in (True, False):
        e = ecoweaver(ref, run / f"{slug}.camo.yaml", slug, emb)
        lines.append(f"  ecoweaver scorer, {'embeddings' if emb else 'words only'}:")
        lines.append(_ew_row("standard (any sentence)", e, e["gold_edges"], e["pred_edges"]))
        ss = e["same_sentence"]
        lines.append(_ew_row("same-sentence", ss, e["gold_edges"], ss["pred_edges_on_reference_sentences"]))
        if emb:
            cm = ss["claim_match"]
            row["ew_same"] = f"{cm['recall']:.2f} / {cm['precision']:.2f} / {cm['f1']:.2f}"
            cm = e["claim_match"]
            row["ew_std"] = f"{cm['recall']:.2f} / {cm['precision']:.2f} / {cm['f1']:.2f}"
    b = bop.summary(bop.score_files(ref, run / f"{slug}.camo.yaml", slug))
    lines.append("  birdOfPray scorer (document level, any sentence; gated levels):")
    for mode in ("raw", "collapse"):
        m = b[mode]
        lines.append(f"    {mode} ({m['gold_edges']} reference / {m['pred_edges']} run edges):")
        for lv in ("loose", "standard", "strict"):
            x = m[lv]
            lines.append(f"      {lv:9} R {x['tp']}/{m['gold_edges']} = {x['recall']:.2f}"
                         f"  P {x['tp']}/{m['pred_edges']} = {x['precision']:.2f}  F1 {x['f1']:.2f}")
    x = b["raw"]["standard"]
    row["bop"] = f"{x['recall']:.2f} / {x['precision']:.2f} / {x['f1']:.2f}"
    return lines, row


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--copy", action="store_true", help="copy runs into results/runs first")
    a = ap.parse_args()
    if a.copy:
        copy_runs()
    table: list[tuple[str, str, dict]] = []
    for design, (about, runs) in DESIGNS.items():
        out = [f"Design: {design}", "=" * (8 + len(design)), "", about, "",
               f"Runs: results/runs/{design}/<slug>/ (claims.json + camo.yaml). "
               "Regenerate: tools/make_results.py", ""]
        done = [s for s in runs if (RESULTS / "runs" / design / s / f"{s}.camo.yaml").is_file()]
        if not done:
            continue
        for slug in done:
            lines, row = paper_block(design, slug)
            out += lines + [""]
            table.append((design, slug, row))
            print(f"{design} {slug} done", flush=True)
        (RESULTS / f"{design}.md").write_text("\n".join(out), encoding="utf-8")
    index = ["Results by design", "=================", "",
             "One file per design (<design>.md) with every scorer. Summary below:",
             "  ours      = ecolink edge scorer: matched/reference edges, recall / precision",
             "  ew same   = ecoweaver same-sentence, embeddings: R / P / F1",
             "  ew any    = ecoweaver standard (edges paired across sentences), embeddings: R / P / F1",
             "  bop std   = birdOfPray standard level, raw mode (edges paired across sentences): R / P / F1",
             "Silver references are machine-made: their scores are agreement with Claude, not accuracy.",
             "Generated by tools/make_results.py.", ""]
    for slug in PAPERS:
        index.append(f"{slug}  {PAPERS[slug]}")
        index.append(f"  {'design':16} {'ours':22} {'ew same':20} {'ew any':20} {'bop std':20}")
        for design, s, row in table:
            if s == slug:
                index.append(f"  {design:16} {row['ours']:22} {row['ew_same']:20} {row['ew_std']:20} {row['bop']:20}")
        index.append("")
    (RESULTS / "README.md").write_text("\n".join(index), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
