"""Run the extract stage with replies written outside the pipeline (e.g. by Claude subagents).

Two steps, same sentences and batches as a stored Qwen run (its stage-1 verdicts are reused):

  dump    write the exact extract requests the pipeline would send for <slug>:
            <work>/<slug>/system.txt, schema.json, batch_NN.txt (user message),
            batch_NN.ids (sentence IDs in the batch); replies go in batch_NN.reply.json
  replay  run the pipeline (stage 1 reused, extract answered from the reply files,
          then ground + graph) and write <out>/<slug>/<slug>.claims.json and .camo.yaml.
          A missing or invalid reply fails its sentences (reported), as a Brine error would.

Usage (ecolink root):
  uv run python tools/claude_extract.py dump   <slug> --prior <claims.json> --work <dir>
  uv run python tools/claude_extract.py check  <slug> --work <dir>
  uv run python tools/claude_extract.py replay <slug> --prior <claims.json> --work <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from ecolink import corpus, intermediate, llm, pipeline, taxa
from ecolink.doctable import DocTable

ROOT = Path(__file__).resolve().parent.parent
MODEL = "claude-opus-5-5 (Claude subagent, replayed)"


def _key(user: str) -> str:
    return hashlib.sha256(user.encode("utf-8")).hexdigest()


class _Recorder:
    """Answers nothing (every batch fails); used only to capture the prompts in order."""

    model = "recorder"

    def complete(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        raise llm.LLMUnavailable("recording only")


class ReplayClient:
    """Answers extract requests from batch_NN.reply.json files, matched by the exact user message."""

    def __init__(self, work: Path) -> None:
        self.model = MODEL
        self.replies: dict[str, str] = {}
        for prompt in sorted(work.glob("batch_*.txt")):
            reply = prompt.with_name(prompt.stem + ".reply.json")
            if reply.is_file():
                self.replies[_key(prompt.read_text(encoding="utf-8"))] = reply.read_text(encoding="utf-8")

    def complete(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        if system == llm.EXTRACT_SYSTEM and _key(user) in self.replies:
            return self.replies[_key(user)]
        raise llm.LLMUnavailable("no stored reply for this request")


def _pipeline(client: Any, prior_path: Path, out_root: Path, lookup: bool) -> pipeline.Pipeline:
    prior = {x["id"]: x for x in json.loads(prior_path.read_text(encoding="utf-8")).get("sentences", [])}
    table = DocTable.load(ROOT / "out" / "docids.json")
    table.register_corpus(corpus.load_index(corpus.DEFAULT_CORPUS))
    return pipeline.extraction_pipeline(
        table, client, workers=1, prior=prior, reuse=frozenset({"causal"}), extract_batch_size=6,
        lookup=taxa.OLSLookup(ROOT / "out" / "ncbitaxon_cache.json") if lookup else None)


def dump(slug: str, prior: Path, work: Path) -> None:
    batches: list[tuple[list[str], str]] = []
    original = pipeline.ExtractClaims.prompt

    def recording_prompt(self: pipeline.ExtractClaims, ctx: pipeline.Context, batch: list) -> str:
        text = original(self, ctx, batch)
        batches.append(([s.id for s in batch], text))
        return text

    pipeline.ExtractClaims.prompt = recording_prompt  # type: ignore[method-assign]
    try:
        ctx = _pipeline(_Recorder(), prior, ROOT / "out", lookup=False).run(corpus.load(slug))
    finally:
        pipeline.ExtractClaims.prompt = original  # type: ignore[method-assign]
    assert ctx.info["causal"]["reused"] == ctx.info["causal"]["sentences"], "stage 1 was not fully reused"
    work.mkdir(parents=True, exist_ok=True)
    (work / "system.txt").write_text(llm.EXTRACT_SYSTEM, encoding="utf-8")
    (work / "schema.json").write_text(json.dumps(llm.EXTRACT_SCHEMA, indent=1), encoding="utf-8")
    for i, (ids, text) in enumerate(batches, 1):
        (work / f"batch_{i:02d}.txt").write_text(text, encoding="utf-8")
        (work / f"batch_{i:02d}.ids").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"{slug}: {len(batches)} batches, {sum(len(i) for i, _ in batches)} sentences -> {work}")


def check(work: Path) -> int:
    bad = 0
    for prompt in sorted(work.glob("batch_*.txt")):
        n = len(prompt.with_suffix(".ids").read_text().split())
        reply = prompt.with_name(prompt.stem + ".reply.json")
        try:
            got = llm.parse_extract_reply(reply.read_text(encoding="utf-8"), n)
            dropped = sum(r["dropped"] for r in got)
            print(f"  {prompt.stem}: ok, {sum(len(r['claims']) for r in got)} claims"
                  + (f", {dropped} dropped" if dropped else ""))
        except (OSError, ValueError) as exc:
            bad += 1
            print(f"  {prompt.stem}: BAD ({exc})")
    return bad


def replay(slug: str, prior: Path, work: Path, out: Path) -> None:
    client = ReplayClient(work)
    ctx = _pipeline(client, prior, out, lookup=True).run(corpus.load(slug))
    d = out / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.claims.json").write_text(json.dumps(intermediate.build(ctx), indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    (d / f"{slug}.camo.yaml").write_text(yaml.safe_dump(ctx.graph, sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")
    ex: list[dict[str, Any]] = [e for s in ctx.sentences if (e := s.annotations.get("extract")) is not None]
    failed = sum(1 for e in ex if e.get("claims") is None)
    claims = [c for e in ex for c in e.get("claims") or []]
    by_source: dict[str, int] = {}
    for c in claims:
        by_source[str(c.get("source"))] = by_source.get(str(c.get("source")), 0) + 1
    print(f"{slug}: {len(claims)} claims from {len(ex)} sentences ({failed} failed); by source {by_source}; "
          f"graph {len(ctx.graph['nodes'])} nodes, {len(ctx.graph['edges'])} edges -> {d}")


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("step", choices=("dump", "check", "replay"))
    ap.add_argument("slug")
    ap.add_argument("--prior", type=Path, help="claims.json whose stage-1 verdicts are reused")
    ap.add_argument("--work", type=Path, required=True, help="folder for requests and replies (per paper)")
    ap.add_argument("--out", type=Path, help="output root for replay")
    a = ap.parse_args()
    if a.step == "dump":
        dump(a.slug, a.prior, a.work)
    elif a.step == "check":
        return 1 if check(a.work) else 0
    else:
        replay(a.slug, a.prior, a.work, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
