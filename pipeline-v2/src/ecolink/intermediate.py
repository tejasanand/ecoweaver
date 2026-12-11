"""The intermediate claims file (`<slug>.claims.json`).

This is the pipeline's working format, written before anything is projected
into CAMO. It keeps every sentence with its ID, its citations and each LLM
stage's raw verdict, so later stages, scoring and debugging can all work from
it without re-running the model. CAMO is a lossy projection of this file.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ecolink import __version__
from ecolink.pipeline import Context, sentence_claims

FORMAT = "ecolink-claims"
FORMAT_VERSION = 2  # 2: claims list filled by the extract stage


def build(ctx: Context) -> dict[str, Any]:
    meta = ctx.paper.metadata
    sections = ctx.cleaned.sections if ctx.cleaned else []
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ecolink_version": __version__,
        "document": {
            "doc_id": ctx.doc_id,
            "slug": ctx.paper.slug,
            "path": str(ctx.paper.path),
            "title": ctx.paper.title,
            "doi": meta.get("doi") or None,
            "year": meta.get("year") or None,
        },
        "pipeline": {"stages": list(ctx.log), **ctx.info},
        "sections": [{"number": s.number, "title": s.title, "kind": s.kind, "sentences": sum(
            1 for x in ctx.sentences if x.section == s.number)} for s in sections],
        "sentences": [
            {
                "id": s.id,
                "section": s.section,
                "index": s.index,
                "text": s.text,
                "citations": s.citations,
                "ends_with_citation": s.ends_with_citation,
                **s.annotations,
            }
            for s in ctx.sentences
        ],
        # Flat view of every extracted claim (also stored per sentence under "extract"),
        # including cited_work/background ones that are not in the CAMO graph.
        "claims": [{k: v for k, v in c.items() if k != "sentence"} for c in sentence_claims(ctx.sentences)],
    }
