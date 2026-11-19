"""Load CAMO files (interstitial per-finding graphs or a single CausalGraph) into flat edge records."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class EdgeRec:
    doc: str
    edge: Dict
    subj: Dict
    obj: Dict
    sentence: str = ""
    finding: str = ""
    mediators: List[Dict] = field(default_factory=list)

    @property
    def null(self) -> bool:
        return bool(self.edge.get("negated")) or self.edge.get("causal_language") == "no_relationship"


def _graphs(data: Dict):
    """Yield (finding_id, sentence, graph) whatever the layout."""
    if isinstance(data, dict) and "graphs" in data:
        for g in data["graphs"]:
            yield g.get("finding_id", ""), g.get("sentence", ""), g["graph"]
    elif isinstance(data, dict) and "edges" in data:
        yield "", "", data
    else:
        raise ValueError("not a CAMO file: expected 'graphs' or 'edges'")


def load_file(path: Path, doc: Optional[str] = None) -> List[EdgeRec]:
    data = yaml.safe_load(Path(path).read_text())
    doc = doc or Path(path).name.split(".")[0]
    out: List[EdgeRec] = []
    for fid, sentence, g in _graphs(data):
        nodes = {n["id"]: n for n in g.get("nodes") or []}
        for e in g.get("edges") or []:
            s, o = nodes.get(e.get("subject")), nodes.get(e.get("object"))
            if s is None or o is None:
                continue
            meds = [nodes[m] for m in (e.get("mediation") or {}).get("mediator_node_ids", []) if m in nodes]
            sent = sentence or e.get("original_sentence") or " ".join(
                sp.get("text", "") for sp in (e.get("source_spans") or []))
            out.append(EdgeRec(doc, e, s, o, sent, fid, meds))
    return out


def load_dir(path: Path, pattern: str = "*.yaml") -> Dict[str, List[EdgeRec]]:
    """One entry per document. Prediction dirs hold ``<slug>.yaml``; merged graphs (``*.graph.yaml``) are skipped."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.glob(pattern) if not p.name.endswith(".graph.yaml"))
    return {f.name.split(".")[0]: load_file(f) for f in files}
