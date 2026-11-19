"""Score a run with the BirdOfPray Evidence Jam 2026 scorer (vendored, MIT; see third_party/birdofpray).

An independent cross-check of our own harness: same gold, their matching rules.
    .venv/bin/python tools/birdofpray_score.py runs/A_gold/YKQQZV93.yaml [data/gold/YKQQZV93.yaml]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "third_party" / "birdofpray"))
from dev.score.load import load_graph          # noqa: E402
from dev.score.metrics import score            # noqa: E402

pred = Path(sys.argv[1])
gold = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "data" / "gold" / f"{pred.name.split('.')[0]}.yaml"
doc = pred.name.split(".")[0]
G = load_graph(gold, doc)
Pg = load_graph(pred, doc)
res = score(G.edges_by_doc, G.findings_by_doc, Pg.edges_by_doc)
micro = res["modes"]["raw"]["micro"]
keep = {k: v for k, v in micro.items() if not isinstance(v, (list,)) }
print(json.dumps(keep, indent=1, default=str)[:3000])
