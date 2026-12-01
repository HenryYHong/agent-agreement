"""Item-bootstrap 95% intervals for the top-10 panel numbers, original vs corrected keys."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd.data import load
from dd.metrics import auroc

spec = importlib.util.spec_from_file_location("e1c", Path(__file__).with_name("e1_corrected.py"))
e1c = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1c)
ROOT = Path(__file__).resolve().parent.parent


def metrics(share, ok):
    unan = share == 1
    return dict(silent_share=((unan & ~ok).sum() / max((~ok).sum(), 1)),
                error_when_unanimous=(~ok[unan]).mean() if unan.any() else 0.0,
                auroc=auroc(share, ok), accuracy=ok.mean())


def main(source="judges", reps=2000):
    d = load("mmlu_pro")
    C, A, g = d["correct"], d["answers"], d["gold"]
    top = np.argsort(-C.mean(0))[:10]
    gold_c, keep, _ = e1c.corrected_labels(d, source)
    rng = np.random.default_rng(0)
    out = {}
    for name, (gg, kk) in {"original": (g, np.ones(len(g), bool)), "corrected": (gold_c, keep)}.items():
        share, ok = dep.panel_outcomes(A[kk][:, top], gg[kk])
        point = metrics(share, ok)
        boots = [metrics(share[i], ok[i]) for i in (rng.integers(0, len(share), len(share)) for _ in range(reps))]
        out[name] = {k: dict(value=float(v), ci=[float(np.percentile([b[k] for b in boots], 2.5)),
                                                 float(np.percentile([b[k] for b in boots], 97.5))])
                     for k, v in point.items()}
    (ROOT / f"results/e1_bootstrap_{source}.json").write_text(json.dumps(out, indent=1))
    for name, r in out.items():
        print(name, {k: f"{v['value']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" for k, v in r.items()})


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "judges")
