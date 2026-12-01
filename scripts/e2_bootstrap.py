"""Paired item bootstrap for the debate and blind-sampling contrasts in the Claude panels (E2).

Uses the per-item votes of e2_analyze.py. Each resample draws items with replacement and recomputes
every panel's silent share (share of its errors made unanimously) on the same items, so the
differences are paired. Contrasts:
  debate      mixed panel after debate minus mixed blind
  vs_pool9    mixed after debate minus the 9 blind answers pooled
  opus_mixed  Opus x3 blind minus mixed blind
Also counts the items debate turns from split to unanimous (and how many of those end wrong), and an exact two-sided binomial test of debate's fixed vs broken items on the mixed panel.
Label sets: judges (271 items), original keys on the same 271, original keys on all 295.
Writes results/e2_bootstrap.json.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

spec = importlib.util.spec_from_file_location("e2a", Path(__file__).with_name("e2_analyze.py"))
e2a = importlib.util.module_from_spec(spec); spec.loader.exec_module(e2a)
ROOT = Path(__file__).resolve().parent.parent
REPS = 2000


def silent(share, ok):
    return ((share == 1) & ~ok).sum() / max((~ok).sum(), 1)


def item_ids(runs, dropped):
    ids = json.loads((e2a.E2 / "items.json").read_text()) + json.loads((e2a.E2 / "hard_items.json").read_text())
    return [i for i in ids if i in runs and i not in dropped]


def contrasts(runs, gold, ids):
    mixed = e2a.summarize(ids, runs, gold, "mixed")
    opus = e2a.summarize(ids, runs, gold, "same-opus")
    p9 = e2a.pooled9(ids, runs, gold)
    panels = {"mixed_pre": (mixed["pre_share"], mixed["pre_ok"]), "mixed_post": (mixed["post_share"], mixed["post_ok"]),
              "pool9": p9, "opus_pre": (opus["pre_share"], opus["pre_ok"])}

    def diffs(idx):
        s = {k: silent(sh[idx], ok[idx]) for k, (sh, ok) in panels.items()}
        return dict(debate=s["mixed_post"] - s["mixed_pre"], vs_pool9=s["mixed_post"] - s["pool9"],
                    opus_mixed=s["opus_pre"] - s["mixed_pre"])

    rng = np.random.default_rng(0)
    point = diffs(np.arange(len(ids)))
    boots = [diffs(rng.integers(0, len(ids), len(ids))) for _ in range(REPS)]
    fixed = int((~mixed["pre_ok"] & mixed["post_ok"]).sum())
    broke = int((mixed["pre_ok"] & ~mixed["post_ok"]).sum())
    return dict(n=len(ids),
                silent_share={k: float(silent(*v)) for k, v in panels.items()},
                errors={k: int((~v[1]).sum()) for k, v in panels.items()},
                silent_errors={k: int(((v[0] == 1) & ~v[1]).sum()) for k, v in panels.items()},
                **{k: dict(value=float(v), ci95=[float(np.percentile([b[k] for b in boots], 2.5)),
                                                 float(np.percentile([b[k] for b in boots], 97.5))],
                           share_of_resamples_le_0=float(np.mean([b[k] <= 0 for b in boots])))
                   for k, v in point.items()},
                mixed_fixed=fixed, mixed_broke=broke,
                split_to_unanimous=int(((mixed["pre_share"] < 1) & (mixed["post_share"] == 1)).sum()),
                split_to_unanimous_wrong=int(((mixed["pre_share"] < 1) & (mixed["post_share"] == 1) & ~mixed["post_ok"]).sum()), binom_p_two_sided=float(binomtest(fixed, fixed + broke, 0.5).pvalue))


def main():
    runs = e2a.load_runs(["", "_hard"])
    gold_j, dropped_j = e2a.gold_map("judges")
    gold_o, _ = e2a.gold_map("original")
    out = {"reps": REPS, "seed": 0,
           "judges_271": contrasts(runs, gold_j, item_ids(runs, dropped_j)),
           "original_271": contrasts(runs, gold_o, item_ids(runs, dropped_j)),
           "original_295": contrasts(runs, gold_o, item_ids(runs, set()))}
    (ROOT / "results/e2_bootstrap.json").write_text(json.dumps(out, indent=1))
    for name, r in out.items():
        if not isinstance(r, dict):
            continue
        print(f"== {name} (n={r['n']}) silent shares", {k: round(v, 3) for k, v in r["silent_share"].items()})
        for k in ("debate", "vs_pool9", "opus_mixed"):
            print(f"  {k:10s} {r[k]['value']:+.3f} [{r[k]['ci95'][0]:+.3f}, {r[k]['ci95'][1]:+.3f}]")
        print(f"  mixed fixed {r['mixed_fixed']} broke {r['mixed_broke']} binomial p {r['binom_p_two_sided']:.3f}")


if __name__ == "__main__":
    main()
