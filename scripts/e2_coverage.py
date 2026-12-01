"""One score per Claude panel setup: how much it can automate at a fixed risk.

For each setup (blind and post-debate panels, and 9 pooled blind samples) the escalation score is
vote share, with mean stated confidence of the plurality voters as a tie-breaker; "|vote-only" rows use
vote share alone. We report the
in-sample best coverage at 5% and 10% risk (an oracle, no guarantee) and the coverage that
learn-then-test certifies when the threshold is chosen on one half of the items and applied to the
other (200 random splits, delta = 0.1). With about 135 calibration items no threshold can be
certified at 2% (zero errors on at least 114 acted items would be needed), so 2% is not reported.

Run: python scripts/e2_coverage.py [--labels judges|original]
Writes results/e2_coverage_<labels>.json.
"""
import argparse
import collections
import importlib.util
import json
from pathlib import Path

import numpy as np

from dd.metrics import automation_at_risk
from scipy.stats import binom

from dd.risk_control import evaluate

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("e2a", ROOT / "scripts/e2_analyze.py")
e2a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2a)


def pooled9_conf(ids, runs, gold):
    share, ok, conf = [], [], []
    for iid in ids:
        turns = [t for cfg in ("same-opus", "same-sonnet", "same-fable") for t in runs[iid][cfg]["rounds"][0]]
        v = [t["answer"] or f"x{k}" for k, t in enumerate(turns)]
        c = collections.Counter(v)
        top = max(c.values())
        plurality = next(a for a in v if c[a] == top)
        cs = [t["confidence"] for t in turns if t["answer"] == plurality and t["confidence"] is not None]
        share.append(top / 9); ok.append(plurality == gold[iid]); conf.append(np.mean(cs) if cs else np.nan)
    return np.array(share), np.array(ok), np.array(conf)


def score_of(share, conf_pct):
    """Vote share, then confidence (0-100) as a tie-breaker worth less than one vote."""
    return share + 0.01 * np.nan_to_num(conf_pct, nan=50) / 100


CONF_CUTS = (100, 95, 90, 85, 80, 70, 60, 50, 0)


def grid(levels, with_conf):
    """Thresholds fixed before seeing data: each vote-share level, then (if used) confidence cut-offs within it."""
    cuts = CONF_CUTS if with_conf else (0,)
    return sorted({lv + 0.01 * c / 100 for lv in levels for c in cuts}, reverse=True)


def ltt_grid(score, ok, alpha, thresholds, delta=0.1):
    """Fixed-sequence learn-then-test over a pre-specified threshold grid, strictest first."""
    chosen = None
    for t in thresholds:
        acted = score >= t - 1e-12
        n = int(acted.sum())
        if n == 0:
            continue
        if binom.cdf(int((~ok[acted]).sum()), n, alpha) > delta:
            break
        chosen = t
    return chosen


def coverage(score, ok, thresholds, alphas=(0.05, 0.10), splits=200, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for a in alphas:
        covs, risks, cert = [], [], 0
        for _ in range(splits):
            perm = rng.permutation(len(ok))
            cal, test = perm[: len(ok) // 2], perm[len(ok) // 2:]
            t = ltt_grid(score[cal], ok[cal], a, thresholds)
            cert += t is not None
            c, r = evaluate(score[test], ok[test], None if t is None else t - 1e-12)
            covs.append(c); risks.append(r)
        out[f"{int(a * 100)}%"] = dict(oracle=float(automation_at_risk(score, ok, a)), ltt_mean_coverage=float(np.mean(covs)),
                                       ltt_certified_share=cert / splits, ltt_risk_exceeded=float(np.mean(np.array(risks) > a)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="judges", choices=["original", "judges"])
    args = ap.parse_args()
    runs = e2a.load_runs(["", "_hard"])
    gold, dropped = e2a.gold_map(args.labels)
    ids = [i for i in json.loads((e2a.E2 / "items.json").read_text()) + json.loads((e2a.E2 / "hard_items.json").read_text())
           if i in runs and i not in dropped]
    rep = {"labels": args.labels, "n": len(ids)}
    for cfg in ("mixed", "same-opus", "same-sonnet", "same-fable"):
        s = e2a.summarize(ids, runs, gold, cfg)
        for rnd in ("pre", "post"):
            sc = score_of(s[f"{rnd}_share"], s[f"{rnd}_conf"] * 100 if np.nanmax(s[f"{rnd}_conf"]) <= 1 else s[f"{rnd}_conf"])
            rep[f"{cfg}|{rnd}"] = coverage(sc, s[f"{rnd}_ok"], grid((1, 2 / 3, 1 / 3), True))
            rep[f"{cfg}|{rnd}|vote-only"] = coverage(s[f"{rnd}_share"], s[f"{rnd}_ok"], grid((1, 2 / 3, 1 / 3), False))
    sh, ok, cf = pooled9_conf(ids, runs, gold)
    lv9 = tuple(k / 9 for k in range(9, 0, -1))
    rep["pool9|blind"] = coverage(score_of(sh, cf * 100 if np.nanmax(cf) <= 1 else cf), ok, grid(lv9, True))
    rep["pool9|vote-only"] = coverage(sh, ok, grid(lv9, False))
    (ROOT / f"results/e2_coverage_{args.labels}.json").write_text(json.dumps(rep, indent=1))
    print(f"labels={args.labels} n={len(ids)}")
    for k, v in rep.items():
        if isinstance(v, dict):
            print(f"{k:>18}  " + "  ".join(f"{a}: oracle {x['oracle']:.2f} ltt {x['ltt_mean_coverage']:.2f} "
                                           f"(cert {x['ltt_certified_share']:.2f}, over {x['ltt_risk_exceeded']:.2f})" for a, x in v.items()))


if __name__ == "__main__":
    main()
