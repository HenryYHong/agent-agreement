"""Re-run the E1 dependence and false-consensus numbers with adjudicated MMLU-Pro labels.

Label sources (pick with --source):
  judges  both blind Claude judges agree (preliminary, may share frontier models' mistakes)
  human   Henry's blind review from the review page (results/labels/human_reviews.json)
  relabel the judges' verdicts, relabel only: items both judges give to the other answer are
          relabeled, every other item keeps its key and nothing is dropped (a middle estimate)
For each contested item: if the adjudicator backs the other answer, the gold label becomes that
answer; if it says both, neither, unsure, or the judges split, the item is dropped (kept at its
key under relabel); if it backs the key, the key stays. Uncontested items keep their key.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd.data import load
from dd.metrics import auroc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
L = "ABCDEFGHIJ"
BINS = [(0, .55), (.55, .7), (.7, .8), (.8, 1.01)]


def adjudicated(source):
    items = {i["id"]: i for i in json.loads((OUT / "labels/review_items.json").read_text())}
    verdict = {}
    if source in ("judges", "relabel"):
        by = collections.defaultdict(dict)
        for r in json.loads((OUT / "labels/judgments.json").read_text()):
            by[r["id"]][r["judge"]] = r["verdict"]
        for iid, v in by.items():
            vals = set(v.values())
            verdict[iid] = vals.pop() if len(vals) == 1 else "split"
    else:
        key = json.loads((OUT / "labels/human_review_key.json").read_text())
        for pid, r in json.loads((OUT / "labels/human_reviews.json").read_text()).items():
            k = key[pid]
            pick = r.get("picked_letter")
            verdict[k["helm_id"]] = ("key" if pick == k["key"] else "other") if pick else (r.get("verdict") or "unsure")
    return items, verdict


def corrected_labels(d, source):
    items, verdict = adjudicated(source)
    gold = d["gold"].copy()
    keep = np.ones(len(gold), bool)
    pos = {str(i): j for j, i in enumerate(d["ids"])}
    tally = collections.Counter()
    for iid, it in items.items():
        if it["kind"] != "contested":
            continue
        v = verdict.get(iid, "missing")
        tally[v] += 1
        j = pos[iid]
        if v == "other":
            gold[j] = it["other"]
        elif v != "key" and source != "relabel":
            keep[j] = False
    return gold, keep, tally


def stats(C, A, gold, acc):
    k = C.shape[1]
    out = []
    for i in range(k):
        for j in range(i + 1, k):
            bw = ~C[:, i] & ~C[:, j]
            sw = ((A[:, i] == A[:, j]) & bw).sum() / max(bw.sum(), 1)
            out.append(((acc[i] + acc[j]) / 2, dep.tetrachoric(C[:, i], C[:, j]), sw))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="judges", choices=["judges", "human", "relabel"])
    args = ap.parse_args()
    d = load("mmlu_pro")
    A0, g0 = d["answers"], d["gold"]
    gold, keep, tally = corrected_labels(d, args.source)
    # Re-derive correctness against the corrected key. Unparsed or reconciled-away answers keep
    # their unique labels, so they stay wrong unless HELM marked them correct under the old key.
    C0 = d["correct"]
    A = A0.copy()
    C = (A == gold[:, None])
    res = {"source": args.source, "adjudication": dict(tally), "items_kept": int(keep.sum())}
    for name, (CC, AA, gg) in {"original": (C0, A0, g0), "corrected": (C[keep], A[keep], gold[keep])}.items():
        acc = CC.mean(0)
        P = stats(CC, AA, gg, acc)
        binned = []
        for lo, hi in BINS:
            s = (P[:, 0] >= lo) & (P[:, 0] < hi)
            binned.append(dict(bin=[lo, min(hi, 1)], n=int(s.sum()), mean_acc=float(P[s, 0].mean()), rho=float(P[s, 1].mean()), same_wrong=float(P[s, 2].mean())))
        top = np.argsort(-acc)[:10]
        share, ok = dep.panel_outcomes(AA[:, top], gg)
        rng = np.random.default_rng(0)
        top20 = np.argsort(-acc)[:20]
        sil = []
        for _ in range(500):
            idx = rng.choice(top20, 5, replace=False)
            sh, o = dep.panel_outcomes(AA[:, idx], gg)
            if (~o).any():
                sil.append((sh[~o] == 1).mean())
        res[name] = dict(binned=binned,
                         top10=dict(accuracy=float(ok.mean()), unanimous=float(np.mean(share == 1)),
                                    n=len(ok), errors=int((~ok).sum()), silent_errors=int(((share == 1) & ~ok).sum()),
                                    error_when_unanimous=float((~ok[share == 1]).mean()),
                                    silent_error_share=float((share[~ok] == 1).mean()),
                                    auroc=float(auroc(share, ok))),
                         top20_random5_silent_share_mean=float(np.mean(sil)))
    (OUT / f"e1_corrected_{args.source}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("original", "corrected")}))
    for name in ("original", "corrected"):
        r = res[name]
        print(name, "top10:", {k: round(v, 3) for k, v in r["top10"].items()}, "| random top-20 5-panels silent share", round(r["top20_random5_silent_share_mean"], 3))
        for b in r["binned"]:
            print(f"   pair acc {b['bin']}: n={b['n']} rho {b['rho']:.3f} same-wrong {b['same_wrong']:.3f}")


if __name__ == "__main__":
    main()
