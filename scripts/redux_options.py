"""Which contested MMLU-Pro items have a frontier consensus on one of MMLU's original four options?

MMLU-Redux experts judged MMLU's original four-option questions, so they cannot see an option that
MMLU-Pro added. For each HELM MMLU-Pro item derived from MMLU, this finds the original question in
MMLU's test set (normalized question text) and asks whether the top-10 consensus option is one of the
original four. It rebuilds data/external/ori_mmlu_match.csv's cons_is_original flag and checks it,
then joins with the expert labels in results/labels/judge_vs_expert.csv. It also gives item-bootstrap
intervals for the top-10 panel's silent error share on the Redux-matched and expert-verified items.
Writes results/redux_options.json.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dd.data import load

ROOT = Path(__file__).resolve().parent.parent
L = "ABCDEFGHIJ"


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def main():
    d = load("mmlu_pro")
    inst = {i["id"]: i for i in json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text())}
    meta = np.load(ROOT / "data/external/helm_label_meta.npz", allow_pickle=True)
    top10 = np.argsort(-d["correct"].mean(0))[:10]
    mmlu = pd.read_parquet(ROOT / "data/external/mmlu_test.parquet")
    by_q = {}
    for q, ch in zip(mmlu.question, mmlu.choices):
        by_q.setdefault(norm(q), []).append({norm(c) for c in ch})
    rows = {}
    for j, iid in enumerate(d["ids"]):
        if not str(meta["src"][j]).startswith("ori_mmlu"):
            continue
        votes = Counter(int(a) for a in d["answers"][j, top10] if a >= 0)
        cons, n = votes.most_common(1)[0] if votes else (None, 0)
        it = inst[iid]
        opts = [r["output"]["text"] for r in it["references"]]
        cands = by_q.get(norm(it["input"]["text"]), [])
        if cons is None or not cands:
            continue
        rows[iid] = dict(j=j, contested=bool(meta["contested"][j]),
                         cons_is_original=any(norm(opts[cons]) in c for c in cands))
    old = {int(r["j"]): r["cons_is_original"] == "True" for r in csv.DictReader(open(ROOT / "data/external/ori_mmlu_match.csv"))}
    contested = {k: v for k, v in rows.items() if v["contested"]}
    agree = sum(old.get(v["j"]) == v["cons_is_original"] for v in contested.values())
    rep = dict(mmlu_derived_matched=len(rows), contested_matched=len(contested),
               contested_cons_is_original=sum(v["cons_is_original"] for v in contested.values()),
               agrees_with_csv_on_contested=agree)
    ex = [r for r in csv.DictReader(open(ROOT / "results/labels/judge_vs_expert.csv")) if r["kind"] == "contested"]
    tab = Counter()
    ok_verdicts = Counter()
    for r in ex:
        orig = contested.get(r["id"], {}).get("cons_is_original")
        tab[(orig, r["expert_bad"] == "True")] += 1
        if r["expert"] == "ok":
            ok_verdicts[(orig, r["judge"])] += 1
    rep["contested_redux_by_cons_original_and_expert_flag"] = {f"cons_original={k[0]}|expert_flag={k[1]}": v for k, v in sorted(tab.items(), key=str)}
    rep["expert_ok_contested_judge_verdicts"] = {f"cons_original={k[0]}|judge={k[1]}": v for k, v in sorted(ok_verdicts.items(), key=str)}
    # item bootstrap for the silent share on the Redux subsets (counts from results/e1_expert_clean.json)
    ec = json.loads((ROOT / "results/e1_expert_clean.json").read_text())
    rng = np.random.default_rng(0)
    cis = {}
    for name, n_items, silent, errors in (("redux_matched", 252, 9, 30), ("expert_verified", 234, 4, 20)):
        lab = np.array([2] * silent + [1] * (errors - silent) + [0] * (n_items - errors))
        sh = []
        for _ in range(10000):
            b = lab[rng.integers(0, n_items, n_items)]
            sh.append((b == 2).sum() / max((b > 0).sum(), 1))
        cis[name] = dict(silent_share=silent / errors, ci95=[float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))])
    rep["silent_share_ci"] = cis
    rep["e1_expert_clean_keys"] = list(ec)[:10]
    (ROOT / "results/redux_options.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
