"""E2 analysis: Claude panels before and after debate, and blind sampling at matched compute.

Every panel shares the same blind answers, so round 0 vs round 2 is paired. Signals compared:
  pre_vote     vote share in round 0 (3 calls)
  post_vote    vote share after 2 debate rounds (9 calls)
  pool9_vote   vote share over all 9 blind answers (3 samples x 3 models, 9 calls, no debate)
  pre_conf     mean stated confidence of agents agreeing with the round-0 plurality
  post_conf    same after debate
Gold labels: --labels original or judges (adjudicated keys on contested items, see e1_corrected.py).
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd.metrics import aurc, auroc

ROOT = Path(__file__).resolve().parent.parent
E2 = ROOT / "results" / "e2"
L = "ABCDEFGHIJ"


def load_runs(tags):
    runs = collections.defaultdict(dict)
    for tag in tags:
        path = E2 / f"runs{tag}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                runs[r["id"]][r["config"]] = r
    return {i: c for i, c in runs.items() if len(c) == 4}


def gold_map(labels):
    insts = json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text())
    gold = {i["id"]: L[[r["tags"] for r in i["references"]].index(["correct"])] for i in insts}
    dropped = set()
    if labels == "judges":
        items = {i["id"]: i for i in json.loads((ROOT / "results/labels/review_items.json").read_text())}
        by = collections.defaultdict(set)
        for r in json.loads((ROOT / "results/labels/judgments.json").read_text()):
            by[r["id"]].add(r["verdict"])
        for iid, it in items.items():
            if it["kind"] != "contested":
                continue
            v = by[iid]
            if v == {"other"}:
                gold[iid] = L[it["other"]]
            elif v != {"key"}:
                dropped.add(iid)
    return gold, dropped


def votes(turn):
    return [t["answer"] or f"x{k}" for k, t in enumerate(turn)]


def summarize(ids, runs, gold, cfg):
    rows = collections.defaultdict(list)
    for iid in ids:
        r = runs[iid][cfg]["rounds"]
        g = gold[iid]
        for name, turn in (("pre", r[0]), ("post", r[-1])):
            v = votes(turn)
            share, ok = dep.panel_outcomes(np.array([[ord(c[0]) if len(c) == 1 else 1000 + k for k, c in enumerate(v)]]), ord(g))
            plurality = [c for c in v if v.count(c) == share[0] * len(v)][0]
            conf = np.nanmean([t["confidence"] if t["confidence"] is not None else np.nan
                               for t in turn if (t["answer"] or "") == plurality] or [np.nan])
            rows[f"{name}_share"].append(share[0]); rows[f"{name}_ok"].append(ok[0]); rows[f"{name}_conf"].append(conf)
            rows[f"{name}_answer"].append(plurality)
    return {k: np.array(v) for k, v in rows.items()}


def pooled9(ids, runs, gold):
    share, ok = [], []
    for iid in ids:
        v = [t["answer"] or f"x{m}{k}" for m, cfg in enumerate(("same-opus", "same-sonnet", "same-fable"))
             for k, t in enumerate(runs[iid][cfg]["rounds"][0])]
        c = collections.Counter(v)
        top = max(c.values())
        plurality = next(a for a in v if c[a] == top)
        share.append(top / 9); ok.append(plurality == gold[iid])
    return np.array(share), np.array(ok)


def signal_report(share, ok, conf=None):
    out = dict(accuracy=float(ok.mean()), unanimous=float(np.mean(share == 1)),
               errors=int((~ok).sum()), silent_errors=int(((share == 1) & ~ok).sum()),
               silent_share=float(((share == 1) & ~ok).sum() / max((~ok).sum(), 1)),
               auroc_vote=auroc(share, ok), aurc_vote=aurc(share + 1e-6 * np.random.default_rng(0).random(len(share)), ok))
    if conf is not None:
        c = np.nan_to_num(conf, nan=0.5)
        out.update(auroc_conf=auroc(c, ok), auroc_vote_then_conf=auroc(share + 0.01 * c, ok))
    return out


def pair_dependence(ids, runs, gold, cfg, rnd):
    """Mean pairwise same-wrong rate and latent correlation among the panel's 3 agents in one round."""
    A = np.array([[ord(t["answer"]) if t["answer"] else -1 - k for k, t in enumerate(runs[i][cfg]["rounds"][rnd])] for i in ids])
    g = np.array([ord(gold[i]) for i in ids])
    C = A == g[:, None]
    rho, sw = [], []
    for a in range(3):
        for b in range(a + 1, 3):
            if 0 < C[:, a].mean() < 1 and 0 < C[:, b].mean() < 1:
                rho.append(dep.tetrachoric(C[:, a], C[:, b]))
            both = ~C[:, a] & ~C[:, b]
            if both.sum():
                sw.append(((A[:, a] == A[:, b]) & both).sum() / both.sum())
    return dict(latent_corr=float(np.mean(rho)) if rho else None, same_wrong=float(np.mean(sw)) if sw else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="judges", choices=["original", "judges"])
    args = ap.parse_args()
    runs = load_runs(["", "_hard"])
    gold, dropped = gold_map(args.labels)
    random_ids = [i for i in json.loads((E2 / "items.json").read_text()) if i in runs and i not in dropped]
    hard_path = E2 / "hard_items.json"
    hard_ids = [i for i in json.loads(hard_path.read_text()) if i in runs and i not in dropped] if hard_path.exists() else []
    report = {"labels": args.labels, "n_random": len(random_ids), "n_hard": len(hard_ids)}
    sets = [("random", random_ids), ("hard", hard_ids), ("all", random_ids + hard_ids)]
    if args.labels == "original":
        # The judges version drops the contested items the judges split on; repeat on its items so the two compare like for like.
        judge_dropped = gold_map("judges")[1]
        judge_ids = [i for i in random_ids + hard_ids if i not in judge_dropped]
        report["n_judge_items"] = len(judge_ids)
        sets.append(("all_judge_items", judge_ids))
    for set_name, ids in sets:
        if not ids:
            continue
        sec = {}
        for cfg in ("mixed", "same-opus", "same-sonnet", "same-fable"):
            s = summarize(ids, runs, gold, cfg)
            sec[cfg] = dict(pre=signal_report(s["pre_share"], s["pre_ok"], s["pre_conf"]),
                            post=signal_report(s["post_share"], s["post_ok"], s["post_conf"]),
                            dependence_pre=pair_dependence(ids, runs, gold, cfg, 0),
                            dependence_post=pair_dependence(ids, runs, gold, cfg, -1),
                            changed_answer=float(np.mean(s["pre_answer"] != s["post_answer"])),
                            fixed=int((~s["pre_ok"] & s["post_ok"]).sum()), broke=int((s["pre_ok"] & ~s["post_ok"]).sum()))
        sh, ok = pooled9(ids, runs, gold)
        sec["pool9_blind"] = signal_report(sh, ok)
        report[set_name] = sec

    # Contested items: where does debate move relative to the original key and the frontier answer?
    items = {i["id"]: i for i in json.loads((ROOT / "results/labels/review_items.json").read_text())}
    contested = [i for i in runs if items.get(i, {}).get("kind") == "contested"]
    toward = collections.Counter()
    for iid in contested:
        it = items[iid]
        for cfg in ("mixed", "same-opus", "same-sonnet", "same-fable"):
            r = runs[iid][cfg]["rounds"]
            for name, turn in (("pre", r[0]), ("post", r[-1])):
                v = votes(turn)
                top = max(set(v), key=v.count)
                lab = "key" if top == L[it["key"]] else "frontier" if top == L[it["other"]] else "other"
                toward[(cfg, name, lab)] += 1
    report["contested_plurality"] = {f"{c}|{n}|{l}": k for (c, n, l), k in sorted(toward.items())}
    report["n_contested_run"] = len(contested)
    (ROOT / "results" / f"e2_report_{args.labels}.json").write_text(json.dumps(report, indent=1, default=float))

    print(f"labels={args.labels}  random={len(random_ids)} hard={len(hard_ids)} contested-run={len(contested)}")
    for set_name in ("random", "hard", "all", "all_judge_items"):
        if set_name not in report:
            continue
        print(f"\n== {set_name}")
        for cfg, v in report[set_name].items():
            if cfg == "pool9_blind":
                print(f"  {cfg:12s} acc {v['accuracy']:.3f} unan {v['unanimous']:.2f} err {v['errors']:3d} silent {v['silent_errors']:3d} ({v['silent_share']:.2f}) AUROC {v['auroc_vote']:.3f}")
                continue
            for ph in ("pre", "post"):
                x = v[ph]
                print(f"  {cfg:12s} {ph:4s} acc {x['accuracy']:.3f} unan {x['unanimous']:.2f} err {x['errors']:3d} silent {x['silent_errors']:3d} ({x['silent_share']:.2f}) AUROC vote {x['auroc_vote']:.3f} conf {x['auroc_conf']:.3f}")
            print(f"  {'':12s} dependence pre {v['dependence_pre']} post {v['dependence_post']} | changed {v['changed_answer']:.2f} fixed {v['fixed']} broke {v['broke']}")
    print("\ncontested plurality:", report["contested_plurality"])


if __name__ == "__main__":
    main()
