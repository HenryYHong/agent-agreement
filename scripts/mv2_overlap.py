"""Cross our 57 contested MMLU-Pro items with MV2's independent consensus flag (audit 77).

MV2 (Munim, Inc.) flags an MMLU-Pro question when at least 6 of the 10 most accurate models in
TIGER-Lab's published 5-shot CoT archives pick the same non-key option, and more of them pick it
than the key. That is a different model set and a different harness from our HELM top-10. If the
two panels find the same contested items, the contested set is not an artifact of HELM's prompts
or of our panel.

Usage: python scripts/mv2_overlap.py <path to MV2's candidates.json>
  (download from munimtechnologies.github.io, mcq-mmlu-pro-model-consensus-miskeys/candidates.json)
Writes results/mv2_overlap.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]


def norm(s):
    return " ".join(str(s).split()).lower()


def main(cand_path):
    cand = json.load(open(cand_path))["candidates"]
    flagged = {c["question_id"] for c in cand if c.get("flagged", True)}

    pro = pd.read_parquet(ROOT / "data/external/mmlu_pro_test.parquet")
    by_key = {}
    for qid, q, opts in zip(pro.question_id, pro.question, pro.options):
        by_key.setdefault((norm(q), tuple(sorted(norm(o) for o in opts))), []).append(int(qid))

    helm = json.load(open(ROOT / "data/helm/mmlu_pro_instances.json"))
    helm_to_qid, unmapped = {}, []
    for inst in helm:
        key = (norm(inst["input"]["text"]), tuple(sorted(norm(r["output"]["text"]) for r in inst["references"])))
        qids = by_key.get(key)
        if qids:
            helm_to_qid[inst["id"]] = qids
        else:
            unmapped.append(inst["id"])

    review = json.load(open(ROOT / "results/labels/review_items.json"))
    contested = {r["id"] for r in review if r["kind"] == "contested"}

    def is_flagged(hid):
        return any(q in flagged for q in helm_to_qid.get(hid, []))

    mapped = [h["id"] for h in helm if h["id"] in helm_to_qid]
    a = sum(is_flagged(h) for h in mapped if h in contested)
    b = sum(1 for h in mapped if h in contested) - a
    c = sum(is_flagged(h) for h in mapped if h not in contested)
    d = sum(1 for h in mapped if h not in contested) - c
    odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
    out = {
        "mv2_flagged_questions": len(flagged),
        "helm_items": len(helm),
        "helm_items_mapped": len(mapped),
        "unmapped": unmapped,
        "distinct_question_ids": len({q for h in mapped for q in helm_to_qid[h]}),
        "contested_flagged": a,
        "contested_not_flagged": b,
        "other_flagged": c,
        "other_not_flagged": d,
        "contested_flag_rate": a / (a + b),
        "other_flag_rate": c / (c + d),
        "odds_ratio": odds,
        "fisher_p_one_sided": p,
        "contested_not_flagged_ids": sorted(h for h in mapped if h in contested and not is_flagged(h)),
    }
    (ROOT / "results/mv2_overlap.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("unmapped", "contested_not_flagged_ids")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
