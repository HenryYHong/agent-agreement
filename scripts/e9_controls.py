"""Controls for the AmbigQA rescue of the pooled-9 panel's unanimous errors (E9).

Uses e8_nq.py's grader and vote (imported, its main is not run) on results/e9/items.json and
results/e9/answers.jsonl. The rescue in the paper: of the panel's unanimous errors under the original
NQ answers, how many are right once AmbigQA's answers are added (38 of 60). Here:
  a  the same rescue rate for the panel's non-unanimous errors
  b  permutation control: each unanimous wrong answer graded against the AmbigQA answers of a
     random other question (50 repetitions, seed 0), both alone and added to its own NQ answers
  c  which AmbigQA annotations the rescued unanimous errors match: an answer written under a
     multipleQAs annotation (another reading) or only singleAnswer annotations
  d  gold answers per question (distinct strings), NQ alone against NQ plus AmbigQA
Writes results/e9_controls.json.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("e8", Path(__file__).with_name("e8_nq.py"))
e8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e8)
ROOT = Path(__file__).resolve().parent.parent
E9 = ROOT / "results" / "e9"


def annotation_answers(k, amb):
    """AmbigQA answers for row k, split by annotation type."""
    single, multi = [], []
    ann = amb.annotations[k]
    for t, a, qp in zip(ann["type"], ann["answer"], ann["qaPairs"]):
        if str(t) == "singleAnswer":
            single += [str(x) for x in a]
        else:
            multi += [str(x) for arr in qp["answer"] for x in arr]
    return sorted(set(single)), sorted(set(multi))


def main():
    items = {i["id"]: i for i in json.loads((E9 / "items.json").read_text())}
    ans = {(r["id"], r["model"], r["sample"]): r["answer"] for r in map(json.loads, (E9 / "answers.jsonl").read_text().splitlines())}
    ids = [i for i in items if all((i, m, s) in ans for m in e8.MODELS for s in range(3))]
    members = e8.CONFIGS["pooled-9"]
    share, pick, ok_nq, ok_amb = {}, {}, {}, {}
    for i in ids:
        it = items[i]
        share[i], ok_nq[i], pick[i] = e8.vote([ans[(i, m, s)] for m, s in members], it["answers"])
        ok_amb[i] = e8.vote([ans[(i, m, s)] for m, s in members], it["answers"] + it["amb_answers"])[1]
    unan_wrong = [i for i in ids if share[i] == 1 and not ok_nq[i]]
    other_wrong = [i for i in ids if share[i] < 1 and not ok_nq[i]]
    rescued = [i for i in unan_wrong if ok_amb[i]]
    out = {"n": len(ids), "panel": "pooled-9",
           "a_rescue": dict(unanimous_errors=len(unan_wrong), unanimous_rescued=len(rescued),
                            unanimous_rescue_rate=len(rescued) / len(unan_wrong),
                            non_unanimous_errors=len(other_wrong), non_unanimous_rescued=sum(ok_amb[i] for i in other_wrong),
                            non_unanimous_rescue_rate=sum(ok_amb[i] for i in other_wrong) / len(other_wrong),
                            non_unanimous_with_no_answer=sum(pick[i] is None for i in other_wrong))}

    rng = np.random.default_rng(0)
    alone, added = [], []
    for _ in range(50):
        hits_alone = hits_added = 0
        for i in unan_wrong:
            j = ids[rng.integers(len(ids) - 1)]
            j = j if j != i else ids[-1]  # uniform over the other 299 questions
            hits_alone += e8.match_gold(pick[i], items[j]["amb_answers"])
            hits_added += e8.match_gold(pick[i], items[i]["answers"] + items[j]["amb_answers"])
        alone.append(hits_alone / len(unan_wrong)); added.append(hits_added / len(unan_wrong))
    out["b_permutation"] = dict(reps=50, seed=0, own_ambigqa_rate=sum(e8.match_gold(pick[i], items[i]["amb_answers"]) for i in unan_wrong) / len(unan_wrong),
                                other_ambigqa_alone_mean=float(np.mean(alone)), other_ambigqa_alone_max=float(np.max(alone)),
                                own_nq_plus_other_ambigqa_mean=float(np.mean(added)), own_nq_plus_other_ambigqa_max=float(np.max(added)))

    amb = pd.read_parquet(ROOT / "data/external/ambigqa/light_validation.parquet")
    kinds = {}
    for i in rescued:
        single, multi = annotation_answers(int(i[3:]), amb)
        assert sorted(set(single + multi)) == items[i]["amb_answers"], i
        m, s = e8.match_gold(pick[i], multi), e8.match_gold(pick[i], single)
        kinds[i] = "multipleQAs" if m and not s else "both" if m and s else "singleAnswer only" if s else "combination only"
    out["c_annotation_type"] = dict(rescued=len(rescued), **{k: sum(v == k for v in kinds.values())
                                                             for k in ("multipleQAs", "both", "singleAnswer only", "combination only")},
                                    matches_a_multipleQAs_answer=sum(v in ("multipleQAs", "both") for v in kinds.values()),
                                    by_item=kinds)

    nq = [len(set(items[i]["answers"])) for i in ids]
    both = [len(set(items[i]["answers"]) | set(items[i]["amb_answers"])) for i in ids]
    out["d_gold_answers_per_question"] = dict(nq_mean=float(np.mean(nq)), nq_plus_ambigqa_mean=float(np.mean(both)),
                                              nq_median=float(np.median(nq)), nq_plus_ambigqa_median=float(np.median(both)))
    (ROOT / "results/e9_controls.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "c_annotation_type"}, indent=1))
    print({k: v for k, v in out["c_annotation_type"].items() if k != "by_item"})


if __name__ == "__main__":
    main()
