"""Load HELM per-question data as (correct, answers) matrices ready for dependence analysis."""
from pathlib import Path

import numpy as np

HELM = Path(__file__).resolve().parent.parent / "data" / "helm"


def load(task, drop=()):
    """Returns dict(models, provider, correct, answers, gold, ids).

    Correctness is HELM's official stat. Answer labels are reconciled with it: a correct answer is
    the gold option, a wrong answer keeps its parsed letter unless that letter is missing or equals
    gold, in which case it gets a unique label so it never agrees with anyone. For tasks without
    parsed answers (GPQA, Omni-MATH) every wrong answer is unique, so only correctness is usable.
    """
    d = dict(np.load(HELM / f"{task}.npz"))
    keep = np.array([m not in drop for m in d["models"]])
    for k in ("models", "provider"):
        d[k] = d[k][keep]
    d["correct"], d["answers"] = d["correct"][:, keep], d["answers"][:, keep]
    n, k = d["correct"].shape
    unique = -(np.arange(k) + 1)[None, :].repeat(n, 0) * 1000 - np.arange(n)[:, None]
    if task == "mmlu_pro":
        gold = d["gold"][:, None]
        ok_wrong = (d["answers"] >= 0) & (d["answers"] != gold)
        d["answers"] = np.where(d["correct"], gold, np.where(ok_wrong, d["answers"], unique))
    else:
        d["answers"] = np.where(d["correct"], 0, unique)
        d["gold"] = np.zeros(n, int)
    d["has_labels"] = task == "mmlu_pro"
    return d
