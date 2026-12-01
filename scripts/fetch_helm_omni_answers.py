"""Extract the final \\boxed{} answer of every model on HELM Omni-MATH and find contested problems.

Contested: at least 7 of the 10 most accurate models give the same normalized final answer, and
HELM's grader scored that answer wrong. Writes data/helm/omni_answers.json and
results/labels/omni_contested.json.
"""
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import importlib.util
spec = importlib.util.spec_from_file_location("fh", Path(__file__).with_name("fetch_helm.py"))
fh = importlib.util.module_from_spec(spec); spec.loader.exec_module(fh)

ROOT = Path(__file__).resolve().parent.parent


def last_boxed(text):
    """Contents of the last \\boxed{...}, matching nested braces."""
    i = (text or "").rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k]
        k += 1
    return None


def normalize(ans):
    if ans is None:
        return None
    s = ans
    for a, b in ((r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"), (r"\displaystyle", ""), (r"\left", ""), (r"\right", ""),
                 (r"\!", ""), (r"\,", ""), (r"\;", ""), (r"\ ", ""), ("^{\\circ}", ""), ("^\\circ", ""), ("$", ""), (r"\text", "")):
        s = s.replace(a, b)
    s = re.sub(r"\s+", "", s).rstrip(".").lower()
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    return s or None


def main():
    runs = fh.list_runs()
    models = sorted(m for t, m in runs if t == "omni_math")
    with ThreadPoolExecutor(12) as pool:
        preds = list(pool.map(lambda m: fh.fetch(runs[("omni_math", m)], "display_predictions.json"), models))
    keep = [k for k, p in enumerate(preds) if p is not None]
    models = [models[k] for k in keep]
    preds = [preds[k] for k in keep]
    instances = fh.fetch(runs[("omni_math", models[0])], "instances.json")
    ids = [i["id"] for i in instances]
    pos = {iid: j for j, iid in enumerate(ids)}
    ans = [[None] * len(models) for _ in ids]
    correct = np.zeros((len(ids), len(models)), bool)
    for k, pl in enumerate(preds):
        for p in pl:
            j = pos.get(p["instance_id"])
            if j is not None:
                ans[j][k] = normalize(last_boxed(p.get("predicted_text") or ""))
                correct[j, k] = p["stats"].get("omni_math_accuracy", 0) >= 0.5
    (ROOT / "data/helm/omni_answers.json").write_text(json.dumps(dict(models=models, ids=ids, answers=ans,
                                                                       correct=correct.tolist())))
    top = np.argsort(-correct.mean(0))[:10]
    contested = []
    for j, iid in enumerate(ids):
        votes = [ans[j][k] for k in top if ans[j][k]]
        if not votes:
            continue
        vals, cnt = np.unique(votes, return_counts=True)
        best = vals[np.argmax(cnt)]
        wrong_votes = [k for k in top if ans[j][k] == best and not correct[j, k]]
        if cnt.max() >= 7 and len(wrong_votes) == cnt.max():
            inst = instances[j]
            contested.append(dict(id=iid, problem=inst["input"]["text"], reference=inst["references"][0]["output"]["text"],
                                  consensus=best, top10_votes=int(cnt.max()), top10_acc=float(correct[j, top].mean())))
    (ROOT / "results/labels/omni_contested.json").write_text(json.dumps(contested, indent=1))
    parsed = np.mean([[a is not None for a in row] for row in ans])
    print(f"{len(models)} models, {len(ids)} problems, boxed answers parsed {parsed:.3f}")
    print(f"top-10 models: {[models[k].split('_', 1)[1][:24] for k in top]}")
    print(f"contested problems (>= 7 of top 10 agree on an answer scored wrong): {len(contested)}")
    for c in contested[:5]:
        print(f"  {c['id']}: reference {c['reference'][:40]!r} | consensus {c['consensus'][:40]!r} ({c['top10_votes']}/10)")


if __name__ == "__main__":
    main()
