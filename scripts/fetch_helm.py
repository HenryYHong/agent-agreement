"""Download per-question predictions from HELM Capabilities (public, no login) for every model.

Writes data/helm/{task}.npz with:
  models     (k,)    model names
  provider   (k,)    organization prefix of the model name
  correct    (n, k)  bool, HELM's own correctness stat
  answers    (n, k)  int option index chosen (MMLU-Pro only; -1 if unparseable), gold is in `gold`
  gold       (n,)    int correct option index (MMLU-Pro only)
  ids        (n,)    instance ids
GPQA and Omni-MATH predictions are encrypted or free-form, so only correctness is kept for them.
"""
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BUCKET = "https://storage.googleapis.com/crfm-helm-public"
LIST = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o"
OUT = Path(__file__).resolve().parent.parent / "data" / "helm"
TASKS = {"mmlu_pro": "chain_of_thought_correctness", "gpqa": "chain_of_thought_correctness",
         "omni_math": "omni_math_accuracy"}


def get_json(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def list_runs():
    versions = [p.split("/")[-2] for p in
                get_json(f"{LIST}?prefix=capabilities/benchmark_output/runs/&delimiter=/")["prefixes"]]
    runs = {}
    for v in sorted(versions, key=lambda s: [int(x) for x in s[1:].split(".")]):
        page = get_json(f"{LIST}?prefix=capabilities/benchmark_output/runs/{v}/&delimiter=/&maxResults=1000")
        for p in page.get("prefixes", []):
            name = p.split("/")[-2]
            task = name.split(":")[0]
            if task in TASKS:
                model = re.search(r"model=([^,]+)", name).group(1)
                runs.setdefault((task, model), []).insert(0, f"capabilities/benchmark_output/runs/{v}/{name}")
    return runs  # newest version first


def fetch(paths, filename):
    """First version of a run that has the file."""
    for path in paths:
        try:
            return get_json(f"{BUCKET}/{urllib.parse.quote(path)}/{filename}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    return None


def letter(text, n_opt):
    letters = "ABCDEFGHIJ"[:n_opt]
    hits = re.findall(rf"answer is:?\s*\(?([{letters}])\b", text or "", re.I)
    if not hits:
        hits = re.findall(rf"\b([{letters}])\b", text or "")
    return "ABCDEFGHIJ".index(hits[-1].upper()) if hits else -1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = list_runs()
    for task, stat in TASKS.items():
        models = sorted(m for t, m in runs if t == task)
        with ThreadPoolExecutor(16) as pool:
            preds = list(pool.map(lambda m: fetch(runs[(task, m)], "display_predictions.json"), models))
        missing = [m for m, pl in zip(models, preds) if pl is None]
        models = [m for m, pl in zip(models, preds) if pl is not None]
        preds = [pl for pl in preds if pl is not None]
        if missing:
            print(f"{task}: no predictions found for {missing}")
        instances = fetch(runs[(task, models[0])], "instances.json")
        ids = [i["id"] for i in instances]
        pos = {iid: j for j, iid in enumerate(ids)}
        correct = np.zeros((len(ids), len(models)), bool)
        seen = np.zeros_like(correct)
        answers = np.full(correct.shape, -1, int)
        gold = np.array([[r["tags"] for r in i["references"]].index(["correct"]) for i in instances]) \
            if task == "mmlu_pro" else np.zeros(len(ids), int)
        n_opt = [len(i["references"]) for i in instances]
        for k, pl in enumerate(preds):
            for p in pl:
                j = pos.get(p["instance_id"])
                if j is None:
                    continue
                correct[j, k] = p["stats"].get(stat, 0) >= 0.5
                seen[j, k] = True
                if task == "mmlu_pro":
                    answers[j, k] = letter(p["predicted_text"], n_opt[j])
        keep = seen.all(1)
        provider = np.array([m.split("_")[0] for m in models])
        np.savez_compressed(OUT / f"{task}.npz", models=np.array(models), provider=provider,
                            correct=correct[keep], answers=answers[keep], gold=gold[keep],
                            ids=np.array(ids)[keep])
        msg = f"{task}: {len(models)} models, {keep.sum()} of {len(ids)} items with every model"
        if task == "mmlu_pro":
            parsed = answers[keep] >= 0
            agree = ((answers[keep] == gold[keep][:, None]) == correct[keep])[parsed].mean()
            msg += f"; letters parsed {parsed.mean():.3f}, parsed letter matches HELM correctness {agree:.4f}"
        print(msg)


if __name__ == "__main__":
    main()
