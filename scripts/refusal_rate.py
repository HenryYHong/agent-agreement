"""Measure how often the API refuses an MMLU-Pro item, per model and per item difficulty.

Refusals are a documented missingness mechanism: the hardest benchmark items include virology,
medicine and chemistry questions whose text triggers safety classifiers. We never reword a refused
prompt; we record it and report the rate.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dd.data import load

ROOT = Path(__file__).resolve().parent.parent


def main():
    refused, total = Counter(), Counter()
    by_item = {}
    for f in (ROOT / "cache/claude").glob("*.json"):
        d = json.loads(f.read_text())
        model = d["agent"].split(":")[1].split("@")[0]
        is_ref = bool((d.get("usage") or {}).get("refusal")) or (d["text"] == "" and d.get("usage") is None)
        total[model] += 1
        refused[model] += is_ref
        q = d["payload"]["messages"][-1]["content"][:200]
        by_item.setdefault(q, []).append(is_ref)
    print("refusal rate by model (all cached calls):")
    for m in sorted(total):
        print(f"  {m:8s} {refused[m]:4d}/{total[m]:5d} = {refused[m] / total[m]:.4f}")
    items = [any(v) for v in by_item.values()]
    print(f"distinct prompts: {len(items)}, with at least one refusal: {sum(items)} ({np.mean(items):.4f})")

    # Which HELM items are affected, and are they the hard ones?
    d = load("mmlu_pro")
    acc = d["correct"].mean(1)
    insts = {i["id"]: i for i in json.loads((ROOT / "data/helm/mmlu_pro_instances.json").read_text())}
    hit = []
    for q, v in by_item.items():
        if not any(v):
            continue
        for iid, inst in insts.items():
            if inst["input"]["text"][:60] in q:
                j = int(np.flatnonzero(d["ids"] == iid)[0])
                hit.append((iid, float(acc[j]), inst["input"]["text"][:90].replace("\n", " ")))
                break
    hard = set(json.loads((ROOT / "results/e2/hard_items.json").read_text()))
    out = dict(by_model={m: dict(refused=refused[m], total=total[m]) for m in total},
               refused_items=[dict(id=i, mean_model_accuracy=a, in_hard_set=i in hard, stem=s) for i, a, s in hit])
    (ROOT / "results/refusals.json").write_text(json.dumps(out, indent=1))
    if hit:
        print(f"\nHELM items with a refusal: {len(hit)} (in hard set: {sum(i in hard for i, _, _ in hit)})")
        print(f"mean model accuracy on refused items {np.mean([a for _, a, _ in hit]):.3f} vs {acc.mean():.3f} overall")
        for i, a, s in sorted(hit, key=lambda x: x[1])[:8]:
            print(f"  {i} acc {a:.2f}: {s}")


if __name__ == "__main__":
    main()
