"""E2: blind round, then debate, with Claude panels on HELM's MMLU-Pro items.

Panels have 3 agents and 2 debate rounds:
  mixed        opus, sonnet, fable (sample 0 of each)
  same-<m>     samples 0, 1, 2 of one model
Sample s of model m in the blind round is one cached call, so every panel's round 0 reuses the
same draws and only the debate rounds differ. That makes pre vs post debate a paired comparison.

Usage: uv run python scripts/e2_claude_panels.py --n 100 --workers 8
       uv run python scripts/e2_claude_panels.py --items-file results/e2/hard_items.json --tag _hard
"""
import argparse
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from dd import panel
from dd.llm import chat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e2"
MODELS = ["opus", "sonnet", "fable"]
CONFIGS = {"mixed": [(m, 0) for m in MODELS], **{f"same-{m}": [(m, s) for s in range(3)] for m in MODELS}}


def load_items():
    path = ROOT / "data" / "helm" / "mmlu_pro_instances.json"
    if not path.exists():
        url = ("https://storage.googleapis.com/crfm-helm-public/capabilities/benchmark_output/runs/v1.12.0/"
               "mmlu_pro:subset=all,use_chain_of_thought=true,use_few_shot=false,model=openai_gpt-5-2025-08-07/"
               "instances.json")
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    items = []
    for inst in json.loads(path.read_text()):
        refs = inst["references"]
        items.append(dict(id=inst["id"], question=inst["input"]["text"],
                          options=[r["output"]["text"] for r in refs],
                          gold="ABCDEFGHIJ"[[r["tags"] for r in refs].index(["correct"])]))
    return items


def run_config(item, name):
    """Debate for one panel. Blind calls hit the cache because stage A already made them."""
    agents = [f"claude:{m}" for m, _ in CONFIGS[name]]
    samples = [s for _, s in CONFIGS[name]]
    q = panel.format_question(item["question"], item["options"])
    rounds = []
    for r in range(3):
        turn = []
        for i, (agent, s) in enumerate(zip(agents, samples)):
            if r == 0:
                prompt = panel.BLIND.format(q=q)
            else:
                others = "\n\n".join(f"Agent {j + 1}: Answer {p['answer']}. {p['text'][-600:]}"
                                     for j, p in enumerate(rounds[-1]) if j != i)
                prompt = panel.DEBATE.format(q=q, others=others, mine=rounds[-1][i]["answer"])
            text = chat(agent, [{"role": "user", "content": prompt}], sample=s)
            ans, conf = panel.parse(text, len(item["options"]))
            turn.append(dict(agent=agent, sample=s, answer=ans, confidence=conf, text=text))
        rounds.append(turn)
    return dict(id=item["id"], gold=item["gold"], config=name,
                rounds=[[{k: t[k] for k in ("agent", "sample", "answer", "confidence")} for t in turn]
                        for turn in rounds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--items-file", help="JSON list of HELM ids to run instead of a random sample")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _hard")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = load_items()
    if args.items_file:
        wanted = json.loads(Path(args.items_file).read_text())
        by_id = {i["id"]: i for i in items}
        items = [by_id[i] for i in wanted]
    else:
        random.Random(args.seed).shuffle(items)
        items = items[:args.n]
        (OUT / "items.json").write_text(json.dumps([i["id"] for i in items]))

    blind = [(it, m, s) for it in items for m in MODELS for s in range(3)]
    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(chat, f"claude:{m}", [{"role": "user", "content": panel.BLIND.format(
            q=panel.format_question(it["question"], it["options"]))}], sample=s) for it, m, s in blind]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 50 == 0 or k == len(futs):
                print(f"blind {k}/{len(futs)}", flush=True)

    done = set()
    runs_path = OUT / f"runs{args.tag}.jsonl"
    if runs_path.exists():
        done = {(r["id"], r["config"]) for r in map(json.loads, runs_path.read_text().splitlines())}
    jobs = [(it, c) for it in items for c in CONFIGS if (it["id"], c) not in done]
    with ThreadPoolExecutor(args.workers) as pool, runs_path.open("a") as fh:
        futs = [pool.submit(run_config, it, c) for it, c in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            fh.write(json.dumps(f.result()) + "\n")
            fh.flush()
            if k % 20 == 0 or k == len(futs):
                print(f"debate {k}/{len(futs)}", flush=True)


if __name__ == "__main__":
    main()
