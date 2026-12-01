"""E2 control: a second look with no peers, to separate the effect of debate from the effect of answering again.

Each agent of the mixed panel (sample 0 of Opus, Sonnet and Fable) starts from its own blind answer in
results/e2 and reconsiders twice, with the debate prompt minus the other agents' answers and reasoning.
Debate and this control share the blind round, so the comparison is paired. The E2 blind and debate
calls used Fable 5.1 under the alias "fable", which now points to 5.2, so Fable is pinned to 5.1 here.

Usage: uv run python scripts/e2_nopeer.py run --workers 8
       uv run python scripts/e2_nopeer.py analyze
Writes results/e2/nopeer.jsonl and results/e2_nopeer.json.
"""
import argparse
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from dd import panel
from dd.llm import chat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "e2" / "nopeer.jsonl"
AGENTS = {"opus": "claude:opus", "sonnet": "claude:sonnet", "fable": "claude:claude-fable-5-1"}
NOPEER = ("{q}\n\nYour previous answer was {mine}. Reconsider, then end with two lines:\n"
          "Answer: <letter>\nConfidence: <0-100>")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def item_ids():
    e2 = ROOT / "results" / "e2"
    return json.loads((e2 / "items.json").read_text()) + json.loads((e2 / "hard_items.json").read_text())


def one_agent(item, blind, m):
    """Two no-peer rounds for one agent, starting from its blind answer."""
    q = panel.format_question(item["question"], item["options"])
    turns, prev = [], blind["answer"]
    for _ in range(2):
        text = chat(AGENTS[m], [{"role": "user", "content": NOPEER.format(q=q, mine=prev)}], sample=0)
        ans, conf = panel.parse(text, len(item["options"]))
        turns.append(dict(agent=AGENTS[m], answer=ans, confidence=conf))
        prev = ans
    return dict(id=item["id"], model=m, turns=turns)


def run(args):
    runner = _load("e2c", "e2_claude_panels.py")
    e2a = _load("e2a", "e2_analyze.py")
    runs = e2a.load_runs(["", "_hard"])
    by_id = {i["id"]: i for i in runner.load_items()}
    done = set()
    if OUT.exists():
        done = {(r["id"], r["model"]) for r in map(json.loads, OUT.read_text().splitlines())}
    jobs = []
    for iid in item_ids():
        if iid not in runs:
            continue
        blind = runs[iid]["mixed"]["rounds"][0]
        for k, m in enumerate(runner.MODELS):
            if (iid, m) not in done:
                jobs.append((by_id[iid], blind[k], m))
    print(f"{len(jobs)} agent chains, {2 * len(jobs)} calls", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, OUT.open("a") as fh:
        futs = [pool.submit(one_agent, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            fh.write(json.dumps(f.result()) + "\n")
            fh.flush()
            if k % 50 == 0 or k == len(futs):
                print(f"{k}/{len(futs)}", flush=True)


def analyze(args):
    e2a = _load("e2a", "e2_analyze.py")
    runner = _load("e2c", "e2_claude_panels.py")
    runs = e2a.load_runs(["", "_hard"])
    chains = {}
    for r in map(json.loads, OUT.read_text().splitlines()):
        chains[(r["id"], r["model"])] = r["turns"]
    rep = {}
    for labels in ("judges", "original"):
        gold, dropped = e2a.gold_map(labels)
        ids = [i for i in item_ids() if i in runs and i not in dropped
               and all((i, m) in chains for m in runner.MODELS)]
        for iid in ids:
            blind = runs[iid]["mixed"]["rounds"][0]
            rounds = [blind] + [[chains[(iid, m)][r] for m in runner.MODELS] for r in range(2)]
            runs[iid]["nopeer"] = {"rounds": rounds}
        deb = e2a.summarize(ids, runs, gold, "mixed")
        nop = e2a.summarize(ids, runs, gold, "nopeer")

        def stats(share, ok):
            err = ~ok
            return dict(accuracy=float(ok.mean()), unanimous=float((share == 1).mean()), errors=int(err.sum()),
                        silent_errors=int(((share == 1) & err).sum()),
                        silent_share=float(((share == 1) & err).sum() / max(err.sum(), 1)))

        def silent(share, ok):
            return ((share == 1) & ~ok).sum() / max((~ok).sum(), 1)

        rng = np.random.default_rng(0)
        n = len(ids)
        diffs = {"nopeer_post_minus_pre": [], "debate_post_minus_nopeer_post": []}
        for _ in range(2000):
            b = rng.integers(0, n, n)
            pre = silent(deb["pre_share"][b], deb["pre_ok"][b])
            diffs["nopeer_post_minus_pre"].append(silent(nop["post_share"][b], nop["post_ok"][b]) - pre)
            diffs["debate_post_minus_nopeer_post"].append(silent(deb["post_share"][b], deb["post_ok"][b])
                                                          - silent(nop["post_share"][b], nop["post_ok"][b]))
        fixed = int((~nop["pre_ok"] & nop["post_ok"]).sum())
        broke = int((nop["pre_ok"] & ~nop["post_ok"]).sum())
        split_to_unan = (nop["pre_share"] < 1) & (nop["post_share"] == 1)
        rep[labels] = dict(
            n=n, blind=stats(deb["pre_share"], deb["pre_ok"]), debate=stats(deb["post_share"], deb["post_ok"]),
            nopeer=stats(nop["post_share"], nop["post_ok"]),
            nopeer_fixed=fixed, nopeer_broke=broke, nopeer_binom_p=float(binomtest(fixed, fixed + broke, 0.5).pvalue) if fixed + broke else 1.0,
            nopeer_split_to_unanimous=int(split_to_unan.sum()),
            nopeer_split_to_unanimous_wrong=int((split_to_unan & ~nop["post_ok"]).sum()),
            unanimity_gain_share_reproduced=float(((nop["post_share"] == 1).mean() - (deb["pre_share"] == 1).mean())
                                                  / max((deb["post_share"] == 1).mean() - (deb["pre_share"] == 1).mean(), 1e-9)),
            **{k: dict(value=float(np.mean(v)), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
               for k, v in diffs.items()})
        r = rep[labels]
        print(f"[{labels}] n={n}  blind silent {r['blind']['silent_share']:.2f} ({r['blind']['silent_errors']}/{r['blind']['errors']}) "
              f"unan {r['blind']['unanimous']:.2f} acc {r['blind']['accuracy']:.3f}")
        print(f"   no-peer silent {r['nopeer']['silent_share']:.2f} ({r['nopeer']['silent_errors']}/{r['nopeer']['errors']}) "
              f"unan {r['nopeer']['unanimous']:.2f} acc {r['nopeer']['accuracy']:.3f}  fixed {fixed} broke {broke}")
        print(f"   debate  silent {r['debate']['silent_share']:.2f} ({r['debate']['silent_errors']}/{r['debate']['errors']}) "
              f"unan {r['debate']['unanimous']:.2f} acc {r['debate']['accuracy']:.3f}")
        print(f"   unanimity gain reproduced by no-peer: {r['unanimity_gain_share_reproduced']:.2f}; "
              f"no-peer minus blind silent {r['nopeer_post_minus_pre']}; debate minus no-peer {r['debate_post_minus_nopeer_post']}")
    (ROOT / "results" / "e2_nopeer.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "analyze"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"run": run, "analyze": analyze}[a.stage](a)
