"""Top-10 HELM panel on Omni-MATH, voting with the final \\boxed{} answers (free-answer deferral analysis).

Answers come from data/helm/omni_answers.json (fetch_helm_omni_answers.py: last \\boxed{}, normalized).
The panel is the 10 models with the highest HELM accuracy. Its answer is the plurality normalized
answer (ties go to the higher-ranked model), and it is right when HELM scored the highest-ranked
model giving that answer correct, as dd.dependence.panel_outcomes does for MMLU-Pro. Two vote
conventions:
  parsed_only  only parsed answers vote; vote share = plurality count / number parsed, so a problem
               where every parsed answer agrees is unanimous even with fewer than ten parsed
               (this reproduces the paper's 28% / 2.9% / 0.81 and 1.3% / 0.84)
  dissent      an unparsed answer is a vote that agrees with no one; vote share = count / 10
HELM's grader sometimes scores the same normalized answer right for one model and wrong for another, so
the plurality's grade depends on which model counts; the any-supporter rule and the other order of the
o3/o4-mini accuracy tie are reported as sensitivity checks.
Corrected labels (results/labels/omni_judgments.json): on problems where both judges back the
models' consensus or call the two answers the same value, every model giving the consensus answer
is scored correct; problems the judges split on are dropped. Also the top-10 MMLU-Pro panel for
comparison. Writes results/omni_panel.json.
"""
import collections
import importlib.util
import json
from pathlib import Path

import numpy as np

from dd import dependence as dep
from dd.data import load
from dd.metrics import auroc

spec = importlib.util.spec_from_file_location("e1c", Path(__file__).with_name("e1_corrected.py"))
e1c = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1c)
ROOT = Path(__file__).resolve().parent.parent


def corrected(ids, A, C):
    by = collections.defaultdict(set)
    for r in json.loads((ROOT / "results/labels/omni_judgments.json").read_text()):
        by[r["id"]].add(r["verdict"])
    consensus = {c["id"]: c["consensus"] for c in json.loads((ROOT / "results/labels/omni_contested.json").read_text())}
    C, keep = C.copy(), np.ones(len(ids), bool)
    for j, iid in enumerate(ids):
        v = by.get(iid)
        if v in ({"consensus"}, {"same"}):
            C[j] = C[j] | np.array([a == consensus[iid] for a in A[j]])
        elif v is not None and len(v) > 1:
            keep[j] = False
    return C, keep, sum(v in ({"consensus"}, {"same"}) for v in by.values())


def panel(A, C, top, rows, parsed_only, rule="first"):
    share, ok, n_parsed, mixed = [], [], [], 0
    for j in rows:
        votes = [(A[j][k] if A[j][k] is not None else f"unparsed{k}", bool(C[j, k])) for k in top
                 if A[j][k] is not None or not parsed_only]
        n_parsed.append(sum(A[j][k] is not None for k in top))
        if not votes:
            share.append(0.0); ok.append(False); continue
        count = collections.Counter(a for a, _ in votes)
        best = max(count.values())
        plurality = next(a for a, _ in votes if count[a] == best)
        support = [c for a, c in votes if a == plurality]
        mixed += len(set(support)) > 1
        share.append(best / len(votes)); ok.append(support[0] if rule == "first" else any(support))
    share, ok, n_parsed = np.array(share), np.array(ok), np.array(n_parsed)
    unan = share == 1
    return dict(n=len(ok), accuracy=float(ok.mean()), unanimous=float(unan.mean()), errors=int((~ok).sum()),
                silent_errors=int((unan & ~ok).sum()), silent_share=float((unan & ~ok).sum() / max((~ok).sum(), 1)),
                error_when_unanimous=float((~ok[unan]).mean()) if unan.any() else 0.0, auroc=auroc(share, ok),
                unanimous_with_fewer_than_10_parsed=int((unan & (n_parsed < 10)).sum()),
                plurality_graded_both_ways=mixed,
                problems_with_no_parsed_answer=int((n_parsed == 0).sum()))


def mmlu_top10(gold, keep, A, top):
    share, ok = dep.panel_outcomes(A[keep][:, top], gold[keep])
    unan = share == 1
    return dict(n=int(keep.sum()), accuracy=float(ok.mean()), unanimous=float(unan.mean()), errors=int((~ok).sum()),
                silent_errors=int((unan & ~ok).sum()), silent_share=float((unan & ~ok).sum() / (~ok).sum()), auroc=auroc(share, ok))


def main():
    d = json.loads((ROOT / "data/helm/omni_answers.json").read_text())
    ids, A, C0 = d["ids"], d["answers"], np.array(d["correct"])
    top = np.argsort(-C0.mean(0))[:10]
    Cc, keep, credited = corrected(ids, A, C0)
    all_rows, kept_rows = np.arange(len(ids)), np.flatnonzero(keep)
    out = dict(top10_models=[d["models"][k] for k in top],
               parsed_share_all_models=float(np.mean([[a is not None for a in row] for row in A])),
               parsed_share_top10=float(np.mean([[A[j][k] is not None for k in top] for j in all_rows])),
               top10_mean_model_accuracy=dict(original=float(C0[:, top].mean()), credited=float(Cc[:, top].mean())),
               credited_problems=credited, dropped_problems=int((~keep).sum()))
    for conv in ("parsed_only", "dissent"):
        out[conv] = dict(original=panel(A, C0, top, all_rows, conv == "parsed_only"),
                         corrected=panel(A, Cc, top, kept_rows, conv == "parsed_only"))
    # sensitivity: the plurality counts as right if HELM scored any model giving it correct
    out["parsed_only_any_supporter"] = dict(original=panel(A, C0, top, all_rows, True, "any"),
                                            corrected=panel(A, Cc, top, kept_rows, True, "any"))
    # o3 and o4-mini tie on accuracy (0.713); the other order of the tie changes whose grade counts
    alt = np.argsort(-C0.mean(0), kind="stable")[:10]
    out["parsed_only_other_tie_order"] = dict(original=panel(A, C0, alt, all_rows, True),
                                              corrected=panel(A, Cc, alt, kept_rows, True))
    m = load("mmlu_pro")
    mtop = np.argsort(-m["correct"].mean(0))[:10]
    gj, kj, _ = e1c.corrected_labels(m, "judges")
    gr, kr, _ = e1c.corrected_labels(m, "relabel")
    out["mmlu_pro_top10"] = dict(original=mmlu_top10(m["gold"], np.ones(len(m["gold"]), bool), m["answers"], mtop),
                                 judges=mmlu_top10(gj, kj, m["answers"], mtop), relabel=mmlu_top10(gr, kr, m["answers"], mtop))
    (ROOT / "results/omni_panel.json").write_text(json.dumps(out, indent=1))
    print(f"parsed: all models {out['parsed_share_all_models']:.3f}, top-10 {out['parsed_share_top10']:.3f}; "
          f"credited {credited}, dropped {out['dropped_problems']}")
    for conv in ("parsed_only", "dissent", "parsed_only_any_supporter", "parsed_only_other_tie_order"):
        for lab, r in out[conv].items():
            print(f"{conv:26s} {lab:9s} n {r['n']} acc {r['accuracy']:.3f} unan {r['unanimous']:.3f} err {r['errors']} "
                  f"silent {r['silent_errors']} ({r['silent_share']:.4f}) AUROC {r['auroc']:.3f} "
                  f"unanimous with <10 parsed {r['unanimous_with_fewer_than_10_parsed']} graded both ways {r['plurality_graded_both_ways']}")
    for lab, r in out["mmlu_pro_top10"].items():
        print(f"MMLU-Pro top-10 {lab:9s} n {r['n']} acc {r['accuracy']:.3f} unan {r['unanimous']:.3f} err {r['errors']} "
              f"silent {r['silent_errors']} ({r['silent_share']:.4f}) AUROC {r['auroc']:.3f}")


if __name__ == "__main__":
    main()
