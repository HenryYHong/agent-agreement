# When should LLM agents hand a question to a human?

Data and code for my Data H195A research project (UC Berkeley, Fall 2026).

Many systems use several LLM agents and send a question to a human only when the agents disagree. That rule misses every case where all the agents give the same wrong answer. I call these silent errors. This project measures how often they happen, how many of them are really wrong answer keys, and which panel setup hides the fewest.

- **RQ1:** When a panel of LLM agents agrees on an answer, how often is it wrong?
- **RQ2:** Which panel setup should decide when a question goes to a human?

## Data

| Data | Size | Where |
|---|---|---|
| HELM Capabilities: every answer from 70 models (69 on MMLU-Pro and Omni-MATH) | 1,000 MMLU-Pro, 446 GPQA, 1,000 Omni-MATH questions | `data/helm/` |
| My Claude panels: Opus 5.5, Sonnet 5.5 and Fable 5.1, 3 blind answers each, then 2 debate rounds | 295 MMLU-Pro questions (100 random in `items.json`, 195 hard or disputed in `hard_items.json`) | `results/e2/` |
| Rethink-alone control: each model revises its own answer twice without seeing the others | Same 295 questions | `results/e2/nopeer.jsonl` |
| Format test: the same questions asked with and without the 10 options | 243 MMLU-Pro questions whose options are all numbers | `results/e7/` |
| Real questions: Natural Questions (open) | 300 questions, 9 answers each | `results/e8/` |
| Real questions: AmbigQA | 300 questions, 9 answers each | `results/e9/` |
| Answer-key checks: blind AI judge verdicts, checks against expert labels, source searches | 57 disputed questions plus controls | `results/labels/` |

**HELM files.** Each `.npz` file lists the models and their companies. `mmlu_pro.npz` and `gpqa.npz` hold, for each question and model, the chosen option, whether HELM graded it right, and the key. `omni_math.npz` holds whether HELM graded each answer right. `mmlu_pro_instances.json` has the MMLU-Pro question text and options, and `omni_answers.json` has each model's final Omni-MATH answer. They were downloaded from HELM's public bucket with `scripts/fetch_helm.py` and `scripts/fetch_helm_omni_answers.py`. The GPQA file has only answer indices and right or wrong, no question text, since GPQA asks that its questions not be posted online in plain text.

**Not included.** These public datasets are read from `data/external/` but not copied here. Download them from Hugging Face if you want to rerun the scripts that use them:

| Dataset | Hugging Face | File the scripts expect |
|---|---|---|
| MMLU-Pro test set | `TIGER-Lab/MMLU-Pro` | `data/external/mmlu_pro_test.parquet` |
| MMLU test set | `cais/mmlu` | `data/external/mmlu_test.parquet` |
| MMLU-Redux (expert labels) | `edinburgh-dawg/mmlu-redux` | `data/external/redux/<subject>.parquet` |
| Natural Questions (open) | `google-research-datasets/nq_open` | `data/external/nq_open/validation.parquet` |
| AmbigQA (light) | `sewon/ambig_qa` | `data/external/ambigqa/light_validation.parquet` |

`data/external/helm_label_meta.npz` and `data/external/ori_mmlu_match.csv` are small files I made that match MMLU-Pro questions to the original MMLU.

**Answer-key corrections are provisional.** The corrected keys come from two blind AI judges (Claude Opus 5.5 and Sonnet 5.5). I treat their verdicts as an upper bound until my own blind human review, with a second reviewer, is done.

## Measures

- **Shared mistakes between two models:** the correlation of whether each model is right, and how often both pick the same wrong option when both are wrong (chance is about 11% with 9 wrong options).
- **Silent error share:** of a panel's mistakes, the share where every agent gave the same wrong answer.
- **AUROC of vote share:** how well the level of agreement separates right answers from wrong ones.
- **Questions answered without a human:** the share of questions a panel can answer alone while keeping errors under 2% (or 5%), using learn-then-test over 200 random half-splits.

## Code

`dd/` holds the shared code (panels, dependence measures, risk control). Each script in `scripts/` writes one set of numbers to `results/`.

| Script | What it does |
|---|---|
| `fetch_helm.py`, `fetch_helm_omni_answers.py` | Download HELM's per-question answers |
| `e1_figures.py` | Shared mistakes between all HELM model pairs, by accuracy and company |
| `e1_helm.py` | Whether a fitted model of shared mistakes predicts how new panels behave |
| `e1_corrected.py`, `e1_bootstrap.py` | The same numbers with corrected answer keys, with 95% intervals |
| `e1_expert_clean.py` | The pair analysis on questions experts confirmed have correct keys |
| `label_adjudicate.py` | Blind AI judges for the disputed MMLU-Pro keys |
| `redux_options.py`, `mv2_overlap.py` | Checks against expert labels and an independent audit |
| `omni_panel.py`, `omni_adjudicate.py` | Top-10 panel on Omni-MATH and its disputed answers |
| `e2_claude_panels.py` | Runs the Claude panels: blind round, then debate |
| `e2_nopeer.py` | The rethink-alone control |
| `e2_analyze.py`, `e2_bootstrap.py`, `e2_coverage.py` | Compares the panel setups, with paired intervals |
| `e3_risk_control.py` | Questions answered without a human at a fixed error limit |
| `e4_heterogeneity.py`, `e4_bootstrap.py` | Whether mixing companies helps at the same accuracy |
| `e5_calibration_size.py` | How many labeled questions it takes to set a cutoff |
| `e7_format.py`, `e7_verify.py`, `e7_adjudicate.py` | Format test, and exact-math checks of the number keys |
| `e8_nq.py` | Natural Questions pilot |
| `e9_controls.py`, `e9_unrescued.py` | AmbigQA checks of the unanimous wrong answers |
| `e0_synthetic.py`, `prop1_sim.py` | Simulation checks |
| `fig_*.py` | Figures |
| `refusal_rate.py` | How often the model provider refuses a question |

## Running it

```
uv sync
uv run python scripts/e1_figures.py
```

The analysis scripts run on the files in this repo. The scripts that query models (`e2_claude_panels.py`, `e2_nopeer.py`, `e7_format.py`, `e8_nq.py`, `label_adjudicate.py` and the other adjudication scripts) need the Claude Code command line and a Claude subscription. Their saved outputs are already in `results/`.
