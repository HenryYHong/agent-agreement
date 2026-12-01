"""E9 follow-up: the pooled panel's unanimous errors on AmbigQA that AmbigQA's own answers do not rescue.

The category and note for each item were written by reading the question, the gold answers and the
panel's answer; the notes about later events are public facts (sources in the comments). This is a
reading, not a model judge run, and should be checked by a person before it carries weight.
Writes results/e9_unrescued.json and prints LaTeX rows for the appendix table.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES = {
    # changed after the questions were collected (NQ, 2016-2017)
    "amb520": ("changed", "The league phase has 36 teams since 2024--25; the group stage had 32 before."),
    "amb1555": ("changed", "Vogtle Units 3 and 4 entered service in 2023 and 2024; the gold is Watts Bar 2 (2016)."),
    "amb1374": ("changed", "Neymar passed Pel\\'e's FIFA-counted total in September 2023."),
    "amb1570": ("changed", "Padr\\'on retired in 2019; Pumariega has led the college since 2021."),
    "amb190": ("changed", "Darryl Keen retired in 2021."),
    "amb269": ("changed", "The gold is the 2017--18 date; the answer moves every season."),
    "amb535": ("changed", "England reached the quarterfinals in 2018 and 2022."),
    "amb920": ("changed", "The visa-free count changes every year."),
    "amb462": ("changed", "The Lakers won their 17th title in 2020."),
    "amb711": ("changed", "The most-streamed artist changes from month to month."),
    "amb1102": ("changed", "Paul Ryan left in 2019; Mike Johnson has been Speaker since 2023."),
    # another reading of the question
    "amb1051": ("reading", "Klose holds the World Cup record; Ronaldo holds the career record."),
    "amb1145": ("reading", "Announced at BlizzCon on 3 November 2017, free from 14 November 2017."),
    # same answer, missed by the rule-based grader
    "amb1991": ("grader", "Same answer; the grader does not equate U.S.\\ with United States."),
    "amb428": ("grader", "Same answer: tallest from 1931 to 1970."),
    "amb777": ("grader", "Same ratio stated in the order the question asks (length to width)."),
    "amb179": ("grader", "Same answer in other words."),
    # gold answer wrong or a fragment
    "amb455": ("gold", "Franklin introduced the terms; Faraday did not."),
    "amb383": ("gold", "Duggan won the first men's Rumble (1988); Asuka won the first women's (2018)."),
    "amb1593": ("gold", "The gold answers are sentence fragments; vanillin is the standard answer."),
    # possibly the panel's mistake
    "amb368": ("panel", "The panel names the band (The Toyes), not its writers."),
    "amb638": ("panel", "Disputed: Ricci brought Western paintings, Castiglione taught the techniques at court."),
}
LABEL = {"changed": "Changed since 2017", "reading": "Other reading", "grader": "Grader miss",
         "gold": "Gold wrong or fragment", "panel": "Panel partial or disputed"}


def tex(s):
    return re.sub(r'"([^"]*)"', r"``\1''", str(s)).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("–", "--")


def main():
    r = json.loads((ROOT / "results/e9_ambigqa.json").read_text())
    rescued_not = {x["id"] for x in r["unanimous_wrong_ambigqa"]}
    rows = [x for x in r["unanimous_wrong_original"] if x["id"] in rescued_not]
    assert {x["id"] for x in rows} == set(NOTES), "item set changed; redo the reading"
    out = [dict(id=x["id"], question=x["question"], gold=x["gold"], panel=x["panel"], category=NOTES[x["id"]][0],
                note=NOTES[x["id"]][1]) for x in rows]
    order = list(LABEL)
    out.sort(key=lambda d: (order.index(d["category"]), d["id"]))
    counts = {c: sum(d["category"] == c for d in out) for c in order}
    (ROOT / "results/e9_unrescued.json").write_text(json.dumps(dict(counts=counts, items=out,
        provenance="hand reading (assistant), 19 Nov 2026; needs a human check"), indent=1, ensure_ascii=False))
    print(counts)
    for c in order:
        print(f"\\midrule\n\\multicolumn{{4}}{{l}}{{\\textit{{{LABEL[c]} ({counts[c]})}}}} \\\\")
        for d in out:
            if d["category"] == c:
                gold = "; ".join(d["gold"][:2])
                print(f"{tex(d['question'])} & {tex(gold)} & {tex(d['panel'])} & {d['note']} \\\\")


if __name__ == "__main__":
    main()
