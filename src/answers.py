"""Stage 4: decide whether each greedy answer is correct.

Rule (as in Mallen et al., 2023): an answer is correct if, after normalization, any gold
answer or alias appears in it as a whole phrase. Yes/no questions must start with the
right word. Label 1 = "high risk" = the model answered incorrectly.

The stage also writes manual_check.csv: 100 random answers to label by hand, so the
report can state how often the automatic rule agrees with a human.
"""

import collections
import random
import re
from pathlib import Path

import pandas as pd

from .utils import log, read_jsonl, write_jsonl


def normalize(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = pred.split(), gold.split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def judge(pred: str, golds) -> dict:
    p = normalize(pred)
    padded = f" {p} "
    correct, best_f1 = False, 0.0
    for g in golds:
        gn = normalize(g)
        if not gn:
            continue
        best_f1 = max(best_f1, token_f1(p, gn))
        if gn in ("yes", "no"):
            correct |= p.split()[:1] == [gn]
        elif gn == p or f" {gn} " in padded:
            correct = True
    return {"correct": int(correct), "f1": round(best_f1, 4)}


def run_label(cfg, items):
    out_dir = Path(cfg.out_dir)
    gens = {r["item_id"]: r for r in read_jsonl(out_dir / "generations.jsonl")}
    rows = []
    for it in items:
        g = gens.get(it["item_id"])
        if g is None:
            continue
        j = judge(g["prediction"], it["answers"])
        rows.append({"item_id": it["item_id"], "setting": it["setting"], "prediction": g["prediction"], **j,
                     "risk": 1 - j["correct"]})
    write_jsonl(out_dir / "labels.jsonl", rows)

    df = pd.DataFrame(rows)
    acc = df.groupby("setting")["correct"].agg(["mean", "count"])
    log("accuracy by setting:\n" + acc.round(3).to_string())

    # sample for a manual check of the automatic labels (half correct, half incorrect when possible)
    rng = random.Random(cfg.seed)
    by_item = {it["item_id"]: it for it in items}
    pos = [r for r in rows if r["correct"]]
    neg = [r for r in rows if not r["correct"]]
    pick = rng.sample(pos, min(50, len(pos))) + rng.sample(neg, min(50, len(neg)))
    rng.shuffle(pick)
    man = pd.DataFrame([{
        "item_id": r["item_id"], "setting": r["setting"], "question": by_item[r["item_id"]]["question"],
        "gold_answers": " | ".join(by_item[r["item_id"]]["answers"][:5]), "prediction": r["prediction"],
        "auto_correct": r["correct"], "human_correct": ""} for r in pick])
    man.to_csv(out_dir / "manual_check.csv", index=False)
    log(f"wrote {len(man)} rows to manual_check.csv (fill in human_correct with 1/0 and save as manual_check_labeled.csv)")
    return rows
