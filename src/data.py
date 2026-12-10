"""Stage 1: build the list of question items.

Each item is one (question, evidence condition) pair:
  - PopQA, closed-book (no passages)                         -> setting "popqa:closedbook"
  - HotpotQA asked four times with different evidence (RQ2):
      closedbook : no passages
      full       : 2 gold paragraphs + 8 distractors (10 passages)
      partial    : 1 gold paragraph removed (9 passages)
      distractor : both gold paragraphs removed (8 passages)
Passage order is shuffled once per question, so the gold position carries no signal.
"""

import csv
import json
import random
from pathlib import Path

from .utils import log, stable_rng, write_jsonl

HOTPOT_CONDITIONS = ["closedbook", "full", "partial", "distractor"]


def load_popqa(data_dir):
    rows = []
    csv.field_size_limit(10**7)
    with open(Path(data_dir) / "popQA.tsv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append({
                "qid": f"popqa-{r['id']}",
                "question": r["question"],
                "answers": json.loads(r["possible_answers"]),
                "meta": {"s_pop": int(r["s_pop"]), "o_pop": int(r["o_pop"]), "prop": r["prop"]},
            })
    return rows


def load_hotpot(data_dir):
    rows = []
    with open(Path(data_dir) / "hotpot_dev_distractor.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            gold = set(ex["gold_titles"])
            passages = [{"title": c["title"], "text": " ".join(s.strip() for s in c["sentences"]).strip(),
                         "gold": c["title"] in gold} for c in ex["context"]]
            if sum(p["gold"] for p in passages) != 2:   # keep only clean examples
                continue
            rows.append({
                "qid": f"hotpot-{ex['id']}",
                "question": ex["question"],
                "answers": [ex["answer"]],
                "meta": {"hotpot_type": ex["type"], "level": ex.get("level", "")},
                "passages": passages,
            })
    return rows


def _item(dataset, condition, q, passages):
    return {
        "item_id": f"{dataset}|{condition}|{q['qid']}",
        "qid": q["qid"],
        "dataset": dataset,
        "condition": condition,
        "setting": f"{dataset}:{condition}",
        "question": q["question"],
        "answers": q["answers"],
        "passages": passages,
        "meta": q["meta"],
        "se": False,
    }


def build_items(cfg):
    rng = random.Random(cfg.seed)

    popqa = load_popqa(cfg.data_dir)
    popqa = rng.sample(popqa, min(cfg.n_popqa, len(popqa)))
    hotpot = load_hotpot(cfg.data_dir)
    hotpot = rng.sample(hotpot, min(cfg.n_hotpot, len(hotpot)))
    log(f"sampled {len(popqa)} PopQA and {len(hotpot)} HotpotQA questions")

    items = [_item("popqa", "closedbook", q, []) for q in popqa]
    for q in hotpot:
        r = stable_rng(cfg.seed, q["qid"])
        ps = list(q["passages"])
        r.shuffle(ps)
        gold_titles = [p["title"] for p in ps if p["gold"]]
        dropped = r.choice(gold_titles)
        conds = {
            "closedbook": [],
            "full": ps,
            "partial": [p for p in ps if p["title"] != dropped],
            "distractor": [p for p in ps if not p["gold"]],
        }
        for c in HOTPOT_CONDITIONS:
            items.append(_item("hotpot", c, q, conds[c]))

    # Subset that also gets sampled answers for semantic entropy (RQ3).
    # The same HotpotQA questions are used in every HotpotQA setting so they can be compared.
    se_settings = [s.strip() for s in cfg.se_settings.split(",") if s.strip()]
    se_qids = {}
    for ds, qs in (("popqa", popqa), ("hotpot", hotpot)):
        ids = [q["qid"] for q in qs]
        random.Random(cfg.seed + 7).shuffle(ids)
        se_qids[ds] = set(ids[: cfg.n_se])
    for it in items:
        if it["setting"] in se_settings and it["qid"] in se_qids[it["dataset"]]:
            it["se"] = True

    out = Path(cfg.out_dir) / "items.jsonl"
    write_jsonl(out, items)
    by_setting = {}
    for it in items:
        by_setting[it["setting"]] = by_setting.get(it["setting"], 0) + 1
    log(f"wrote {len(items)} items to {out}: {by_setting}; semantic-entropy items: {sum(i['se'] for i in items)}")
    return items
