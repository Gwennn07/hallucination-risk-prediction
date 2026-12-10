"""Stage 6: semantic entropy (Farquhar et al., 2024), the post-generation reference for RQ3.

For each question in the subset we have k sampled answers. Answers are grouped into
meaning clusters: two answers share a cluster when an NLI model says each entails the
other ("bidirectional entailment"), given the question as context. Semantic entropy is
the entropy of the cluster distribution: many clusters = the model keeps changing its
answer = likely confabulation.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification

from .answers import judge, normalize
from .features import _load, nli_label_index, score_pairs
from .utils import log, read_jsonl


def cluster_answers(answers, equivalent):
    """Greedy clustering: each answer joins the first cluster whose representative is equivalent."""
    reps, ids = [], []
    for a in answers:
        for c, r in enumerate(reps):
            if normalize(a) == normalize(r) or equivalent(a, r):
                ids.append(c)
                break
        else:
            reps.append(a)
            ids.append(len(reps) - 1)
    return ids


def entropy_from_ids(ids):
    counts = np.bincount(ids)
    p = counts[counts > 0] / len(ids)
    return float(-(p * np.log(p)).sum())


def run_entropy(cfg, items):
    out_dir = Path(cfg.out_dir)
    samples = {r["item_id"]: r["samples"] for r in read_jsonl(out_dir / "samples.jsonl")}
    se_items = [it for it in items if it["item_id"] in samples]
    if not se_items:
        log("no sampled answers found; skipping semantic entropy")
        return None

    # all NLI pairs needed: every ordered pair of distinct normalized answers per question
    text = lambda q, a: f"Question: {q} Answer: {a}"
    pairs = set()
    for it in se_items:
        uniq = {}
        for a in samples[it["item_id"]]:
            uniq.setdefault(normalize(a), a)
        u = list(uniq.values())
        for a in u:
            for b in u:
                if a != b:
                    pairs.add((text(it["question"], a), text(it["question"], b)))
    pairs = sorted(pairs)
    log(f"semantic entropy: {len(se_items)} questions, {len(pairs)} NLI pairs")

    tok, model = _load(AutoModelForSequenceClassification, cfg.nli_model, half=False)
    _, _, ei = nli_label_index(model)
    logits = score_pairs(tok, model, pairs, bs=64, max_len=128)
    entail = {p: int(np.argmax(l) == ei) for p, l in zip(pairs, logits)}
    del model
    torch.cuda.empty_cache()

    rows = []
    for it in se_items:
        q, ans = it["question"], samples[it["item_id"]]
        eq = lambda a, b: entail.get((text(q, a), text(q, b)), 0) and entail.get((text(q, b), text(q, a)), 0)
        ids = cluster_answers(ans, eq)
        sample_correct = [judge(a, it["answers"])["correct"] for a in ans]
        rows.append({
            "item_id": it["item_id"],
            "semantic_entropy": entropy_from_ids(ids),
            "n_clusters": int(max(ids) + 1),
            "n_unique_strings": len({normalize(a) for a in ans}),
            "sample_accuracy": float(np.mean(sample_correct)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "semantic_entropy.csv", index=False)
    log(f"wrote semantic_entropy.csv; mean SE {df.semantic_entropy.mean():.3f}, "
        f"mean clusters {df.n_clusters.mean():.2f} (max possible {math.log(cfg.k_samples):.2f} nats)")
    return df
