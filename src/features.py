"""Stage 5: pre-generation features. None of these look at the model's answer.

Question features (every item)
  length, wh-question type, named entities by type (spaCy NER), capitalized tokens,
  digits, comparison cue words; PopQA: log subject popularity and relation type;
  HotpotQA: bridge vs comparison question.
Question embedding (every item)
  mean-pooled MiniLM sentence embedding of the question (saved to q_emb.npy).
Evidence features (items with passages)
  BM25 scores        lexical match between question and each passage
  dense similarity   cosine similarity of MiniLM embeddings
  cross-encoder      MS MARCO re-ranker relevance scores
  coverage           share of question words / entities found in the passages
  answer type        does the best evidence contain an entity of the type the question
                     asks for (who -> PERSON, when -> DATE, ...)
  NLI agreement      contradiction / entailment between the top-3 passages (DeBERTa MNLI)
  for each score: top-1, top-2, gap between them, mean (and std for BM25).
Internal features come from the LLM's prompt forward pass (see llm.py).
"""

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .utils import log, read_jsonl

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WH_TYPES = ["what", "which", "who", "when", "where", "howmany", "how", "why", "yesno", "other"]
YESNO_START = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had",
               "will", "would", "should"}
COMPARISON_CUES = {"both", "same", "either", "neither", "older", "younger", "earlier", "later", "first",
                   "more", "less", "larger", "smaller", "higher", "lower", "longer", "shorter", "than"}
ENT_GROUPS = {
    "PERSON": {"PERSON"}, "ORG": {"ORG"}, "PLACE": {"GPE", "LOC", "FAC", "NORP"},
    "DATE": {"DATE", "TIME"}, "NUM": {"CARDINAL", "QUANTITY", "MONEY", "PERCENT", "ORDINAL"},
    "WORK": {"WORK_OF_ART", "EVENT", "PRODUCT", "LAW", "LANGUAGE"},
}
EXPECTED_TYPE = {"who": {"PERSON", "ORG", "NORP"}, "when": {"DATE", "TIME"},
                 "where": {"GPE", "LOC", "FAC"}, "howmany": {"CARDINAL", "QUANTITY", "MONEY", "PERCENT"}}
WORD_RE = re.compile(r"\w+")


def wh_type(q: str) -> str:
    t = q.lower().strip()
    words = WORD_RE.findall(t)
    if not words:
        return "other"
    if re.search(r"\bhow (many|much)\b", t):
        return "howmany"
    positions = {}
    for w, label in (("what", "what"), ("which", "which"), ("who", "who"), ("whom", "who"), ("whose", "who"),
                     ("when", "when"), ("where", "where"), ("how", "how"), ("why", "why")):
        m = re.search(rf"\b{w}\b", t)
        if m:
            positions[label] = min(positions.get(label, 10**9), m.start())
    if words[0] in YESNO_START and not positions:
        return "yesno"
    if positions:
        return min(positions, key=positions.get)
    return "yesno" if words[0] in YESNO_START else "other"


def load_spacy(name):
    import spacy
    try:
        return spacy.load(name, disable=["parser", "lemmatizer"])
    except OSError:
        log(f"WARNING: spaCy model {name} not found; entity features will be zero. "
            f"Run: python -m spacy download {name}")
        return None


def spacy_ents(nlp, texts, batch_size=128):
    if nlp is None:
        return [[] for _ in texts]
    return [[(e.text, e.label_) for e in doc.ents] for doc in nlp.pipe(texts, batch_size=batch_size)]


def stopwords():
    try:
        from spacy.lang.en.stop_words import STOP_WORDS
        return set(STOP_WORDS)
    except Exception:
        return set()


# ----------------------------------------------------------------------------- neural encoders

def _load(cls, path, half=True):
    tok = AutoTokenizer.from_pretrained(path)
    model = cls.from_pretrained(path).to(DEVICE).eval()
    if DEVICE == "cuda" and half:
        model.half()
    return tok, model


@torch.no_grad()
def embed_texts(tok, model, texts, bs=128, max_len=256):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1))


@torch.no_grad()
def score_pairs(tok, model, pairs, bs=64, max_len=512):
    """Run a sequence-pair classifier; returns raw logits (n_pairs, n_labels)."""
    out = []
    for i in range(0, len(pairs), bs):
        a, b = zip(*pairs[i:i + bs])
        enc = tok(list(a), list(b), padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        out.append(model(**enc).logits.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1))


def nli_label_index(model):
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    find = lambda key: next(i for name, i in labels.items() if key in name)
    return find("contra"), find("neutral"), find("entail")


def top_stats(prefix, scores):
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    top1 = s[0]
    top2 = s[1] if len(s) > 1 else s[0]
    return {f"{prefix}_top1": top1, f"{prefix}_top2": top2, f"{prefix}_gap": top1 - top2, f"{prefix}_mean": s.mean()}


# ----------------------------------------------------------------------------- main stage

def run_features(cfg, items):
    out_dir = Path(cfg.out_dir)
    stop = stopwords()
    nlp = load_spacy(cfg.spacy_model)

    # ---------- question features
    questions = [it["question"] for it in items]
    uq = sorted(set(questions))
    q_ents = dict(zip(uq, spacy_ents(nlp, uq)))
    rows = []
    for it in items:
        q = it["question"]
        toks = WORD_RE.findall(q)
        wt = wh_type(q)
        ents = q_ents[q]
        f = {"item_id": it["item_id"], "q_len_tokens": len(toks), "q_len_chars": len(q),
             "q_n_ents": len(ents), "q_n_capitalized": sum(t[0].isupper() for t in toks[1:]),
             "q_has_digit": int(any(c.isdigit() for c in q)),
             "q_comparison_cue": int(any(t.lower() in COMPARISON_CUES for t in toks))}
        for w in WH_TYPES:
            f[f"wh_{w}"] = int(wt == w)
        for g, labs in ENT_GROUPS.items():
            f[f"q_ent_{g}"] = sum(1 for _, lab in ents if lab in labs)
        meta = it["meta"]
        if it["dataset"] == "popqa":
            f["pop_log_s_pop"] = math.log10(meta["s_pop"] + 1)
            f[f"prop_{meta['prop'].replace(' ', '_')}"] = 1
        else:
            f["hotpot_comparison"] = int(meta.get("hotpot_type") == "comparison")
        rows.append(f)
    feat = pd.DataFrame(rows).fillna(0)
    log(f"question features: {feat.shape[1] - 1} columns")

    # ---------- question embeddings
    etok, emodel = _load(AutoModel, cfg.embed_model)
    qvec = dict(zip(uq, embed_texts(etok, emodel, uq)))
    np.save(out_dir / "q_emb.npy", np.stack([qvec[q] for q in questions]))

    # ---------- evidence features
    ev_items = [it for it in items if it["passages"]]
    ev_rows = []
    if ev_items:
        ptexts = sorted({f"{p['title']}: {p['text']}" for it in ev_items for p in it["passages"]})
        log(f"evidence features for {len(ev_items)} items ({len(ptexts)} unique passages)")
        pvec = dict(zip(ptexts, embed_texts(etok, emodel, ptexts)))
        p_ents = dict(zip(ptexts, spacy_ents(nlp, ptexts, batch_size=64)))
        del emodel
        torch.cuda.empty_cache()

        rtok, rmodel = _load(AutoModelForSequenceClassification, cfg.rerank_model)
        qp = sorted({(it["question"], f"{p['title']}: {p['text']}") for it in ev_items for p in it["passages"]})
        ce = dict(zip(qp, score_pairs(rtok, rmodel, qp)[:, 0]))
        del rmodel
        torch.cuda.empty_cache()

        # rank passages by cross-encoder score; pick top-3 for NLI agreement
        ranked = {}
        for it in ev_items:
            pts = [f"{p['title']}: {p['text']}" for p in it["passages"]]
            ranked[it["item_id"]] = sorted(pts, key=lambda t: -ce[(it["question"], t)])
        nli_pairs = sorted({(a, b) for r in ranked.values() for a in r[:3] for b in r[:3] if a != b})
        ntok, nmodel = _load(AutoModelForSequenceClassification, cfg.nli_model, half=False)
        ci, _, ei = nli_label_index(nmodel)
        logits = score_pairs(ntok, nmodel, nli_pairs, bs=32)
        probs = torch.softmax(torch.tensor(logits), -1).numpy() if len(nli_pairs) else np.zeros((0, 3))
        nli = {pair: (pr[ci], pr[ei]) for pair, pr in zip(nli_pairs, probs)}
        del nmodel
        torch.cuda.empty_cache()

        for it in ev_items:
            q = it["question"]
            pts = [f"{p['title']}: {p['text']}" for p in it["passages"]]
            q_words = [w for w in WORD_RE.findall(q.lower()) if w not in stop]
            bm25 = BM25Okapi([[w for w in WORD_RE.findall(t.lower()) if w not in stop] or ["_"] for t in pts])
            bm = bm25.get_scores(q_words) if q_words else np.zeros(len(pts))
            dense = [float(qvec[q] @ pvec[t]) for t in pts]
            ces = [float(ce[(q, t)]) for t in pts]
            top = ranked[it["item_id"]]
            f = {"item_id": it["item_id"], "ev_n_passages": len(pts),
                 "ev_len_words": sum(len(t.split()) for t in pts)}
            f.update(top_stats("bm25", bm))
            f["bm25_std"] = float(np.std(bm))
            f.update(top_stats("dense", dense))
            f.update(top_stats("ce", ces))
            f["ce_n_positive"] = sum(s > 0 for s in ces)
            top2_words = set(WORD_RE.findall(" ".join(top[:2]).lower()))
            all_text = " ".join(pts).lower()
            all_words = set(WORD_RE.findall(all_text))
            f["cov_qwords_top2"] = np.mean([w in top2_words for w in q_words]) if q_words else 0.0
            f["cov_qwords_all"] = np.mean([w in all_words for w in q_words]) if q_words else 0.0
            qe = [e for e, _ in q_ents[q]]
            f["cov_qents_all"] = np.mean([e.lower() in all_text for e in qe]) if qe else 1.0
            exp = EXPECTED_TYPE.get(wh_type(q))
            f["anstype_known"] = int(exp is not None)
            n_match = sum(1 for t in top[:2] for _, lab in p_ents[t] if exp and lab in exp)
            f["anstype_count_top2"] = n_match
            f["anstype_present_top2"] = int(n_match > 0)
            pair_vals = [nli[(a, b)] for a in top[:3] for b in top[:3] if a != b]
            f["nli_contra_mean"] = float(np.mean([c for c, _ in pair_vals])) if pair_vals else 0.0
            f["nli_contra_max"] = float(np.max([c for c, _ in pair_vals])) if pair_vals else 0.0
            f["nli_entail_mean"] = float(np.mean([e for _, e in pair_vals])) if pair_vals else 0.0
            ev_rows.append(f)
    else:
        del emodel

    ev = pd.DataFrame(ev_rows)
    if len(ev):
        feat = feat.merge(ev, on="item_id", how="left")
    feat.to_csv(out_dir / "features.csv", index=False)
    log(f"wrote features.csv: {feat.shape[0]} rows x {feat.shape[1] - 1} features")
    return feat
