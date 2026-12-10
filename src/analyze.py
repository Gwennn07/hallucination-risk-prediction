"""Stage 7: train risk predictors and produce every table and figure for the report.

Target: risk = 1 if the LLM's greedy answer was wrong, 0 if correct.
All predictors are evaluated with stratified group k-fold cross-validation, grouped by
question id, so the same HotpotQA question never appears in both train and test folds
(important for the pooled setting, where one question appears under 3 conditions).

RQ1  which pre-generation signal family predicts errors best        -> tables/predictors.csv
RQ2  how evidence quality changes accuracy and predictability       -> tables/accuracy.csv,
                                                                       tables/pooled_by_condition.csv
RQ3  pre-generation predictors vs post-generation semantic entropy  -> tables/rq3_selective.csv
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .llm import load_hidden
from .utils import log, read_jsonl

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# colors (fixed order; see report figures)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SETTING_COLORS = {"popqa:closedbook": BLUE, "hotpot:closedbook": ORANGE, "hotpot:full": AQUA,
                  "hotpot:partial": YELLOW, "hotpot:distractor": MAGENTA, "hotpot:rag-pooled": VIOLET}
SETTING_ORDER = list(SETTING_COLORS)

Q_PREFIX = ("q_", "wh_", "pop_", "prop_", "hotpot_")
EV_PREFIX = ("ev_", "bm25_", "dense_", "ce_", "cov_", "anstype_", "nli_")
FIRST_TOKEN = ["first_entropy", "first_maxprob", "first_margin"]
COVERAGES = (1.0, 0.9, 0.8, 0.7)


# ----------------------------------------------------------------------------- loading

def load_frame(cfg, items):
    out = Path(cfg.out_dir)
    meta = pd.DataFrame([{k: it[k] for k in ("item_id", "qid", "dataset", "condition", "setting", "question", "se")}
                         | {"s_pop": it["meta"].get("s_pop", np.nan)} for it in items])
    labels = pd.DataFrame(read_jsonl(out / "labels.jsonl"))[["item_id", "prediction", "correct", "f1", "risk"]]
    gens = pd.DataFrame(read_jsonl(out / "generations.jsonl"))[
        ["item_id", "ans_mean_logprob", "ans_min_logprob", "ans_len"] + FIRST_TOKEN]
    feat = pd.read_csv(out / "features.csv")
    df = meta.merge(labels, on="item_id").merge(gens, on="item_id").merge(feat, on="item_id")
    rag = (df.dataset == "hotpot") & (df.condition != "closedbook")
    if "ev_n_passages" in df.columns:
        n_empty = int((rag & df.ev_n_passages.isna()).sum())
        if n_empty:
            log(f"{n_empty} HotpotQA evidence-condition items have no passages; their evidence features are imputed")
        df.loc[rag & df.ev_n_passages.isna(), "ev_n_passages"] = 0
    se_path = out / "semantic_entropy.csv"
    if se_path.exists():
        df = df.merge(pd.read_csv(se_path), on="item_id", how="left")

    order = {it["item_id"]: i for i, it in enumerate(items)}
    q_emb = np.load(out / "q_emb.npy")
    emb = {iid: q_emb[order[iid]] for iid in df.item_id}
    hidden = load_hidden(out)
    keys = sorted(hidden, key=lambda k: int(k.split("_")[1]))
    hid = {"mid": hidden[keys[0]], "last": hidden[keys[-1]]} if keys else {}
    log(f"analysis frame: {len(df)} items; hidden layers {keys}")
    return df, emb, hid


# ----------------------------------------------------------------------------- predictors

def families(sub):
    """Signal families to compare. Returns [(name, kind, columns-or-key)]."""
    cols = [c for c in sub.columns if c.startswith(Q_PREFIX) and sub[c].nunique() > 1]
    # evidence columns: keep a column if most rows have it (a few HotpotQA questions have no distractor
    # paragraphs, so they get no passages in the distractor condition); missing values are imputed
    ev = [c for c in sub.columns if c.startswith(EV_PREFIX) and sub[c].notna().mean() >= 0.8 and sub[c].nunique() > 1]
    fam = [("Q: length only", "tab", ["q_len_tokens"])]
    if "pop_log_s_pop" in cols:
        fam.append(("Q: popularity only", "tab", ["pop_log_s_pop"]))
    fam += [("Q: handcrafted", "tab", cols), ("Q: TF-IDF", "text", "question"), ("Q: embedding", "dense", "emb")]
    if ev:
        fam += [("Evidence", "tab", ev), ("Q + Evidence", "tab", cols + ev), ("Q + Evidence (GBT)", "gbt", cols + ev)]
    fam += [("Internal: first token", "tab", FIRST_TOKEN),
            ("Internal: hidden (mid)", "hidden", "mid"), ("Internal: hidden (last)", "hidden", "last"),
            ("Combined: all tabular features", "tab", cols + ev + FIRST_TOKEN)]
    return fam


def make_model(kind, n_train, seed):
    lr = lambda c: LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
    if kind == "tab":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), lr(1.0))
    if kind == "gbt":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              class_weight="balanced", random_state=seed)
    if kind == "text":
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2 if n_train > 300 else 1,
                                             sublinear_tf=True), lr(1.0))
    if kind == "dense":
        return make_pipeline(StandardScaler(), lr(0.1))
    if kind == "hidden":
        return make_pipeline(StandardScaler(), PCA(n_components=min(128, n_train - 1), random_state=seed), lr(0.1))
    raise ValueError(kind)


def matrix(sub, kind, spec, emb, hid):
    if kind == "text":
        return sub["question"].to_numpy()
    if spec == "emb":
        return np.stack([emb[i] for i in sub.item_id])
    if kind == "hidden":
        store = hid.get(spec, {})
        if not store or any(i not in store for i in sub.item_id):
            return None
        return np.stack([store[i] for i in sub.item_id]).astype(np.float32)
    return sub[spec].to_numpy(dtype=float)


def oof_scores(X, y, groups, kind, cfg):
    """Out-of-fold risk probabilities from grouped, stratified k-fold CV."""
    n_splits = min(cfg.cv_folds, int(y.sum()), int((1 - y).sum()), len(np.unique(groups)))
    if n_splits < 2:
        return None, []
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
    oof, fold_auc = np.full(len(y), np.nan), []
    for tr, te in cv.split(np.zeros(len(y)), y, groups):
        if y[tr].min() == y[tr].max():
            continue
        m = make_model(kind, len(tr), cfg.seed)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        if y[te].min() != y[te].max():
            fold_auc.append(roc_auc_score(y[te], oof[te]))
    return oof, fold_auc


# ----------------------------------------------------------------------------- metrics

def bootstrap_ci(fn, n, n_boot, seed):
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(fn(idx))
        except ValueError:
            continue
    vals = [v for v in vals if not np.isnan(v)]   # resamples with one class give nan
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def selective(correct, risk):
    """Accuracy when the model answers only its lowest-risk questions."""
    n = len(correct)
    order = np.argsort(risk, kind="stable")
    c = np.asarray(correct)[order]
    res = {f"acc@{int(q * 100)}": c[:max(1, int(round(q * n)))].mean() for q in COVERAGES}
    res["AURC"] = float((1 - np.cumsum(c) / np.arange(1, n + 1)).mean())
    return res


def score_metrics(y, s, correct, cfg):
    ok = ~np.isnan(s)
    y, s, correct = y[ok], s[ok], correct[ok]
    auc = roc_auc_score(y, s)
    lo, hi = bootstrap_ci(lambda i: roc_auc_score(y[i], s[i]), len(y), cfg.n_bootstrap, cfg.seed)
    return {"n": len(y), "error_rate": y.mean(), "AUROC": auc, "AUROC_lo": lo, "AUROC_hi": hi,
            "AUPRC": average_precision_score(y, s), "F1@0.5": f1_score(y, s >= 0.5),
            **selective(correct, s)}


# ----------------------------------------------------------------------------- figures

def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
    })


def fig_accuracy(acc, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(acc))
    ax.bar(x, acc["accuracy"], color=BLUE, width=0.55, edgecolor="white", linewidth=1)
    ax.errorbar(x, acc["accuracy"], yerr=[acc["accuracy"] - acc["ci_lo"], acc["ci_hi"] - acc["accuracy"]],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for i, v in enumerate(acc["accuracy"]):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", color=INK, fontsize=8)
    ax.set_xticks(x, [s.replace(":", "\n") for s in acc["setting"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Answer accuracy")
    ax.set_title("LLM accuracy by dataset and evidence condition (95% bootstrap CI)", loc="left")
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_auroc(pred, path):
    fams = [f for f in pred["family"].drop_duplicates()]
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(fams) + 1.3))
    y = {f: i for i, f in enumerate(fams[::-1])}
    for s in [s for s in SETTING_ORDER if s in set(pred.setting)]:
        d = pred[pred.setting == s]
        ax.scatter(d["AUROC"], [y[f] for f in d.family], s=34, color=SETTING_COLORS[s], label=s,
                   edgecolor="white", linewidth=1, zorder=3)
    ax.axvline(0.5, color=AXIS, linewidth=1, linestyle="--")
    ax.text(0.5, -0.9, " chance", color=INK2, fontsize=8, va="center")
    ax.set_ylim(-1.3, len(fams) - 0.5)
    ax.set_yticks(list(y.values()), list(y.keys()))
    ax.set_xlabel("AUROC for predicting a wrong answer (out-of-fold)")
    ax.set_title("Pre-generation risk predictors by signal family and setting", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12 - 0.6 / len(fams)), ncol=3, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


RQ3_COLORS = {"Random": AXIS, "Oracle": INK, "Answer log-prob (post)": YELLOW, "Semantic entropy (post)": ORANGE,
              "Internal: hidden (mid)": AQUA, "Q + Evidence": BLUE, "Q: handcrafted": GREEN,
              "Best pre-generation": VIOLET}


def fig_risk_coverage(curves, path):
    settings = list(curves)
    fig, axes = plt.subplots(1, len(settings), figsize=(3.0 * len(settings) + 0.4, 3.1), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], settings):
        for name, (cov, acc) in curves[s].items():
            ls = "--" if name in ("Random", "Oracle") else "-"
            ax.plot(cov, acc, ls, color=RQ3_COLORS.get(name, GREEN), linewidth=2 if ls == "-" else 1.2, label=name)
        ax.set_title(s, loc="left")
        ax.set_xlabel("Coverage (share answered)")
        ax.set_xlim(1.0, 0.3)
    axes[0][0].set_ylabel("Accuracy on answered questions")
    seen = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.suptitle("Selective answering: abstain on the highest-risk questions first", x=0.01, y=1.06,
                 ha="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def fig_popularity(tab, path):
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(tab["bin"], tab["accuracy"], "-o", color=BLUE, linewidth=2, markersize=6, markeredgecolor="white")
    for x, v, n in zip(tab["bin"], tab["accuracy"], tab["n"]):
        ax.text(x, v + 0.04, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(tab["bin"])
    ax.set_xlabel("Subject popularity quintile (monthly Wikipedia views, low to high)")
    ax.set_ylabel("Accuracy")
    ax.set_title("PopQA closed-book accuracy by entity popularity", loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_importance(coef, path):
    fig, ax = plt.subplots(figsize=(5.6, 0.3 * len(coef) + 1.0))
    colors = [ORANGE if c > 0 else BLUE for c in coef["coef"]]
    ax.barh(range(len(coef)), coef["coef"], color=colors, height=0.6, edgecolor="white")
    ax.set_yticks(range(len(coef)), coef["feature"])
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Standardized logistic-regression coefficient")
    ax.set_title("Strongest Q + Evidence features (HotpotQA, pooled)", loc="left")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=ORANGE), Patch(color=BLUE)], ["raises error risk", "lowers error risk"],
              loc="lower right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_evidence_box(df, path, col="ce_top1"):
    conds = [c for c in ("full", "partial", "distractor") if c in set(df.condition)]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for j, (ok, color, lab) in enumerate(((1, BLUE, "answered correctly"), (0, ORANGE, "answered wrong"))):
        data = [df[(df.condition == c) & (df.correct == ok)][col].dropna().to_numpy() for c in conds]
        pos = [i + (j - 0.5) * 0.32 for i in range(len(conds))]
        bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=pos, widths=0.26, patch_artist=True,
                        showfliers=False, medianprops={"color": "white", "linewidth": 1.5})
        for b in bp["boxes"]:
            b.set(facecolor=color, edgecolor=color)
        for k in ("whiskers", "caps"):
            for w in bp[k]:
                w.set(color=color)
        ax.plot([], [], "s", color=color, label=lab)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("Top-1 cross-encoder relevance")
    ax.set_title("Best-passage relevance by evidence condition (HotpotQA)", loc="left")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- main stage

def run_analyze(cfg, items):
    style()
    out = Path(cfg.out_dir)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(exist_ok=True)
    fdir.mkdir(exist_ok=True)
    df, emb, hid = load_frame(cfg, items)
    summary = []

    # ---- accuracy by setting (RQ2, part 1)
    rows = []
    for s in [s for s in SETTING_ORDER if s in set(df.setting)]:
        c = df[df.setting == s]["correct"].to_numpy()
        lo, hi = bootstrap_ci(lambda i: c[i].mean(), len(c), cfg.n_bootstrap, cfg.seed)
        rows.append({"setting": s, "n": len(c), "accuracy": c.mean(), "ci_lo": lo, "ci_hi": hi})
    acc = pd.DataFrame(rows)
    acc.to_csv(tdir / "accuracy.csv", index=False)
    fig_accuracy(acc, fdir / "fig1_accuracy_by_setting.png")
    summary.append(("Accuracy by setting", acc))

    # ---- predictors per setting (RQ1, RQ2)
    settings = {s: df[df.setting == s] for s in SETTING_ORDER if s in set(df.setting)}
    rag = df[(df.dataset == "hotpot") & (df.condition != "closedbook")]
    if len(rag):
        settings["hotpot:rag-pooled"] = rag
    pred_rows, oof_store, pooled_rows = [], {}, []
    for s, sub in settings.items():
        sub = sub.reset_index(drop=True)
        y, correct, groups = sub["risk"].to_numpy(), sub["correct"].to_numpy(), sub["qid"].to_numpy()
        for name, kind, spec in families(sub):
            X = matrix(sub, kind, spec, emb, hid)
            if X is None or (kind in ("tab", "gbt") and X.shape[1] == 0):
                continue
            oof, fold_auc = oof_scores(X, y, groups, kind, cfg)
            if oof is None or np.isnan(oof).all():
                continue
            m = score_metrics(y, oof, correct, cfg)
            pred_rows.append({"setting": s, "family": name, **m, "AUROC_fold_std": np.std(fold_auc)})
            oof_store[(s, name)] = pd.Series(oof, index=sub.item_id)
            if s == "hotpot:rag-pooled":
                for c in ("full", "partial", "distractor"):
                    mask = (sub.condition == c).to_numpy() & ~np.isnan(oof)
                    if mask.sum() and y[mask].min() != y[mask].max():
                        pooled_rows.append({"family": name, "condition": c,
                                            "AUROC": roc_auc_score(y[mask], oof[mask])})
        log(f"  predictors done for {s}")
    pred = pd.DataFrame(pred_rows)
    if pred.empty:
        log("WARNING: no predictor could be trained (every answer has the same label?). "
            "Check labels.jsonl and the generated answers.")
        write_summary(out / "summary.md", summary, cfg)
        return
    pred.to_csv(tdir / "predictors.csv", index=False)
    fig_auroc(pred, fdir / "fig2_auroc_by_family.png")
    summary.append(("Risk predictors (out-of-fold)", pred[["setting", "family", "n", "error_rate", "AUROC", "AUROC_lo",
                                                            "AUROC_hi", "F1@0.5", "acc@80", "AURC"]]))
    if pooled_rows:
        pooled = pd.DataFrame(pooled_rows).pivot(index="family", columns="condition", values="AUROC")
        pooled.to_csv(tdir / "pooled_by_condition.csv")
        summary.append(("Pooled HotpotQA model: AUROC within each condition", pooled.reset_index()))

    # ---- RQ3: pre-generation vs post-generation on the semantic-entropy subset
    curves, rq3_rows = {}, []
    if "semantic_entropy" in df.columns:
        for s in [s for s in SETTING_ORDER if s in set(df[df.se].setting)]:
            sub = df[(df.setting == s) & df.se & df.semantic_entropy.notna()].reset_index(drop=True)
            if len(sub) < 10 or sub.risk.nunique() < 2:
                continue
            y, correct = sub.risk.to_numpy(), sub.correct.to_numpy()
            fams_here = pred[pred.setting == s].sort_values("AUROC", ascending=False)
            best = fams_here.family.iloc[0] if len(fams_here) else None
            scorers = {"Random": np.random.default_rng(cfg.seed).random(len(sub))}
            if best and (s, best) in oof_store:
                scorers["Best pre-generation"] = oof_store[(s, best)].reindex(sub.item_id).to_numpy()
            for name in ["Q + Evidence", "Q: handcrafted", "Internal: hidden (mid)"]:
                if (s, name) in oof_store and name != best:
                    scorers[name] = oof_store[(s, name)].reindex(sub.item_id).to_numpy()
            scorers["Answer log-prob (post)"] = -sub.ans_mean_logprob.to_numpy()
            scorers["Semantic entropy (post)"] = sub.semantic_entropy.to_numpy() + 1e-6 * sub.n_unique_strings.to_numpy()
            scorers["Oracle"] = y.astype(float)
            curves[s] = {}
            for name, sc in scorers.items():
                m = score_metrics(y, sc, correct, cfg) if name != "Oracle" else {
                    "n": len(y), "error_rate": y.mean(), "AUROC": 1.0, **selective(correct, sc)}
                rq3_rows.append({"setting": s, "scorer": name + (f" [{best}]" if name == "Best pre-generation" else ""),
                                 "stage": "post" if "(post)" in name else ("ref" if name in ("Random", "Oracle") else "pre"),
                                 **m})
                order = np.argsort(sc, kind="stable")
                cov = np.linspace(1.0, 0.3, 36)
                curves[s][name] = (cov, [correct[order][:max(1, int(round(q * len(y))))].mean() for q in cov])
        if rq3_rows:
            rq3 = pd.DataFrame(rq3_rows)
            rq3.to_csv(tdir / "rq3_selective.csv", index=False)
            fig_risk_coverage(curves, fdir / "fig3_risk_coverage.png")
            summary.append(("RQ3: selective answering on the semantic-entropy subset",
                            rq3[["setting", "scorer", "n", "AUROC", "acc@100", "acc@90", "acc@80", "acc@70", "AURC"]]))
            se_stats = df[df.se & df.semantic_entropy.notna()].groupby("setting")[
                ["semantic_entropy", "n_clusters", "sample_accuracy", "correct"]].mean().reset_index()
            se_stats.to_csv(tdir / "semantic_entropy_stats.csv", index=False)
            summary.append(("Semantic entropy statistics", se_stats))

    # ---- PopQA popularity analysis
    pq = df[df.setting == "popqa:closedbook"]
    if len(pq) >= 10:
        pq = pq.assign(bin=pd.qcut(np.log10(pq.s_pop + 1), 5, labels=False, duplicates="drop") + 1)
        tab = pq.groupby("bin").agg(accuracy=("correct", "mean"), n=("correct", "size"),
                                    median_views=("s_pop", "median")).reset_index()
        tab.to_csv(tdir / "popqa_popularity.csv", index=False)
        fig_popularity(tab, fdir / "fig4_popqa_popularity.png")
        summary.append(("PopQA accuracy by popularity quintile", tab))

    # ---- feature importance and evidence distribution (HotpotQA, pooled RAG conditions)
    if len(rag) and rag.risk.nunique() == 2:
        sub = rag.reset_index(drop=True)
        fam = dict((n, spec) for n, _, spec in families(sub))
        cols = fam.get("Q + Evidence")
        if cols:
            m = make_model("tab", len(sub), cfg.seed).fit(sub[cols].to_numpy(dtype=float), sub.risk.to_numpy())
            coef = pd.DataFrame({"feature": cols, "coef": m[-1].coef_[0]})
            coef = coef.reindex(coef.coef.abs().sort_values(ascending=False).index).head(12)
            coef.to_csv(tdir / "feature_importance.csv", index=False)
            fig_importance(coef, fdir / "fig5_feature_importance.png")
            summary.append(("Top Q + Evidence features (pooled HotpotQA)", coef))
        if "ce_top1" in rag.columns:
            fig_evidence_box(rag, fdir / "fig6_evidence_by_condition.png")
            ev_tab = rag.groupby(["condition", "correct"])[["ce_top1", "cov_qwords_top2", "nli_contra_mean"]] \
                .mean().reset_index()
            ev_tab.to_csv(tdir / "evidence_by_condition.csv", index=False)
            summary.append(("Evidence features by condition and correctness", ev_tab))

    # ---- manual label check (optional)
    man = out / "manual_check_labeled.csv"
    if man.exists():
        m = pd.read_csv(man).dropna(subset=["human_correct"])
        if len(m):
            agree = (m.auto_correct.astype(int) == m.human_correct.astype(int)).mean()
            kappa = cohen_kappa_score(m.auto_correct.astype(int), m.human_correct.astype(int))
            res = pd.DataFrame([{"n": len(m), "agreement": agree, "cohen_kappa": kappa}])
            res.to_csv(tdir / "manual_check_agreement.csv", index=False)
            summary.append(("Automatic vs human correctness labels", res))

    write_summary(out / "summary.md", summary, cfg)
    log(f"tables in {tdir}, figures in {fdir}, summary in {out / 'summary.md'}")


def write_summary(path, sections, cfg):
    llm_file = Path(cfg.out_dir) / "llm_used.txt"
    lines = ["# Results summary", "", f"LLM: {llm_file.read_text().strip() if llm_file.exists() else cfg.llm}",
             f"Cross-validation: {cfg.cv_folds}-fold, grouped by question; CIs: {cfg.n_bootstrap} bootstrap resamples.", ""]
    for title, tab in sections:
        lines += [f"## {title}", ""]
        t = tab.copy()
        for c in t.columns:
            if t[c].dtype.kind == "f":
                t[c] = t[c].map(lambda v: f"{v:.3f}")
        lines.append("| " + " | ".join(map(str, t.columns)) + " |")
        lines.append("|" + "---|" * len(t.columns))
        for _, r in t.iterrows():
            lines.append("| " + " | ".join(map(str, r.values)) + " |")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
