# Predicting Hallucination Risk Before an LLM Answers

Final project for NLP (Fall 2026), Siqi Peng, Old Dominion University.

Large language models often give confident wrong answers ("hallucinations") when evidence is weak, missing,
or misleading. Most detectors work *after* generation and often need many sampled answers. This project asks
whether the risk can be predicted *before* the model answers, from the question and the retrieved evidence,
and how close such cheap predictors come to an expensive post-generation method (semantic entropy).

## Research questions

1. **RQ1** Which pre-generation signals best predict whether the LLM will answer incorrectly: features of the
   question alone, or features of the retrieved evidence?
2. **RQ2** How does evidence quality (both gold paragraphs, one removed, or distractors only) change the LLM's
   error rate and how predictable that risk is?
3. **RQ3** How close does a pre-generation predictor come to semantic entropy (Farquhar et al., 2024) when the
   model abstains on its 10%, 20% and 30% riskiest questions?

## Pipeline

```
data ──> generate ──> sample ──> label ──> features ──> entropy ──> analyze
```

| Stage | What it does | Output |
|---|---|---|
| `data` | samples 2,000 PopQA questions (closed-book) and 1,000 HotpotQA questions; each HotpotQA question is asked under 4 evidence conditions: `closedbook`, `full` (2 gold + 8 distractor paragraphs), `partial` (1 gold removed), `distractor` (both gold removed) | `items.jsonl` |
| `generate` | greedy answer from the LLM (default Qwen2.5-7B-Instruct); records first-token entropy and the last-prompt-token hidden state (middle and last layer) from the prompt forward pass, plus the answer's log-probability | `generations.jsonl`, `hidden/` |
| `sample` | 10 sampled answers for 300 questions in 3 settings (for semantic entropy) | `samples.jsonl` |
| `label` | answer is correct if a gold answer/alias appears in it (Mallen et al., 2023); risk label = wrong answer | `labels.jsonl`, `manual_check.csv` |
| `features` | question features (wh-type, spaCy entities, length, popularity), question embedding, evidence features (BM25, dense similarity, cross-encoder relevance, word/entity coverage, answer-type match, NLI agreement between top passages) | `features.csv`, `q_emb.npy` |
| `entropy` | semantic entropy: clusters sampled answers by bidirectional entailment with DeBERTa-large-MNLI | `semantic_entropy.csv` |
| `analyze` | trains risk predictors per signal family with 5-fold cross-validation grouped by question; AUROC with bootstrap CIs, F1, risk-coverage curves; all tables and figures | `tables/`, `figures/`, `summary.md` |

Models: `Qwen/Qwen2.5-7B-Instruct` (falls back to `Qwen2.5-3B-Instruct` on GPUs under 24 GB),
`sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `microsoft/deberta-large-mnli`,
spaCy `en_core_web_sm`.

Data: [PopQA](https://github.com/AlexTMallen/adaptive-retrieval) (Mallen et al., 2023) and the HotpotQA
distractor dev set (Yang et al., 2018). Both are downloaded by `scripts/prepare.py`.

## Running on ODU Wahab

```bash
# 1. on the login node (needs internet), once
git clone <this repo> && cd hallucination-risk
bash scripts/setup_env.sh          # conda env + packages + datasets + models (~15 min, ~25 GB)
mkdir -p logs

# 2. quick check (tiny data, real models)
sbatch scripts/job.sbatch --smoke
tail -f logs/halluc-risk-<jobid>.out   # should end with "all requested stages finished"

# 3. full experiment (about 1.5-3 h on a V100, under 1 h on an A100)
sbatch scripts/job.sbatch
#   or on an A100 80GB node:  sbatch -p high-gpu-mem scripts/job.sbatch
```

The `generate` and `sample` stages save progress as they go. If a job stops, submit it again and it continues.
To redo only the analysis: `sbatch scripts/job.sbatch --stages analyze`.

### Manual label check (optional, recommended)

`outputs/manual_check.csv` holds 100 answers. Fill the `human_correct` column with 1/0, save it as
`outputs/manual_check_labeled.csv`, then run `--stages analyze` again: the summary will report agreement and
Cohen's kappa between the automatic rule and your labels.

### Troubleshooting

| Problem | Fix |
|---|---|
| CUDA out of memory | the code already splits batches; if it persists add `--max_batch_tokens 16000` |
| "NVIDIA driver too old" | reinstall torch with CUDA 11.8 (see the comment in `scripts/setup_env.sh`) |
| many empty answers warning | try `--dtype fp32 --llm Qwen/Qwen2.5-3B-Instruct`, or run on `high-gpu-mem` (bf16) |
| model not found offline | rerun `python scripts/prepare.py` on the login node with the same `HF_HOME` |

## Outputs

`outputs/summary.md` collects every result table. Figures in `outputs/figures/`:
accuracy by setting, AUROC by signal family, risk-coverage curves (RQ3), PopQA accuracy by popularity,
feature importance, and evidence relevance by condition.

## Repository layout

```
run.py                 entry point (stages, resume, config overrides)
src/config.py          all settings
src/data.py            dataset loading and evidence conditions
src/prompts.py         prompt template
src/llm.py             greedy generation, hidden states, sampling
src/answers.py         correctness labels
src/features.py        pre-generation features
src/entropy.py         semantic entropy
src/analyze.py         predictors, metrics, tables, figures
scripts/prepare.py     downloads (login node)
scripts/setup_env.sh   environment setup
scripts/job.sbatch     Slurm job
```

## References

- Farquhar et al. (2024). Detecting hallucinations in large language models using semantic entropy. *Nature*.
- Jeong et al. (2024). Adaptive-RAG. *NAACL*.
- Ji et al. (2024). LLM internal states reveal hallucination risk faced with a query. *BlackboxNLP*.
- Kadavath et al. (2022). Language models (mostly) know what they know. arXiv:2207.05221.
- Mallen et al. (2023). When not to trust language models. *ACL*.
- Wen et al. (2025). Know your limits: A survey of abstention in large language models. *TACL*.
- Yang et al. (2018). HotpotQA. *EMNLP*.
