"""Experiment settings. Every field can be overridden from the command line
(see run.py), e.g. `python run.py --n_hotpot 500 --llm Qwen/Qwen2.5-3B-Instruct`."""

from dataclasses import dataclass, fields


@dataclass
class Config:
    # ---- paths ----
    data_dir: str = "data"          # popQA.tsv and hotpot_dev_distractor.jsonl (made by scripts/prepare.py)
    out_dir: str = "outputs"        # everything the pipeline writes

    # ---- models (Hugging Face ids or local paths) ----
    llm: str = "Qwen/Qwen2.5-7B-Instruct"                      # the LLM whose errors we predict
    small_llm: str = "Qwen/Qwen2.5-3B-Instruct"                # used automatically if the GPU has < 24 GB
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"  # question / passage embeddings
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # question-passage relevance
    nli_model: str = "microsoft/deberta-large-mnli"              # passage agreement + semantic entropy
    spacy_model: str = "en_core_web_sm"                          # NER for question/answer-type features

    # ---- data sizes ----
    n_popqa: int = 2000             # PopQA questions (closed-book)
    n_hotpot: int = 1000            # HotpotQA questions; each is asked under 4 evidence conditions
    n_se: int = 300                 # questions per setting that also get sampled answers (RQ3)
    se_settings: str = "popqa:closedbook,hotpot:full,hotpot:distractor"

    # ---- generation ----
    max_new_tokens: int = 32
    k_samples: int = 10             # sampled answers per question for semantic entropy
    se_temperature: float = 1.0
    se_top_p: float = 0.95
    max_batch_tokens: int = 12000   # padded prompt+answer tokens per batch (fits a 16 GB V100 with the 3B model)
    max_batch_size: int = 16
    dtype: str = "auto"             # auto | bf16 | fp16 | fp32
    hidden_depths: str = "0.5,1.0"  # which decoder layers to read (fraction of depth): middle and last

    # ---- analysis ----
    cv_folds: int = 5
    n_bootstrap: int = 1000
    seed: int = 42

    # ---- misc ----
    smoke: bool = False             # tiny run to check the pipeline end to end

    def apply_smoke(self):
        """Shrink everything so the whole pipeline runs in a few minutes."""
        self.n_popqa, self.n_hotpot, self.n_se, self.k_samples = 40, 20, 10, 4
        self.cv_folds, self.n_bootstrap = 3, 100
        self.out_dir = self.out_dir.rstrip("/") + "_smoke"


def add_config_args(parser):
    """Expose every Config field as --field on an argparse parser."""
    for f in fields(Config):
        if f.type in (bool, "bool"):
            parser.add_argument(f"--{f.name}", action="store_true", default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            parser.add_argument(f"--{f.name}", type=typ, default=f.default)


def config_from_args(args) -> Config:
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    if cfg.smoke:
        cfg.apply_smoke()
    return cfg
