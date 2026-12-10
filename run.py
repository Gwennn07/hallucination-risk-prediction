"""Run the whole experiment, or selected stages.

    python run.py                       # all stages
    python run.py --smoke               # tiny end-to-end check (writes to outputs_smoke/)
    python run.py --stages analyze      # re-run only the analysis
    python run.py --stages generate,sample --n_hotpot 500

Stages (in order): data, generate, sample, label, features, entropy, analyze.
generate and sample resume where they stopped if the job is resubmitted.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less memory fragmentation

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.config import add_config_args, config_from_args
from src.utils import log, read_jsonl, timed

STAGES = ["data", "generate", "sample", "label", "features", "entropy", "analyze"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", default="all", help="comma-separated stages, or 'all'")
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    stages = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    unknown = set(stages) - set(STAGES)
    if unknown:
        sys.exit(f"unknown stage(s): {unknown}; choose from {STAGES}")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log(f"config: {asdict(cfg)}")
    log(f"stages: {stages}; HF offline: {os.environ.get('HF_HUB_OFFLINE', '0')}")

    items = None
    if "data" in stages:
        with timed("data"):
            from src.data import build_items
            items = build_items(cfg)
    if items is None:
        items = read_jsonl(out / "items.jsonl")
        if not items:
            sys.exit(f"{out / 'items.jsonl'} not found; run the 'data' stage first")

    if "generate" in stages:
        with timed("generate (greedy answers + hidden states)"):
            from src.llm import run_generate
            run_generate(cfg, items)
    if "sample" in stages:
        with timed("sample (answers for semantic entropy)"):
            from src.llm import run_sample
            run_sample(cfg, items)
    if "label" in stages:
        with timed("label"):
            from src.answers import run_label
            run_label(cfg, items)
    if "features" in stages:
        with timed("features"):
            from src.features import run_features
            run_features(cfg, items)
    if "entropy" in stages:
        with timed("entropy"):
            from src.entropy import run_entropy
            run_entropy(cfg, items)
    if "analyze" in stages:
        with timed("analyze"):
            from src.analyze import run_analyze
            run_analyze(cfg, items)
    log("all requested stages finished")


if __name__ == "__main__":
    main()
