"""Download datasets and models. Run this ONCE on the login node (it needs internet);
the GPU job then runs offline.

    python scripts/prepare.py                 # datasets + all models
    python scripts/prepare.py --skip_models   # datasets only
    python scripts/prepare.py --no_small_llm  # skip the 3B fallback model (only safe on GPUs with >= 24 GB)

Models go to the Hugging Face cache ($HF_HOME, default ~/.cache/huggingface).
Point HF_HOME at a folder with ~25 GB free before running.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import Config  # noqa: E402

POPQA_URL = "https://raw.githubusercontent.com/AlexTMallen/adaptive-retrieval/main/data/popQA.tsv"
HOTPOT_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
IGNORE = ["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*",
          "rust_model*", "*.tflite", "coreml/*", "*.gguf"]


def get_popqa(data_dir: Path):
    out = data_dir / "popQA.tsv"
    if out.exists():
        print("PopQA already downloaded")
        return
    try:
        urllib.request.urlretrieve(POPQA_URL, out)
    except Exception as e:
        print(f"GitHub download failed ({e}); trying Hugging Face")
        from datasets import load_dataset
        ds = load_dataset("akariasai/PopQA", split="test").to_pandas()
        ds.to_csv(out, sep="\t", index=False)
    print(f"PopQA -> {out}")


def get_hotpot(data_dir: Path):
    out = data_dir / "hotpot_dev_distractor.jsonl"
    if out.exists():
        print("HotpotQA already downloaded")
        return
    rows = []
    try:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        for ex in ds:
            ctx = ex["context"]
            ctx = [{"title": t, "sentences": s} for t, s in zip(ctx["title"], ctx["sentences"])] \
                if isinstance(ctx, dict) else [{"title": c["title"], "sentences": c["sentences"]} for c in ctx]
            sf = ex["supporting_facts"]
            gold = sorted(set(sf["title"] if isinstance(sf, dict) else [x["title"] for x in sf]))
            rows.append({"id": ex["id"], "question": ex["question"], "answer": ex["answer"], "type": ex["type"],
                         "level": ex["level"], "context": ctx, "gold_titles": gold})
    except Exception as e:
        print(f"Hugging Face download failed ({e}); trying the official HotpotQA file")
        raw = data_dir / "hotpot_dev_distractor_v1.json"
        urllib.request.urlretrieve(HOTPOT_URL, raw)
        for ex in json.load(open(raw, encoding="utf-8")):
            rows.append({"id": ex["_id"], "question": ex["question"], "answer": ex["answer"], "type": ex["type"],
                         "level": ex["level"], "context": [{"title": t, "sentences": s} for t, s in ex["context"]],
                         "gold_titles": sorted({t for t, _ in ex["supporting_facts"]})})
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"HotpotQA distractor dev: {len(rows)} questions -> {out}")


def get_models(names):
    from huggingface_hub import snapshot_download
    for name in names:
        print(f"downloading {name} ...")
        snapshot_download(repo_id=name, ignore_patterns=IGNORE)
    print("models ready")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=Config.data_dir)
    p.add_argument("--skip_models", action="store_true")
    p.add_argument("--no_small_llm", action="store_true")
    a = p.parse_args()
    data_dir = Path(a.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    get_popqa(data_dir)
    get_hotpot(data_dir)
    if not a.skip_models:
        c = Config()
        names = [c.llm, c.embed_model, c.rerank_model, c.nli_model]
        if not a.no_small_llm:
            names.append(c.small_llm)
        get_models(names)
    try:
        import spacy
        spacy.load(Config.spacy_model)
        print("spaCy model ready")
    except OSError:
        print(f"spaCy model missing: run  python -m spacy download {Config.spacy_model}")


if __name__ == "__main__":
    main()
