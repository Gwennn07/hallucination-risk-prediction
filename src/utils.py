"""Small shared helpers: JSONL I/O, timing, logging, stable randomness."""

import hashlib
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextmanager
def timed(name: str):
    t0 = time.time()
    log(f"START {name}")
    yield
    log(f"DONE  {name} ({(time.time() - t0) / 60:.1f} min)")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stable_rng(seed: int, *keys) -> random.Random:
    """A random generator that depends only on the seed and the keys, so the same
    question is always shuffled the same way, whatever order items are processed in."""
    h = int(hashlib.md5("|".join(map(str, keys)).encode()).hexdigest()[:8], 16)
    return random.Random(seed * 1_000_003 + h)
