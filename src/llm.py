"""Stages 2 and 3: run the LLM.

generate (greedy, every item):
  - the answer the model gives (used to label correct / incorrect)
  - pre-generation internal signals, read from the single forward pass over the prompt
    *before* any answer token exists: entropy / max-probability of the first-token
    distribution, and the hidden state of the last prompt token at chosen layers
  - post-generation baseline: mean log-probability of the generated answer tokens
sample (semantic-entropy subset only):
  - k sampled answers per question at temperature cfg.se_temperature

Both stages write results as they go and skip finished items when restarted,
so a job that hits its time limit can simply be resubmitted.
"""

from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .prompts import render_prompt
from .utils import append_jsonl, log, read_jsonl


# ----------------------------------------------------------------------------- loading

def pick_dtype(name: str):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def choose_llm(cfg) -> str:
    """Use the smaller model automatically when the GPU cannot hold the 7B model."""
    if torch.cuda.is_available():
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"GPU: {torch.cuda.get_device_name(0)}, {mem_gb:.0f} GB")
        if mem_gb < 24 and "7B" in cfg.llm:
            log(f"GPU has < 24 GB; switching LLM from {cfg.llm} to {cfg.small_llm}")
            return cfg.small_llm
    else:
        log("WARNING: no GPU found; generation will be very slow")
    return cfg.llm


def _dtype_kwarg(dtype):
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
    return {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}


def load_llm(path, dtype_name="auto"):
    dtype = pick_dtype(dtype_name)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, **_dtype_kwarg(dtype))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    log(f"loaded {path} as {next(model.parameters()).dtype} on {model.device}")
    return tok, model


def eos_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = ids if isinstance(ids, list) else [ids]
    ids = [i for i in ids if i is not None]
    if tok.eos_token_id is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return ids


# ----------------------------------------------------------------------------- hidden-state capture

def find_layers(model):
    for attr in ("model.layers", "model.decoder.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for a in attr.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise ValueError("could not find the decoder layers of this model")


class LastTokenCapture:
    """Forward hooks that keep the hidden state of the last prompt token.
    Only the prefill pass (sequence length > 1) is recorded, i.e. the state the model
    is in right before it writes the first answer token. Prompts are left-padded,
    so the last position is the last prompt token for every row."""

    def __init__(self, model, rel_depths):
        layers = find_layers(model)
        n = len(layers)
        self.layer_ids = sorted({min(n - 1, max(0, round(r * n) - 1)) for r in rel_depths})
        self.store, self.active = {}, False
        for i in self.layer_ids:
            layers[i].register_forward_hook(self._hook(i))
        log(f"reading hidden states from layers {self.layer_ids} of {n}")

    def _hook(self, i):
        def hook(module, inputs, output):
            if not self.active or i in self.store:
                return
            h = output[0] if isinstance(output, (tuple, list)) else output
            if h.dim() == 3 and h.shape[1] > 1:
                self.store[i] = h[:, -1, :].float().cpu().numpy()
        return hook


# ----------------------------------------------------------------------------- batching

def make_batches(lengths, max_tokens, max_bs, extra, mult=1):
    """Group items of similar length; each batch stays under max_tokens padded tokens."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    batches, cur, cur_max = [], [], 0
    for i in order:
        need = lengths[i] + extra
        new_max = max(cur_max, need)
        if cur and (new_max * (len(cur) + 1) * mult > max_tokens or len(cur) + 1 > max_bs):
            batches.append(cur)
            cur, new_max = [], need
        cur.append(int(i))
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def run_with_oom_retry(fn, idx):
    """Run fn on a batch; on CUDA out-of-memory, split the batch in half and retry."""
    try:
        return fn(idx)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idx) == 1:
            raise
        log(f"OOM on batch of {len(idx)}; splitting")
        mid = len(idx) // 2
        a, b = run_with_oom_retry(fn, idx[:mid]), run_with_oom_retry(fn, idx[mid:])
        return a + b


def _clean(text: str) -> str:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    text = lines[0].replace("**", "").strip() if lines else ""
    for prefix in ("Answer:", "answer:", "A:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.rstrip(".").strip()


def _answer_len(row, stop):
    for t, tid in enumerate(row):
        if int(tid) in stop:
            return t
    return len(row)


# ----------------------------------------------------------------------------- greedy stage

@torch.no_grad()
def _greedy(model, tok, prompts, cfg, cap, stop):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
              return_token_type_ids=False).to(model.device)
    gc = GenerationConfig(max_new_tokens=cfg.max_new_tokens, do_sample=False, num_beams=1,
                          pad_token_id=tok.pad_token_id, eos_token_id=list(stop),
                          return_dict_in_generate=True, output_logits=True)
    cap.store, cap.active = {}, True
    out = model.generate(**enc, generation_config=gc)
    cap.active = False

    seqs = out.sequences[:, enc["input_ids"].shape[1]:]
    logits = out.logits if getattr(out, "logits", None) is not None else out.scores
    first = torch.log_softmax(logits[0].float(), dim=-1)
    probs = first.exp()
    top2 = probs.topk(2, dim=-1).values
    first_entropy = -(probs * first).sum(-1)

    step_lp = torch.stack([torch.log_softmax(logits[t].float(), -1).gather(1, seqs[:, t:t + 1]).squeeze(1)
                           for t in range(seqs.shape[1])], dim=1).cpu().numpy()
    res = []
    for b in range(len(prompts)):
        n = _answer_len(seqs[b].tolist(), stop)
        lp = step_lp[b, :n] if n > 0 else step_lp[b, :1]
        res.append({
            "raw": tok.decode(seqs[b, :n], skip_special_tokens=True),
            "first_entropy": float(first_entropy[b]),
            "first_maxprob": float(top2[b, 0]),
            "first_margin": float(top2[b, 0] - top2[b, 1]),
            "ans_mean_logprob": float(lp.mean()),
            "ans_min_logprob": float(lp.min()),
            "ans_len": int(n),
            "hidden": {lid: cap.store[lid][b].astype(np.float16) for lid in cap.layer_ids},
        })
    return res


def run_generate(cfg, items):
    out_dir = Path(cfg.out_dir)
    gen_path, hid_dir = out_dir / "generations.jsonl", out_dir / "hidden"
    hid_dir.mkdir(parents=True, exist_ok=True)
    done = {r["item_id"] for r in read_jsonl(gen_path)}
    todo = [it for it in items if it["item_id"] not in done]
    log(f"greedy generation: {len(done)} done, {len(todo)} to go")
    if not todo:
        return

    llm = choose_llm(cfg)
    tok, model = load_llm(llm, cfg.dtype)
    (out_dir / "llm_used.txt").write_text(llm)
    cap = LastTokenCapture(model, [float(x) for x in cfg.hidden_depths.split(",")])
    stop = set(eos_ids(model, tok)) | {tok.pad_token_id}

    prompts = [render_prompt(tok, it) for it in todo]
    lengths = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    log(f"prompt length: median {int(np.median(lengths))}, max {max(lengths)} tokens")
    batches = make_batches(lengths, cfg.max_batch_tokens, cfg.max_batch_size, cfg.max_new_tokens)

    chunk_id = len(list(hid_dir.glob("chunk_*.npz")))
    buf_rows, buf_hidden, n_done = [], [], 0
    for bi, idx in enumerate(batches):
        res = run_with_oom_retry(lambda ix: _greedy(model, tok, [prompts[i] for i in ix], cfg, cap, stop), idx)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for i, r in zip(idx, res):
            buf_hidden.append((todo[i]["item_id"], r.pop("hidden")))
            buf_rows.append({"item_id": todo[i]["item_id"], "prediction": _clean(r["raw"]), **r})
        n_done += len(idx)
        if len(buf_rows) >= 256 or bi == len(batches) - 1:
            np.savez(hid_dir / f"chunk_{chunk_id:04d}.npz",
                     item_ids=np.array([h[0] for h in buf_hidden]),
                     **{f"layer_{lid}": np.stack([h[1][lid] for h in buf_hidden]) for lid in cap.layer_ids})
            append_jsonl(gen_path, buf_rows)   # rows are written after their hidden states
            chunk_id += 1
            log(f"  {n_done}/{len(todo)} items; e.g. Q: {todo[idx[0]]['question'][:60]!r} -> {buf_rows[-1]['prediction']!r}")
            buf_rows, buf_hidden = [], []

    preds = [r["prediction"] for r in read_jsonl(gen_path)]
    empty = sum(1 for p in preds if not p.strip())
    if empty > 0.2 * len(preds):
        log(f"WARNING: {empty}/{len(preds)} empty answers. Check the model / dtype (try --dtype fp32 or bf16).")
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- sampling stage

@torch.no_grad()
def _sample(model, tok, prompts, cfg, stop, n):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
              return_token_type_ids=False).to(model.device)
    gc = GenerationConfig(max_new_tokens=cfg.max_new_tokens, do_sample=True, temperature=cfg.se_temperature,
                          top_p=cfg.se_top_p, top_k=0, num_return_sequences=n,
                          pad_token_id=tok.pad_token_id, eos_token_id=list(stop))
    seqs = model.generate(**enc, generation_config=gc)[:, enc["input_ids"].shape[1]:]
    seqs = seqs.view(len(prompts), n, -1)
    res = []
    for b in range(len(prompts)):
        outs = []
        for k in range(n):
            row = seqs[b, k].tolist()
            outs.append(_clean(tok.decode(row[:_answer_len(row, stop)], skip_special_tokens=True)))
        res.append(outs)
    return res


def run_sample(cfg, items):
    out_path = Path(cfg.out_dir) / "samples.jsonl"
    done = {r["item_id"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["se"] and it["item_id"] not in done]
    log(f"sampling: {len(done)} done, {len(todo)} to go (k={cfg.k_samples})")
    if not todo:
        return
    llm_file = Path(cfg.out_dir) / "llm_used.txt"
    llm = llm_file.read_text().strip() if llm_file.exists() else choose_llm(cfg)
    tok, model = load_llm(llm, cfg.dtype)
    stop = set(eos_ids(model, tok)) | {tok.pad_token_id}
    torch.manual_seed(cfg.seed)

    # samples are drawn in rounds of at most 5 per prompt, so one long prompt never needs
    # memory for all k sequences at once
    chunk = min(5, cfg.k_samples)
    prompts = [render_prompt(tok, it) for it in todo]
    lengths = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    batches = make_batches(lengths, cfg.max_batch_tokens, max(1, cfg.max_batch_size // chunk),
                           cfg.max_new_tokens, mult=chunk)
    n_done = 0
    for idx in batches:
        res = [[] for _ in idx]
        for start in range(0, cfg.k_samples, chunk):
            n = min(chunk, cfg.k_samples - start)
            part = run_with_oom_retry(lambda ix: _sample(model, tok, [prompts[i] for i in ix], cfg, stop, n), idx)
            for r, p in zip(res, part):
                r.extend(p)
        append_jsonl(out_path, [{"item_id": todo[i]["item_id"], "samples": s} for i, s in zip(idx, res)])
        n_done += len(idx)
        if n_done % 50 < len(idx):
            log(f"  {n_done}/{len(todo)} items; e.g. {res[0][:4]}")
    del model
    torch.cuda.empty_cache()


def load_hidden(out_dir):
    """Return {layer_key: {item_id: vector}} from the saved chunks."""
    store = {}
    for f in sorted((Path(out_dir) / "hidden").glob("chunk_*.npz")):
        z = np.load(f, allow_pickle=False)
        ids = z["item_ids"]
        for key in z.files:
            if key.startswith("layer_"):
                d = store.setdefault(key, {})
                for i, v in zip(ids, z[key]):
                    d[str(i)] = v
    return store
