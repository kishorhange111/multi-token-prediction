"""Train byte-level models with 1, 2 or 4 future-token heads and compare them (GPU).

    python -m mtp.train --arms n1 n2 n4 n4seq --out results

The data is the Python standard library's source, byte-level: always present and in the
code domain, where Gloeckle et al. found multi-token prediction helps most. Every arm
has the same trunk (d 512, 8 layers counting the head block, context 512), batch, step
count and data order. Reported for each arm:
- next-token validation loss in bits per byte (head 0; the model as a plain LM);
- each extra head's own validation loss;
- for parallel heads, tokens per forward pass of lossless self-speculative decoding
  on held-out prompts;
- training throughput, since each extra head costs one more block.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

from .decode import blockwise
from .model import Config, MTPModel, mtp_backward

ARMS = {"n1": (1, "parallel"), "n2": (2, "parallel"), "n4": (4, "parallel"),
        "n4seq": (4, "sequential")}  # fmt: skip


def corpus():
    root = os.path.dirname(os.__file__)
    files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    files = [f for f in files if "site-packages" not in f and "dist-packages" not in f]
    val = [f for i, f in enumerate(files) if i % 20 == 0]  # split by file
    tr = [f for i, f in enumerate(files) if i % 20 != 0]
    read = lambda fs: np.frombuffer(b"\n".join(open(f, "rb").read() for f in fs), np.uint8)
    return read(tr), read(val)


def batches(data, B, T, steps, seed):
    g = np.random.default_rng(seed)
    for _ in range(steps):
        ix = g.integers(0, len(data) - T - 1, B)
        yield torch.from_numpy(np.stack([data[i : i + T] for i in ix]).astype(np.int64))


@torch.no_grad()
def evaluate(model, val, a, dev):  # noqa: D103
    model.eval()
    sums = [0.0] * model.c.n_future
    n = 0
    for x in batches(val, a.batch, a.ctx, 40, seed=123):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            ls = model.losses(x.to(dev))
        sums = [s + float(v) for s, v in zip(sums, ls, strict=True)]
        n += 1
    model.train()
    return [s / n / math.log(2) for s in sums]  # bits per byte


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decode-prompts", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = True
    tr, val = corpus()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    done = {json.loads(x)["arm"] for x in open(path)} if os.path.exists(path) else set()
    for arm in a.arms:
        if arm in done:
            continue
        n, mode = ARMS[arm]
        torch.manual_seed(0)
        c = Config(vocab=256, d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx, n_future=n,
                   mode=mode)  # fmt: skip
        model = MTPModel(c).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
        hist, t0 = [], time.time()
        for step, x in enumerate(batches(tr, a.batch, a.ctx, a.steps, seed=0)):
            f = min(1, (step + 1) / 200) * (
                0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps))
            )
            for g in opt.param_groups:
                g["lr"] = a.lr * f
            x = x.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                if mode == "parallel":
                    ls = mtp_backward(model, x)
                else:
                    losses = model.losses(x)
                    sum(losses).div(n).backward()
                    ls = [float(v) for v in losses]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 500 == 0 or step == a.steps - 1:
                row = {"step": step, "train": ls, "val_bpb": evaluate(model, val, a, dev),
                       "elapsed_s": time.time() - t0}  # fmt: skip
                hist.append(row)
                print(arm, json.dumps(row), flush=True)
        secs = time.time() - t0
        res = {"arm": arm, "n_future": n, "mode": mode, "train_s": secs,
               "tokens_per_s": a.steps * a.batch * a.ctx / secs,
               "params": sum(p.numel() for p in model.parameters()),
               "val_bpb": hist[-1]["val_bpb"], "history": hist, "config": vars(a)}  # fmt: skip
        if mode == "parallel" and n > 1:
            model.eval()
            g = np.random.default_rng(7)
            stats = []
            for i in g.integers(0, len(val) - 300, a.decode_prompts):
                prompt = torch.from_numpy(val[i : i + 128].astype(np.int64)).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    _, s = blockwise(model, prompt, 128)
                stats.append(s)
            res["tokens_per_pass"] = float(np.mean([s["tokens_per_pass"] for s in stats]))
            res["mean_accepted"] = float(np.mean([s["mean_accepted"] for s in stats]))
        with open(path, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(
            "RESULT",
            json.dumps({k: v for k, v in res.items() if k not in ("history", "config")}),
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
