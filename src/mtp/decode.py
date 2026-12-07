"""Self-speculative decoding with the extra heads (blockwise parallel decoding, Stern et
al. 2018; used for MTP models in Gloeckle et al. 2024). Greedy, and exactly lossless.

At each forward pass over the current sequence plus the pending draft:
1. **verify** the draft. Draft token i is accepted while head 0 (the ordinary LM), read
   at the position just before it, would have chosen the same token. The first
   mismatch rejects the rest of the draft.
2. head 0 at the last accepted position gives one more token, which is always right;
3. heads 1..n−1 at that same position propose the **next draft**.

Every pass adds (accepted + 1) tokens, and the output is token-for-token what plain
greedy decoding with head 0 produces. With a KV cache each pass costs about one decoding
step, so tokens per pass is the speed-up bound. This code recomputes without a cache
and reports that ratio, not wall-clock time.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def _all_heads(model, seq):
    h = model.trunk_forward(seq[None, -model.c.ctx :])
    out, prev = [], h
    for k in range(model.c.n_future):
        logits, prev = model.head_logits(h, k, seq[None, -model.c.ctx :], prev)
        out.append(logits[0].argmax(-1))
    return out  # n tensors of shape (T,)


@torch.no_grad()
def greedy(model, prompt, n_new):
    seq = prompt.clone()
    for _ in range(n_new):
        seq = torch.cat([seq, model(seq[None, -model.c.ctx :])[0, -1:].argmax(-1)])
    return seq[len(prompt) :]


@torch.no_grad()
def blockwise(model, prompt, n_new):
    assert model.c.mode == "parallel", "sequential modules need the true next token"
    seq, draft, passes, accepted = prompt.clone(), [], 0, []
    while len(seq) - len(prompt) < n_new:
        cur = torch.cat([seq, torch.tensor(draft, dtype=seq.dtype, device=seq.device)])
        preds = _all_heads(model, cur)
        passes += 1
        off = len(cur) - min(len(cur), model.c.ctx)  # index shift if the window was cut
        base = len(seq) - 1 - off
        a = 0
        while a < len(draft) and int(preds[0][base + a]) == draft[a]:
            a += 1
        accepted.append(a)
        seq = torch.cat([seq, torch.tensor(draft[:a], dtype=seq.dtype, device=seq.device)])
        p = base + a  # last accepted position in cur's coordinates
        seq = torch.cat([seq, preds[0][p : p + 1].to(seq.dtype)])
        draft = [int(preds[k][p]) for k in range(1, model.c.n_future)]
    out = seq[len(prompt) : len(prompt) + n_new]
    return out, {"passes": passes, "tokens_per_pass": n_new / passes,
                 "mean_accepted": sum(accepted) / len(accepted)}  # fmt: skip
