"""A GPT trunk with extra heads that predict tokens further ahead.

**Parallel heads** (Gloeckle et al. 2024, "Better & Faster LLMs via Multi-token
Prediction"). The shared trunk computes h_t. Head k (one extra transformer block, then
the shared unembedding) predicts x_{t+k} from h_t alone, for k = 1..n, and the loss is
the mean of the n cross-entropies. Head 1 is an ordinary language model, so the model
generates as usual. The other heads force the trunk to encode information about the
further future.

**Sequential modules** (DeepSeek-V3, 2024). Module k combines the previous depth's
hidden state with the *embedding of the true token* x_{t+k}:
h^k = Block_k(W_k [RMSNorm(h^{k−1}); RMSNorm(emb(x_{t+k}))]), and predicts x_{t+k+1}. This
keeps the causal chain the parallel heads drop: depth k knows which token came before
the one it predicts.

**Memory.** n heads produce n logit tensors of size (B, T, V). :func:`mtp_backward`
runs each head's forward and backward in turn on a detached copy of the trunk
output, adds up the gradients, and finally backpropagates once through the trunk.
Peak logit memory is one head's, not n, and the gradients are identical. A test
checks this.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab: int = 256
    d: int = 128
    layers: int = 4
    heads: int = 4
    ctx: int = 128
    n_future: int = 1
    mode: str = "parallel"  # or "sequential" (DeepSeek-V3)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.h = h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=True)  # fmt: skip
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class MTPModel(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.ctx, c.d)
        self.trunk = nn.ModuleList(Block(c.d, c.heads) for _ in range(c.layers - 1))
        self.heads = nn.ModuleList(Block(c.d, c.heads) for _ in range(c.n_future))
        if c.mode == "sequential":
            self.merge = nn.ModuleList(nn.Linear(2 * c.d, c.d, bias=False)
                                       for _ in range(c.n_future - 1))  # fmt: skip
        self.ln_f = nn.LayerNorm(c.d)
        self.unembed = nn.Linear(c.d, c.vocab, bias=False)
        self.unembed.weight = self.emb.weight

    def trunk_forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.trunk:
            x = b(x)
        return x

    def head_logits(self, h, k, idx=None, prev=None):
        """Logits of head k (0-based: head 0 predicts the next token).

        Sequential mode: head k > 0 takes the previous depth's state ``prev`` and the
        embeddings of tokens shifted by k, so position t sees x_{t+k}."""
        if self.c.mode == "sequential" and k > 0:
            nxt = torch.roll(idx, -k, dims=1)  # x_{t+k}; positions past the end get masked
            z = torch.cat([F.layer_norm(prev, prev.shape[-1:]),
                           F.layer_norm(self.emb(nxt), prev.shape[-1:])], -1)  # fmt: skip
            s = self.heads[k](self.merge[k - 1](z))
        else:
            s = self.heads[k](h)
        return self.unembed(self.ln_f(s)), s

    def losses(self, idx):
        """Per-head mean cross-entropy, aligned so head k at position t targets x_{t+k+1}."""
        h = self.trunk_forward(idx)
        out, prev = [], h
        for k in range(self.c.n_future):
            logits, prev = self.head_logits(h, k, idx, prev)
            out.append(self._ce(logits, idx, k))
        return out

    @staticmethod
    def _ce(logits, idx, k):
        T = idx.shape[1]
        n = T - k - 1  # positions with a target inside the window
        return F.cross_entropy(logits[:, :n].reshape(-1, logits.shape[-1]),
                               idx[:, k + 1 :].reshape(-1))  # fmt: skip

    def forward(self, idx):
        """Next-token logits (head 0): an ordinary language model."""
        return self.head_logits(self.trunk_forward(idx), 0)[0]


def mtp_backward(model: MTPModel, idx, weights=None):
    """Backward of Σ_k w_k · loss_k holding one head's logits at a time.

    Parallel mode only: the heads share nothing but the trunk output."""
    assert model.c.mode == "parallel"
    n = model.c.n_future
    weights = weights or [1.0 / n] * n
    h = model.trunk_forward(idx)
    hd = h.detach().requires_grad_()
    total = []
    for k in range(n):
        logits, _ = model.head_logits(hd, k)
        loss = model._ce(logits, idx, k)
        (weights[k] * loss).backward()  # frees this head's graph and logits
        total.append(float(loss.detach()))
    h.backward(hd.grad)
    return total
