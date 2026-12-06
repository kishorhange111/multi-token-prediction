import pytest
import torch

from mtp import Config, MTPModel, blockwise, greedy, mtp_backward


def _model(n=3, mode="parallel", seed=0):
    torch.manual_seed(seed)
    return MTPModel(Config(vocab=32, d=32, layers=3, heads=2, ctx=64, n_future=n, mode=mode))


def test_head_k_targets_the_token_k_plus_one_ahead():
    m = _model(n=3)
    idx = torch.randint(0, 32, (2, 20))
    h = m.trunk_forward(idx)
    for k in range(3):
        logits, _ = m.head_logits(h, k)
        manual = torch.nn.functional.cross_entropy(
            logits[:, : 20 - k - 1].reshape(-1, 32), idx[:, k + 1 :].reshape(-1)
        )
        assert torch.allclose(m.losses(idx)[k], manual)


@pytest.mark.parametrize("mode", ["parallel", "sequential"])
def test_no_head_sees_its_target(mode):
    """Changing token t+k+1 must not change head k's logits at position t."""
    m = _model(n=3, mode=mode).eval()
    idx = torch.randint(0, 32, (1, 16))
    t = 5
    for k in range(3):
        alt = idx.clone()
        alt[0, t + k + 1] = (alt[0, t + k + 1] + 1) % 32
        h1, h2 = m.trunk_forward(idx), m.trunk_forward(alt)
        prev1 = prev2 = None
        for j in range(k + 1):
            l1, prev1 = m.head_logits(h1, j, idx, prev1 if j else h1)
            l2, prev2 = m.head_logits(h2, j, alt, prev2 if j else h2)
        assert torch.allclose(l1[0, t], l2[0, t], atol=1e-5)


def test_sequential_module_does_see_the_intermediate_token():
    """DeepSeek-style depth 1 at position t is given x_{t+1}; parallel head 1 is not."""
    for mode, sees in [("sequential", True), ("parallel", False)]:
        m = _model(n=2, mode=mode).eval()
        idx = torch.randint(0, 32, (1, 16))
        alt = idx.clone()
        alt[0, 6] = (alt[0, 6] + 1) % 32  # x_{t+1} for t = 5
        h1, h2 = m.trunk_forward(idx), m.trunk_forward(alt)
        l1, _ = m.head_logits(h1, 1, idx, h1)
        l2, _ = m.head_logits(h2, 1, alt, h2)
        assert (not torch.allclose(l1[0, 5], l2[0, 5], atol=1e-6)) == sees


def test_memory_efficient_backward_matches_the_plain_one():
    m1, m2 = _model(n=4), _model(n=4)
    idx = torch.randint(0, 32, (3, 24))
    sum(m1.losses(idx)).div(4).backward()
    mtp_backward(m2, idx)
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters(), strict=True):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n


@pytest.mark.parametrize("n", [2, 4])
def test_blockwise_decoding_is_lossless(n):
    m = _model(n=n).eval()
    prompt = torch.randint(0, 32, (10,))
    ref = greedy(m, prompt, 40)
    out, stats = blockwise(m, prompt, 40)
    assert torch.equal(out, ref)
    assert stats["passes"] <= 40 and stats["tokens_per_pass"] >= 1


def test_blockwise_with_perfect_heads_takes_n_tokens_per_pass():
    """On a deterministic sequence a trained model's heads all agree, so every draft is
    accepted and each pass yields n tokens."""
    torch.manual_seed(0)
    m = MTPModel(Config(vocab=8, d=32, layers=2, heads=2, ctx=64, n_future=3))
    seq = torch.arange(64) % 8  # 0 1 2 ... 7 0 1 ...
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(300):
        opt.zero_grad()
        mtp_backward(m, seq[None])
        opt.step()
    m.eval()
    out, stats = blockwise(m, seq[:8], 30)
    assert torch.equal(out, torch.arange(8, 38) % 8)
    assert stats["tokens_per_pass"] > 2.5


def test_window_shift_keeps_decoding_lossless():
    m = _model(n=3).eval()
    prompt = torch.randint(0, 32, (60,))  # near the 64-token context limit
    assert torch.equal(blockwise(m, prompt, 20)[0], greedy(m, prompt, 20))
