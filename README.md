# multi-token-prediction

Multi-token prediction from scratch: parallel future-token heads, DeepSeek-V3 sequential MTP modules, a memory-efficient backward, and lossless self-speculative decoding.

## Results

Byte-level models are trained on the Python standard library source, using
6,000 steps of 32 × 512 bytes (98M bytes) on one L4 on Colab. Every arm shares the trunk
(d = 512), the data order and the step count. Validation is bits per byte (bpb) on
held-out files. Self-speculative decoding generates 128 bytes from held-out prompts
and is exactly lossless: the output equals greedy decoding with the next-token head.
The raw numbers are in [`results/results.jsonl`](results/results.jsonl).

| arm | params | next-token val bpb | future-token val bpb (t+2, t+3, t+4) | throughput | self-spec. tokens / pass |
|---|---|---|---|---|---|
| `n1` — next-token only (baseline) | 25.6M | **1.154** | — | 126k tok/s | — |
| `n2` — 2 parallel heads | 28.8M | **1.209** | 1.83 | 106k tok/s | 1.84 |
| `n4` — 4 parallel heads | 35.1M | **1.367** | 1.98, 2.50, 2.90 | 85k tok/s | 2.74 |
| `n4seq` — 4 sequential modules (DeepSeek-V3) | 36.6M | **1.172** | 1.20, 1.23, 1.24 | 79k tok/s | — |

**What this shows**

- **At this scale, extra heads cost next-token quality.** Two parallel heads raise
  next-token bpb by 4.8% (1.154 → 1.209), and four by 18.5% (1.367). Gloeckle et al.
  report that multi-token prediction pays off only from several billion parameters;
  a 25M-parameter model does not have the capacity to spare. The results agree.
- **Sequential modules nearly remove that cost.** DeepSeek-V3-style modules condition
  each future prediction on the embedding of the previous true token. With them,
  next-token bpb rises only 1.6% (1.172), and the future-token losses are far lower
  (1.20–1.24 against 1.98–2.90 for parallel heads), because each module sees the token
  it is predicting after. They need that true token, so they cannot draft
  for self-speculation.
- **Parallel heads give a free decoding speed-up.** With four heads, greedy decoding
  accepts on average 1.77 drafted bytes per forward pass, so it produces **2.74 tokens
  per pass**. Two heads give 1.84. The output is identical to plain greedy decoding.
  With a KV cache, each pass costs about one decoding step, so this is the upper bound
  on the speed-up.
- **Training cost grows with heads.** Each head is one more transformer block plus an
  unembedding, so throughput falls from 126k to 85k tokens/s with four parallel heads.
  For parallel heads, the memory-efficient backward detaches the trunk output and
  back-propagates one head at a time, so only one head's logits are held at once.

Caveat: the standard library is a small corpus for 98M bytes of training. The training
loss ends far below the validation loss for every arm, so the models are partly
memorizing. The comparison between arms is controlled, but absolute bpb is not
comparable with published byte-level models.
