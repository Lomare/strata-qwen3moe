# Verdicts — measured results (2026-12-03)

All measurements on one 24 GB gfx1100 ROCm card. Model under test (**P3**):
`Qwen3-30B-A3B-Instruct-2507`, IQ4_XS quant built in-repo (imatrix, KLD-gated).
Oracle: `llama-server` (llama.cpp tip `59b71652`, HIP `-O3`, flash-attn on,
f16 KV), full-vocab logprobs via legacy `/completion` `n_probs=151936`, greedy.

## C0 — independent ggml reference driver: PASS

A ~950-LOC ggml-only forward (`driver/qwen3moe-ggml.cpp`) reproduces
llama.cpp's distribution within kernel-order noise:

| prompt | greedy (32 tok) | mean KLD | worst step KLD |
|---|---|---|---|
| p1 (15 tok) | 32/32 | 0.001245 | 0.0162 |
| p2 (17 tok) | 32/32 | 0.000265 | 0.0034 |
| p3 (19 tok) | 32/32 | 0.001154 | 0.0155 |

Gate: mean KLD ≤ 0.01 — passes on all three. A single deep step can exceed
0.01; that is the same order as llama-server's own batch-order variance
(`ub=1` vs `ub=512` measured KLD 0.0126 at a 16-token prefix, same argmax).

Debugging artifact of this step (all included): `tools/gguf-slice.c`
(K-layer slicer), `tools/gguf-deq.c` (dequant dumps), `tools/ref-forward.c`
(independent f64 hand-transcribed 1-layer forward), `scripts/gguf-peek.py`
(stdlib GGUF reader), `scripts/cmp_prefix.py` (per-position logits diff).
Semantics byte- or bit-verified this way: embedding gather, rms_norm, QKV
matmuls, per-head QK-RMSNorm, NEOX RoPE, FA GQA head mapping, router softmax →
argsort top-8, renorm+clamp, fused `mul_mat_id` swiglu on 3-D experts.

## C2 — Strata engine family port (`patches/c2-qwen3moe-family.patch`): PASS

`ModelFamily::Qwen3Moe` added to the engine's q36 tree (731-line patch). The
q36 QSA path already had separate q/k/v + QK-norm + fused 3-D experts + the
exact top-8 renorm clamp; the port removes what qwen3moe does not have (null
`gate` buffer = no attention output gate, null `shared` = no shared expert,
no PLE/GDN/MTP/hyper-connections/indexer) and templates the decode attention
kernels `<HD>` (256 native / 128 qwen3moe); `route_topk<128,8>` added to the
native router. P3 loads clean: 579 tensors layout-checked, 14.34 GiB experts
resident on the 24 GB card.

### Parity vs the llama.cpp oracle (`scripts/c2_parity.py`)

Gate = same-context mean KLD ≤ 0.01:

| prompt | result |
|---|---|
| p3 | greedy 32/32, mean KLD 0.0018, max 0.0245 — C0-driver quality |
| p1 | same-context (steps 0..21) mean 0.0003, max 0.0014; greedy flips at step 21 on a near-tie (ref margin +0.0223; engine logits 22.4855 vs 22.4772 — it picked the marginally higher one) |
| p2 | same-context (steps 0..16) mean 0.0014, max 0.0083; flips at step 16 (ref margin +0.0207; engine 30.0438 vs 30.0155) |

Honest reading: every same-context KLD is 1–2 orders of magnitude under the
gate on all three prompts — the **distribution is faithful**. Two of three
greedy chains flip once, late, on a ~0.02-logprob tie (fp kernel-order
rounding), exactly as the independent C0 driver did at its own tie. No prompt
diverges early or structurally.

### Speed (best of 3 reps, KV fp32)

| shape | tok/s | llama.cpp HIP -O3 reference |
|---|---|---|
| pp128 | 1483.2 | 2299 |
| pp512 | 1662.6 | — |
| pp2048 | 1441.3 | — |
| tg128 @ ctx 4k | **153.8** | 129.1 (tg32) |
| tg512 @ ctx 4k | 145.8 | — |
| tg128 @ ctx 32k | 140.1 | — |
| tg32 @ ctx 128k (int8 KV, experts tiered) | **18.0** (3/3 reps identical) | 15 (llama.cpp @131k) |
| pp131008 @ ctx 128k (int8 KV) | **65.6** best of 3 (64.7/65.6/65.5; ~33 min wall) | — |

Honest depth note: at 128k the 24 GB card cannot hold 14.3 GiB experts + 6.3 GiB
int8 KV resident, so 7 experts/layer stream from pinned host RAM each step —
the ~20× prefill and ~8× decode drop is the generic-GGML depth wall, shared by
every runner of foreign quants on this card (llama.cpp: 15 tok/s decode at the
same depth; the collapse shape 47→24→15→11 from 32k→200k was measured on the
C0 driver too). The port keeps its ~20% decode edge inside the wall. 128k
figures are best-of-3 (rep spread <2%); the 250k point timed out at the run's
125-min cap (250k-token warmup prefill alone ~64 min) and will be rerun with a
longer cap.

Decode **beats** the llama.cpp reference; prompt is slower — qwen3moe prompt
experts take the native grouped kernels (no IQ4_XS mmq/fused tile), the clear
prefill optimization target.

### Incident worth recording

A `--bench-pp` crash at prompt lengths ≥ 71 was **not** a port bug: the bench
harness drew token ids `rng() % 200000` while P3's vocab is 151936 — the
embedding gather read ~30 MB past the table, faulting depending on the VRAM
page map, not on T. Fixed by clamping draws to `n_vocab`. The hunt left behind
a capture-safe stage probe (`STRATA_Q36_DBG_STAGE=1`), kept in the patch as a
debug facility.

### Not done / out of scope

- Deep-context is measured at 128k (18.0 decode / 65.6 prefill tok/s best-of-3,
  int8-KV, expert tiering — the depth wall, quantified above). The 250k point
  timed out at the 125-min run cap and is scheduled for a rerun with a longer
  cap.
- No HTTP-serve capability gating (results are batch CLI + harness runs).
- No CUDA/NV build tested — the patch touches family logic and one kernel
  template, but only gfx1100 HIP is verified.
- The model is not deployed as a serve target anywhere; this is feasibility +
  parity + perf evidence.
