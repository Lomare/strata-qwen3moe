# strata-qwen3moe — a qwen3moe family driver for the Strata engine (measured)

An **independent, unmerged community patch** that makes the
[Strata](https://github.com/Niko1221/Strata) inference engine load and run
standard `qwen3moe` GGUFs — the **Qwen3-30B-A3B** class (128 experts, top-8
softmax-renorm, no PLE/GDN/QSA/MTP machinery) — as a first-class model family
alongside the engine's native families.

Nothing here is official Strata work, and this is not a fork: it is one patch
against the engine tree plus the verification harness that proves what it does.

## Status

| | |
|---|---|
| Patch | `patches/c2-qwen3moe-family.patch` — 731 lines, applies to the engine working tree |
| Verified on | gfx1100 (24 GB), ROCm/HIP build, `-DSTRATA_PORTABLE=ON` |
| Model verified | Qwen3-30B-A3B-Instruct-2507, IQ4_XS (own imatrix build, 14.34 GiB experts resident) |
| Parity | **PASS** — vs llama.cpp full-vocab logprob oracle: same-context mean KLD ≤ 0.0018, all far under the 0.01 gate ([details](VERDICT.md)) |
| Decode | **153.8 tok/s** @4k (llama.cpp HIP -O3 reference on the same card: 129.1) |
| Prefill | 1483 tok/s @pp128 — slower than llama.cpp's 2299; grouped-kernel optimization target, stated honestly |
| Deep ctx (128k, int8-KV) | decode **18.0 tok/s**, pp131008 **65.6 tok/s** (best of 3, spread <2%; ~33 min prefill wall) — vs same-GGUF llama.cpp 15 @131k: the generic-GGML depth wall is shared, the port stays slightly ahead inside it |
| License | MIT (see LICENSE); Strata itself is MIT by its authors |

## Why this exists

Strata's README/engine serve its own model families; upstream policy (issue
#310, closed 2026-10-01) is that other MoE architectures are not planned
because "the kernels and the pack format are built around this model". This
patch is measured evidence for one specific counter-data-point: a grouped-MoE
family that needs **none** of the family-specific machinery (no PLE, no GDN,
no QSA, no MTP, no hyper-connections) fits the existing q36 kernels almost
exactly —

- the QSA path already has separate q/k/v + QK-norm + fused 3-D experts + the
  exact top-8 renorm clamp the Qwen3 router wants;
- "absent feature" is expressed as a null buffer: `gate = null` → no attention
  output gate, `shared = null` → no shared expert;
- the only kernel change is templating decode attention on head_dim
  (`<HD>`: 256 native / 128 qwen3moe) and adding `route_topk<128,8>`.

~700 lines, mostly family-gate + geometry + key-mapping. Full numbers and the
honest caveats: **[VERDICT.md](VERDICT.md)**.

## Layout

```
patches/c2-qwen3moe-family.patch   the port (engine tree, uncommitted by design)
driver/qwen3moe-ggml.cpp           C0: standalone ggml reference forward (~950 LOC),
                                   independent proof the semantics reproduce llama.cpp
scripts/c2_parity.py               C2 gate checker: greedy parity + full-vocab KLD
                                   vs a llama-server oracle
scripts/cmp_prefix.py              per-position logits diff (oracle vs driver/engine)
scripts/gguf-peek.py               stdlib GGUF metadata/tensor reader
scripts/prompts/p{1,2,3}.txt       parity prompts
scripts/build-driver.sh            build the C0 driver against a llama.cpp ggml
tools/gguf-slice.c                 K-layer model slicer (localization)
tools/gguf-deq.c                   ggml dequant dumps
tools/ref-forward.c                independent f64 1-layer forward
```

## Applying the patch

```sh
git clone https://github.com/Niko1221/Strata && cd Strata/engine   # or your pinned tree
git apply /path/to/patches/c2-qwen3moe-family.patch
```

Build the HIP backend as upstream documents (this work used
`-DSTRATA_ENABLE_HIP=ON -DSTRATA_PORTABLE=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100`).
The patch adds family detection at load: a GGUF whose metadata architecture is
`qwen3moe` (or whose tensor keys carry the `qwen3moe.` prefix handled by the
patch) now resolves to `ModelFamily::Qwen3Moe` instead of being rejected.

Run, batch CLI, same bench shapes the engine already had:

```sh
./strata-q36 --model qwen3-30b-a3b-IQ4_XS.gguf --ctx 4096 \
             --bench-pp 512 --bench-tg 128
```

## Reproducing the parity gate

Requirements: a llama.cpp build with `llama-server` (the oracle), the C0
driver built, the patched engine binary, the GGUF.

```sh
python3 scripts/c2_parity.py --prompt-file scripts/prompts/p3.txt \
    --driver  WORKDIR/qwen3moe-ggml \
    --engine  STRATA_ENGINE/build/hip/strata-q36 \
    --gguf    MODELDIR/qwen3-30b-a3b-IQ4_XS.gguf \
    --bin     LLAMA_CPP_BUILD/bin/llama-server
```

It prints greedy id parity over N steps plus mean/per-step full-vocab KLD; the
gate is mean KLD ≤ 0.01. Expect late-chain flips on ~0.02-logprob near-ties —
numerical, not semantic (VERDICT.md explains how to tell).

## Known limits

- Prefill is slower than llama.cpp for this quant (grouped kernels without
  IQ4_XS mmq tiles) — optimization target, not a regression: decode is ahead.
- Deep-context measured at 128k (int8-KV, best of 3 reps): decode 18.0,
  prefill 65.6 tok/s (rep spread <2%) — the generic-GGML depth wall on 24 GB
  (same-GGUF llama.cpp: 15 at 131k). A 250k point timed out at the run's
  125-min cap (its 250k-token warmup prefill alone is ~64 min); a rerun with
  a longer cap is planned.
- One GPU architecture (gfx1100/HIP) and one quant (IQ4_XS) verified. The
  family logic is backend-neutral but untested on CUDA here.
- Verified as batch generation; no serve-path/capability gating done.

## Upstream context

Upstream issue #310 closed foreign-MoE support as not planned. A contribution
question referencing this repo (does a community seam exist, would a PR be
considered) is tracked separately — this README is the evidence half, not the
policy half. If you came from upstream: all numbers above are reproducible
with the files in this repo on a single 24 GB card.
