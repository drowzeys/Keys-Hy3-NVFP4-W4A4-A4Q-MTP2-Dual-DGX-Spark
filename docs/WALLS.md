# The Failure Ledger — why the README's pathway looks the way it does

Every wall hit during bring-up (2026-07-06/07), in order, with the structural fix that
is now baked into the pathway. If you follow README.md verbatim you hit none of these.

## 1. `gpu-memory-utilization` is a plan, not a cap (GB10 unified memory)
vLLM's profile forward pass (sized by `--max-num-batched-tokens`) allocates freely
*before* the util budget is enforced. On discrete GPUs an overshoot = clean CUDA OOM.
On GB10 the GPU allocator and the OS share one 128G pool: the spike starves sshd before
CUDA ever errors → thrash → **watchdog reboot** (we lost node3 once to this).
**Fix:** `BTOK=2048` (default in the launcher). 8192 reboots the node.

## 2. FlashInfer JIT compile OOM at serve time
First use of the cutlass fused-MoE kernel triggers a ninja build with ~20 parallel nvcc
jobs (2–4 G each) on top of 83 G resident weights → OOM-killed build, dead engine.
**Fix:** pre-build on an empty GPU (README step 3) + `MAX_JOBS=6` belt-and-suspenders.

## 3. Marlin ballooning (the W4A16 default path)
The oracle auto-selects MARLIN for weight-only NVFP4 MoE. Marlin's repack roughly
doubles resident weight memory during load — at 90 G/node TP=2 that cannot fit.
**Fix:** don't serve a16 at all. Convert to W4A4 (README 2c) and pin
`--moe-backend flashinfer_cutlass` (native FP4 GEMM — sm_121a has real dense
block-scaled fp4 MMA hardware; the old "gated off" verdict was software arch-lists).

## 4. W4A4 needs activation global scales the checkpoint doesn't have
`kNvfp4Dynamic` = runtime local group-16 scales + a **static per-tensor global** loaded
from the checkpoint (`input_global_scale`). Weight-only checkpoints lack them.
**Fix:** synthesize at 1.0 (README 2c). e4m3's scale range covers observed activation
amax spans (sampled 2–4800 across a real calibrated W4A4 checkpoint) from global=1.0
with zero clipping below amax 2688. Verified: coherence + arithmetic intact.

## 5. Independent gate/up global scales vs fused-w13 kernel
qstream quantized gate_proj and up_proj with independent per-tensor globals (measured
ratios 0.51–1.92). vLLM's fused kernel applies gate's global to both → up_proj weights
effectively wrong by up to ~2× in tail experts (loader even warns).
**Fix:** offline exact rescale of up_proj's fp8 local scales into gate's global
(README 2d; 15,002 tensors; fp32 math, nearest-e4m3 re-encode).

## 6. Post-load repack starves the OS (unified memory again)
Per-layer reorder/swizzle copies during weight repack leave the torch caching allocator
holding blocks the OS thinks are gone; across 80 MoE layers `available` hits 0.
**Fix:** overlay `compressed_tensors_moe_w4a4_nvfp4.py` — `gc.collect()` +
`torch.cuda.empty_cache()` after each layer's repack. Note: a *brief* 0-available spike
right at load end is normal and absorbed by zram — do not panic-kill on one bad tick;
kill only on sustained 0-available with no log progress.

## 7. Stripped tokenizer → both hy_v3 parsers crash
kodelow's tokenizer lacks the tool/think special tokens. The tool parser initializes
per-request → **every** chat completion 500s even without tools.
**Fix:** graft the official Tencent tokenizer (README 2b). Same vocab, complete
special-token map.

## 8. Parser token-name skew (`<think>` vs `<think:opensource>`)
The vLLM 0.24 fork's hy_v3 parsers predate Tencent's `:opensource` token renaming.
**Fix:** overlays patch every tag string to the official names (what the model
actually emits).

## 9. Shell quote-eating on `--speculative-config` JSON
Through ssh → launcher → docker `bash -lc`, unprotected JSON loses its quotes
(`{method:mtp,...}` → 400 on argparse).
**Fix:** the launcher wraps the JSON in embedded single quotes (same class of bug as
systemd's ExecStart quote handling).

## Challenger notes (for stack shoppers)
- **NVIDIA vLLM 26.06 container** (0.22-core + NV backports): has HYV3 arch, hy_v3 tool
  parser, and nvfp4 KV — but **no compressed-tensors FP4 MoE branch**: cannot load this
  checkpoint as-is. `scripts/hy3-ct2modelopt.py` converts CT→modelopt format for it
  (renames + reciprocal scale semantics, verified against its loader source).
- **vllm/vllm-openai:latest** (upstream): has the CT FP4 MoE dispatcher; no A4Q.
  sm_121a kernel coverage untested at time of writing.
