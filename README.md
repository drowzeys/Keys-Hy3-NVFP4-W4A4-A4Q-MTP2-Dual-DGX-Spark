# Keys-Hy3 NVFP4 W4A4 + A4Q + MTP2 on Dual DGX-Spark

Tencent **Hy3** (295B MoE, 21B active, 80 layers, 192 experts top-8, 256K ctx) serving on
**two NVIDIA DGX Spark (GB10, sm_121a, 128G unified)** over a 200G RoCE fabric at TP=2 —
with **W4A4 native-FP4 expert GEMMs** (flashinfer-cutlass), **nvfp4 4-bit KV cache**,
**A4Q native-fp4 attention** (jethac fork), **MTP k=2 speculative decoding**, and the
official **hy_v3 tool + reasoning parsers**.

This README is the **one-shot correct pathway** — every step below is required and
sufficient; every dead-end we hit is documented in [docs/WALLS.md](docs/WALLS.md) so you
(or your agent) never repeat them.

## Results (see results/ for raw outputs)

- Weights: **83.4 GiB/node** at TP=2 (no marlin ballooning — native FP4 path)
- KV pool: **406K tokens** (nvfp4) at util 0.85 with the full 262144-token window open
- Coherence: 3/3 (facts, verse, arithmetic-with-working) — synthesized W4A4 scales hold
- Single-stream (eager, no MTP): **11.7 tok/s**, TTFT 0.25 s warm
- C2/C4 aggregate: 21.8 / 32.8 tok/s (see results/ for the full battery incl. MTP k=2,
  GSM8K-50, C1–C8, and TTFT context sweep to 250K)

## Hardware prerequisites

- 2× DGX Spark / ASUS GX10 (GB10, 128 GB unified, ConnectX-7)
- Direct 200G link or switch fabric between them, **MTU 9000 end-to-end**
- Passwordless SSH both ways; Docker with NVIDIA runtime
- ~350 GB free NVMe per node

Node A = rank0 (serves :8000), node B = rank1 (headless). Below: `NODE_A`/`NODE_B` are
their fabric IPs (we used 10.100.10.1 / 10.100.10.2).

## Step 1 — Runtime image

The runtime is AEON's sm121a vLLM 0.24 with jethac's A4Q FlashInfer 0.6.13 grafted on
(see `docker/Dockerfile`, from the A4Q port). Build on either node (aarch64):

```sh
docker build -t aeon-vllm-a4q:port docker/
# distribute: docker save aeon-vllm-a4q:port | ssh $NODE_B docker load
```

Base image: `ghcr.io/aeon-7/aeon-vllm-ultimate:2026-07-01-v0.24.0` (public).
The Dockerfile overlays `flashinfer.py` (A4Q FA2-nvfp4 backend), installs the fork
FlashInfer wheel + `flashinfer-cubin==0.6.13`, and **uninstalls `flashinfer-jit-cache`**
(critical — its stale AOT `.so` shadows the fork's symbols).

## Step 2 — Checkpoint + surgery (run on node A, then rsync to node B)

```sh
# 2a. download kodelow/Hy3-NVFP4-W4A16 (~169 GB)
python3 -c "from huggingface_hub import snapshot_download; \
  snapshot_download('kodelow/Hy3-NVFP4-W4A16', local_dir='$HOME/models-hy3', max_workers=8)"

# 2b. graft the OFFICIAL Tencent tokenizer (kodelow's is stripped: no tool/think
#     special tokens -> both hy_v3 parsers crash without this)
cd ~/models-hy3
for f in tokenizer.json tokenizer_config.json chat_template.jinja; do
  curl -sfL "https://huggingface.co/tencent/Hy3/resolve/main/$f" -o $f
done

# 2c. W4A16 -> W4A4: adds input_activations (dynamic-local) to the quant config and
#     synthesizes 46,080 per-projection input_global_scale tensors (=1.0)
python3 scripts/hy3-w4a4-convert.py ~/models-hy3

# 2d. unify gate/up (w1/w3) weight global scales — the checkpoint quantized them
#     independently (ratios 0.51–1.92) but vLLM's fused w13 kernel applies ONE global.
#     Rescales 15,002 up_proj fp8 scale tensors exactly. Run on EVERY copy of the
#     checkpoint (deterministic — identical result on each node).
python3 scripts/hy3-unify-w13-globals.py ~/models-hy3

# 2e. stage to node B (fabric):
rsync -a --whole-file -e "ssh -c aes128-gcm@openssh.com" ~/models-hy3/ $NODE_B:models-hy3/
# then run 2d's script on node B too (or rsync after running it — either works)
```

## Step 3 — Pre-build the FlashInfer JIT kernel (both nodes, EMPTY GPU)

The cutlass fused-MoE JIT build OOM-kills if it happens at serve time on top of 83 GB
of weights (ninja spawns ~20 parallel nvcc jobs). Pre-build with nothing loaded:

```sh
docker run --rm --gpus all -v ~/.cache/flashinfer:/root/.cache/flashinfer \
  -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e TORCH_CUDA_ARCH_LIST=12.1a \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
  --entrypoint python3 aeon-vllm-a4q:port -c \
  "from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module; \
   gen_cutlass_fused_moe_sm120_module().build_and_load(); print('PREBUILD_OK')"
```

## Step 4 — Launch

Put `scripts/hy3-tp2-serve.sh` + the `overlays/` directory on both nodes
(`~/hy3-tp2-serve.sh`, `~/hy3-overlays/`). Edit MASTER/IF/HCA at the top for your
fabric. The overlays are bind-mounted over site-packages and are REQUIRED:

| Overlay | Why |
|---|---|
| `compressed_tensors_moe_w4a4_nvfp4.py` | per-layer `gc + empty_cache` after repack — GB10 unified memory otherwise starves the OS (watchdog reboot) |
| `hy_v3_tool_parser.py`, `hy_v3_reasoning_parser.py` | token names patched to Tencent's official `:opensource` suffix |

```sh
# node B first (rank1, headless), then node A (rank0):
ssh $NODE_B 'MAXLEN=262144 MAXSEQ=8 REASONING=1 bash ~/hy3-tp2-serve.sh 1'
ssh $NODE_A 'MAXLEN=262144 MAXSEQ=8 REASONING=1 bash ~/hy3-tp2-serve.sh 0'
```

Defaults already encode the hard-won settings: `UTIL=0.85`, `BTOK=2048` (profile-spike
guard), `MAX_JOBS=6`, `--kv-cache-dtype nvfp4`, `VLLM_NVFP4_A4Q=1`,
`--moe-backend flashinfer_cutlass` (pinned — auto-select lands on marlin for a16 and
balloons), MTP k=2, hy_v3 parsers.

**Load takes ~11 min cold** (169 GB off NVMe) + ~2 min init. Success signature in rank0
logs, in order:

```
Using 'FLASHINFER_CUTLASS' NvFp4 MoE backend
Model loading took 84.49 GiB
GPU KV cache size: 406,000 tokens
A4Q: nvf4 block-scaled QK MMA enabled for FA2 NVFP4 prefill.
Application startup complete.
```

## Step 5 — Verify + bench

```sh
python3 scripts/hy3-bench.py coherence   # 3 probes; must be 3/3, no '!!!!' patterns
python3 scripts/hy3-bench.py single 512
python3 scripts/hy3-bench.py conc 1 2 4 8
python3 scripts/hy3-bench.py ctx 8000 48000 96000
python3 scripts/hy3-gsm8k.py 50
```

## Knobs

| Env | Default | Notes |
|---|---|---|
| `MAXLEN` | 262144 | native max (rope_theta 11.16e6, no scaling); KV pool 406K supports it |
| `UTIL` | 0.85 | GB10: this is a *plan*, not a cap — see WALLS.md №1 |
| `BTOK` | 2048 | profile-pass spike guard; 8192 = watchdog reboot |
| `SPEC` / `SPEC_TOKENS` | mtp / 2 | `SPEC=none` to disable; Hy3 has 1 MTP layer (k>2 decays) |
| `A4Q` | 1 | 0 for A/B baseline |
| `REASONING` | 0 | 1 requires the official tokenizer (step 2b) |

## Known limits

- **1M context is not possible at TP=2** — weights (84 G) + 1M nvfp4 KV (46 G/node)
  exceed 128 G. TP=4 across four Sparks gives a ~2.2M-token pool if you have them.
- Activation global scales are synthesized (=1.0), not calibrated. GSM8K results in
  `results/` quantify the cost. A calibrated requant via nvidia-modelopt (>=0.45) is
  the known refinement if you need more headroom.
- `w1/w3 global mismatch` warning at load is expected to be ABSENT after step 2d; if
  you see it, you skipped the unify script on that node's copy.

---
Built 2026-07-07 on the keyscluster (spark-13b3 + 3× GX10). See docs/WALLS.md for the
full failure ledger that this pathway routes around.

## 2026-07-09 revalidation — LibertAI checkpoint, new bests

The serve was rebuilt from scratch tonight (checkpoint re-downloaded — snapshot `8a805d68`,
unchanged upstream — and sha256-verified blob-by-blob on both nodes; image re-streamed between
nodes after a disk consolidation). Fresh numbers on the exact recipe above
(A4Q=1, MTP k=2, nvfp4 KV, 256K ctx, eager):

| Metric | 2026-07-08 | **2026-07-09** |
|---|---|---|
| C1 technical (512 tok, temp 0) | 17.2–18.4 tok/s | **20.4 tok/s** |
| C1 prose | — | 15.6 tok/s |
| MTP draft acceptance | ~47% | **56.1%** |
| Tool calls (`hy_v3` + `:opensource` overlays) | ✓ | ✓ |
| Coherence / math | ✓ | ✓ |

**Hard-won compatibility note (save your boots):** LibertAI + MTP runs **only on this aeon-lineage
image**. On every vLLM-0.25-line stack we tried tonight — stock `nightly-aarch64` AND the
GB10-native `eugr/spark-vllm` build; marlin AND flashinfer_cutlass MoE; fp8 AND turboquant KV;
eager AND CUDA graphs; with AND without the `hy_v3_mtp.py` overlay — the boot dies with
`Triton Error [CUDA]: an illegal memory access` at warmup. The checkpoint is exonerated
(hash-verified); the draft-load/kernel behavior this depends on lives only in this image.
MTP-less LibertAI works fine on the stock nightly (fp8 KV, ~11.5 tok/s single-stream).
Related finding, same night: `flashinfer_cutlass` requires modelopt checkpoints WITH input
scales — weight-only exports like this one hit the same illegal-access on that backend.

### CUDA graphs on this stack (2026-07-09, tested): possible, but eager is faster

First-ever graphs run on this image (`EAGER=0 UTIL=0.82 MAXLEN=229376` — the launcher now has an
`EAGER` knob): capture succeeds (mixed prefill-decode PIECEWISE ×14), a 10-request sustained
gauntlet passes with zero wedge (unlike the stock nightly, where replay hangs), MTP stays healthy
(51% accept). But measured throughput **loses to eager**: 16.8–17.2 tok/s technical vs 20.4,
14.5 prose vs 15.6, and the capture headroom costs 256K→224K ctx. At this model's ~50 ms/step,
launch overhead is already amortized and the piecewise partition tax dominates. **Serve eager;
use `EAGER=0` only as a demonstrator.**
