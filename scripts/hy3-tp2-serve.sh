#!/usr/bin/env bash
# Hy3 (Tencent 295B-A21B MoE) kodelow NVFP4-W4A16, TP=2 dual-Spark: node3(.1)=rank0 :8000, node4(.2)=rank1 headless.
# Image: aeon-vllm-a4q:port (vLLM 0.24.0+aeon.sm121a, jethac A4Q flashinfer 0.6.13, HYV3ForCausalLM+HYV3MTPModel registered).
# Recipe basis: recipes.vllm.ai/tencent/Hy3 (hy_v3 parsers, MTP k=2 recommended) adapted to GB10.
# Quant: compressed-tensors nvfp4-pack-quantized (experts-only W4A16) — auto-detected, NO --quantization flag.
# KV: nvfp4 (A4Q prerequisite + 4x pool vs bf16). Native ctx 262144 (rope_theta 11.16e6, no scaling).
# Usage: ./hy3-tp2-serve.sh <node_rank 0|1>
#   Knobs: MAXLEN (262144) UTIL (0.85) MAXSEQ (8) EAGER (1) A4Q (1) SPEC (mtp|none) SPEC_TOKENS (2) PARSERS (1)
set -uo pipefail
RANK="${1:?need rank 0 or 1}"
MASTER=10.100.10.1; PORT=29511; IF=enp1s0f1np1; HCA=rocep1s0f1
MAXLEN="${MAXLEN:-262144}"; UTIL="${UTIL:-0.85}"; MAXSEQ="${MAXSEQ:-4}"; EAGER="${EAGER:-1}"; BTOK="${BTOK:-2048}"  # BTOK 8192 profile-spike OOM-thrashed node3 on first bring-up (2026-07-07)
A4Q="${A4Q:-1}"; SPEC="${SPEC:-mtp}"; SPEC_TOKENS="${SPEC_TOKENS:-2}"; PARSERS="${PARSERS:-1}"  # hy_v3 tool+reasoning parsers present in image (vllm/tool_parsers + vllm/reasoning, lazy-registered)
MOE_BACKEND="${MOE_BACKEND:-flashinfer_cutlass}"  # W4A4: native FP4 MoE GEMM via jethac flashinfer 0.6.13; 'marlin' for a16 fallback, 'auto' to let oracle pick
SELF=$(ip -4 addr show $IF 2>/dev/null|awk '/inet /{print $2}'|cut -d/ -f1); SELF=${SELF:-$MASTER}
HEADLESS=""; [ "$RANK" != "0" ] && HEADLESS="--headless"
EAGERFLAG=""; [ "$EAGER" = "1" ] && EAGERFLAG="--enforce-eager"
SPECARG=""; [ "$SPEC" = "mtp" ] && SPECARG="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_TOKENS}'"  # inner single-quotes survive into container bash (JSON quote-eating fix)
PARSERARG=""; [ "$PARSERS" = "1" ] && PARSERARG="--tool-call-parser hy_v3 --enable-auto-tool-choice"
# kodelow tokenizer lacks think start/end tokens -> hy_v3 reasoning parser crashes at startup; opt-in once full tokenizer grafted
[ "${REASONING:-0}" = "1" ] && PARSERARG="$PARSERARG --reasoning-parser hy_v3"
bash "$HOME/gpu-clear.sh" >/dev/null 2>&1 || true
docker rm -f hy3_tp2 2>/dev/null || true
docker run --gpus all -d --privileged --network host --ipc host --shm-size 10g --ulimit memlock=-1 --ulimit nofile=1048576 \
  --device /dev/infiniband:/dev/infiniband \
  -v "$HOME/models-hy3:/model:ro" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  -v "$HOME/hy3-overlays/compressed_tensors_moe_w4a4_nvfp4.py:/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_nvfp4.py:ro" \
  -v "$HOME/hy3-overlays/hy_v3_tool_parser.py:/usr/local/lib/python3.12/site-packages/vllm/tool_parsers/hy_v3_tool_parser.py:ro" \
  -v "$HOME/hy3-overlays/hy_v3_reasoning_parser.py:/usr/local/lib/python3.12/site-packages/vllm/reasoning/hy_v3_reasoning_parser.py:ro" \
  --name hy3_tp2 \
  -e VLLM_HOST_IP=$SELF -e NCCL_SOCKET_IFNAME=$IF -e GLOO_SOCKET_IFNAME=$IF -e TP_SOCKET_IFNAME=$IF \
  -e NCCL_IB_HCA=$HCA -e NCCL_IB_DISABLE=0 -e NCCL_IB_GID_INDEX=3 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a \
  -e MAX_JOBS=6 \
  -e VLLM_NVFP4_A4Q="$A4Q" \
  -e VLLM_ATTENTION_BACKEND=FLASHINFER \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
  -e VLLM_USE_FLASHINFER_SAMPLER=1 \
  -e VLLM_ALLREDUCE_USE_FLASHINFER=0 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e HF_HUB_OFFLINE=1 -e VLLM_SKIP_INIT_MEMORY_CHECK=1 \
  --entrypoint bash aeon-vllm-a4q:port \
  -lc '
    # multi-node hygiene — aeon image uses site-packages (NOT dist-packages); pip nccl dir is empty, system NCCL 2.28.9 is real
    ln -sf /usr/lib/aarch64-linux-gnu/libnccl.so.2 /usr/local/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2 2>/dev/null
    FAR=/usr/local/lib/python3.12/site-packages/vllm/distributed/device_communicators/flashinfer_all_reduce.py
    sed -i "s/^except ImportError:/except Exception:/" "$FAR" 2>/dev/null
    exec vllm serve /model --served-model-name hy3-nvfp4-a4q --host 0.0.0.0 --port 8000 \
      --trust-remote-code --tensor-parallel-size 2 --pipeline-parallel-size 1 \
      --moe-backend '"$MOE_BACKEND"' \
      --kv-cache-dtype nvfp4 \
      --max-model-len '"$MAXLEN"' --gpu-memory-utilization '"$UTIL"' --max-num-seqs '"$MAXSEQ"' \
      --max-num-batched-tokens '"$BTOK"' '"$EAGERFLAG"' '"$SPECARG"' '"$PARSERARG"' \
      --distributed-executor-backend mp --nnodes 2 --node-rank '"$RANK"' \
      --master-addr '"$MASTER"' --master-port '"$PORT"' '"$HEADLESS"'
  '
echo "launched hy3_tp2 rank $RANK (self=$SELF A4Q=$A4Q spec=$SPEC/$SPEC_TOKENS len=$MAXLEN util=$UTIL eager=$EAGER)"
