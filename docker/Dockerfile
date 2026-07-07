FROM ghcr.io/aeon-7/aeon-vllm-ultimate:latest

# --- A4Q port onto AEON vLLM 0.24 ---
# 1) jethac FlashInfer 0.6.13 fork (use_nvf4_qk / nvfp4_quantize_q_cuda / maybe_q_sf)
#    + matching cubins; force over AEON's bundled flashinfer.
COPY flashinfer_python-0.6.13-py3-none-any.whl /tmp/fi/
RUN pip install --no-deps --force-reinstall /tmp/fi/flashinfer_python-0.6.13-py3-none-any.whl && \
    pip install --no-deps --force-reinstall flashinfer-cubin==0.6.13 && \
    pip uninstall -y flashinfer-jit-cache && \
    pip install ninja || true
# NOTE: flashinfer-jit-cache (AEON preinstalled 0.6.12+cu130) ships an upstream
# AOT fp4_kv_quant.so lacking jethac's fork-added nvfp4_q_quant symbol, which
# build_and_load() loads before JIT. Removing it forces JIT from the fork csrc
# (matches r1's proven-working A4Q venv). A4Q kernels JIT-compile on first request.

# 2) fork-only vLLM support module (NVFP4-KV FA2 trace helpers) missing in AEON
COPY spark_tensor_trace.py /usr/local/lib/python3.12/site-packages/vllm/utils/spark_tensor_trace.py

# 3) jethac's fully A4Q-patched attention backend (NVFP4-KV FA2 + A4Q-WIRE V1+V2),
#    overlaid onto AEON's stock-0.24 flashinfer.py (import surface verified identical
#    except spark_tensor_trace, added above).
COPY flashinfer.py /usr/local/lib/python3.12/site-packages/vllm/v1/attention/backends/flashinfer.py

# 4) allow mixing flashinfer 0.6.13 wheel with AOT/cubin caches
ENV FLASHINFER_DISABLE_VERSION_CHECK=1
