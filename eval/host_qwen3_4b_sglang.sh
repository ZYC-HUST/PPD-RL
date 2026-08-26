#!/bin/bash
# =============================================================
# 用 sglang serve 托管 Qwen3-4B 作为「被评测的 Agent 模型」
# 方案 B：不使用 vllm，评测 host 也走 sglang
# =============================================================
# 需要至少 1 张空闲 GPU。若只有某几张卡空闲，用 CUDA_VISIBLE_DEVICES 指定。
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export SETUPTOOLS_USE_DISTUTILS=local

# -------------------------------------------------------------
# 关键修复：本机设置了 http_proxy/https_proxy(star-proxy)，而 no_proxy 里
# 没有 0.0.0.0。sglang 启动时的 warmup 自检会请求 http://0.0.0.0:PORT/get_model_info，
# 若走了代理会被 Squid 拒绝(503 ERR_CONNECT_FAIL)，导致 "Initialization failed" 而退出。
# 因此这里让本地环回地址绕过代理，并清掉本进程的 proxy 变量（模型在本地，无需外网）。
# -------------------------------------------------------------
export no_proxy="0.0.0.0,127.0.0.1,localhost,${no_proxy}"
export NO_PROXY="0.0.0.0,127.0.0.1,localhost,${NO_PROXY}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MODEL_PATH=${MODEL_PATH:-/dev/shm/Qwen3-4B}
PORT=${PORT:-8500}
SERVED_NAME=${SERVED_NAME:-qwen3-4b}
HOST=${HOST:-127.0.0.1}   # 绑定 127.0.0.1；eval 通过 localhost 连接，天然绕过代理

python -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tp 1 \
    --mem-fraction-static 0.6 \
    --tool-call-parser qwen25 \
    --reasoning-parser qwen3 \
    --context-length 32768
