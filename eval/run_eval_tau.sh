#!/bin/bash
# =====================================================================
# IRA-RL：TauGym 评测（从 UserRL 最小自包含拷贝而来）
# Phase 1（纯迁移）+ Phase 2（用户画像与记忆交互体验层，Step 1~6）均已支持：
#   若 data/tau_multiturn/*.parquet 已通过 eval/add_user_profile_tau.py 注入画像，
#   会自动识别并开启 enable_user_profile；未注入的数据行为与 Phase 1 完全一致。
# 被评测 Agent：本地 sglang serve 的 Qwen3-4B（先用 host_qwen3_4b_sglang.sh 起在 :8500）
# 用户模拟器：tau-bench 内部通过 litellm 调用，同样走 hy3 代理 :8600（OPENAI_BASE_URL）
#
# 用法：
#   1) 起 hy3 代理（务必用 userrl 环境的解释器，否则会 ModuleNotFoundError: httpx）：
#        /opt/conda/envs/userrl/bin/python eval/hy3_proxy.py &
#      也可直接让本脚本自动拉起：AUTO_START_PROXY=1 bash eval/run_eval_tau.sh
#   2) 起 Agent：    bash eval/host_qwen3_4b_sglang.sh        （占 1 张 GPU，默认 :8500）
#   3) 跑评测：      bash eval/run_eval_tau.sh
#      冒烟：        bash eval/run_eval_tau.sh --limit 5
#
# 注意1：eval.py 启动时会做 preflight 健康检查（用户模拟器 + Agent），
#       任一不可用会直接退出，避免跑出"看似正常实则全是兜底"的废数据。
# 注意2【重要，与 TravelGym 的关键差异】：TauGym 底层依赖的 tau-bench 库是**纯同步**的
#       （env.step_async 内部直接调用同步 step，不是真异步）。这意味着并发跑多条轨迹时，
#       每条轨迹在真正调用用户模拟器/工具的那一刻会阻塞事件循环，MAX_WORKER_NUM 并发度
#       在 TauGym 上带来的加速效果会明显弱于 TravelGym（更接近串行）。建议先用较小规模
#       （--limit）验证正确性，再评估全量评测的实际耗时，不要直接假设与 TravelGym 同等
#       并发下耗时相近。
# =====================================================================
set -x
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl

PY_BIN="/opt/conda/envs/userrl/bin/python"

# 自包含：让 eval.py 内部 import taugym 解析到 IRA-RL 自己的副本
# （tau_bench 库本身不改，沿用 userrl 环境里已 editable 安装的 UserRL 原版，无需额外 PYTHONPATH）
export PYTHONPATH="/root/ICLR/IRA-RL:/root/ICLR/IRA-RL/gyms/TauGym:$PYTHONPATH"

# eval.py 用 PROJECT_ROOT 定位 ../data/tau_multiturn/test.parquet
export PROJECT_ROOT="/root/ICLR/IRA-RL/eval"

# 见上方注意2：TauGym 并发实际效果打折，默认并发先保持与 travel 一致，
# 若发现耗时远超预期可自行调低（并不会像 travel 那样受 hy3 QPM 限速主导）。
export MAX_WORKER_NUM="${MAX_WORKER_NUM:-12}"
export USER_SIM_TIMEOUT="${USER_SIM_TIMEOUT:-150}"
export USER_SIM_RETRY="${USER_SIM_RETRY:-3}"
export STEP_TIMEOUT="${STEP_TIMEOUT:-480}"
export GEN_RETRY="${GEN_RETRY:-6}"
export ROLLOUT_RETRY="${ROLLOUT_RETRY:-2}"
export USER_MODEL_NAME="${USER_MODEL_NAME:-hy3}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:8600/v1}"
export TOOL_CHOICE="auto"

# 代理绕过（本地 Agent :8500 + 本地 hy3 代理 :8600）
export no_proxy="0.0.0.0,127.0.0.1,localhost,${no_proxy}"
export NO_PROXY="0.0.0.0,127.0.0.1,localhost,${NO_PROXY}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

AGENT_MODEL="${AGENT_MODEL:-qwen3-4b}"   # 与 host 脚本的 SERVED_NAME 一致
AGENT_PORT="${AGENT_PORT:-8500}"
PROXY_PORT="${HY3_PROXY_PORT:-8600}"

# ---- hy3 代理：检查端口，必要时用 userrl 解释器自动拉起 ----
if ! ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}"; then
    if [ "${AUTO_START_PROXY:-0}" = "1" ]; then
        echo "[run_eval_tau] hy3 proxy not listening on :${PROXY_PORT}, starting with $PY_BIN ..."
        HY3_QPM="${HY3_QPM:-38}" HY3_PROXY_PORT="$PROXY_PORT" \
            nohup "$PY_BIN" /root/ICLR/IRA-RL/eval/hy3_proxy.py > /tmp/hy3_proxy.log 2>&1 &
        for i in $(seq 1 30); do
            sleep 1
            ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}" && break
        done
        if ! ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}"; then
            echo "[run_eval_tau] FATAL: hy3 proxy 启动失败，见 /tmp/hy3_proxy.log"
            tail -20 /tmp/hy3_proxy.log
            exit 2
        fi
        echo "[run_eval_tau] hy3 proxy ready on :${PROXY_PORT}"
    else
        echo "[run_eval_tau] WARNING: :${PROXY_PORT} 未监听。请先用以下命令启动代理（注意解释器）："
        echo "    $PY_BIN /root/ICLR/IRA-RL/eval/hy3_proxy.py &"
        echo "  或加 AUTO_START_PROXY=1 让本脚本自动拉起。"
        echo "  （eval.py 的 preflight 检查会拦住不可用的情况，不会跑出废数据）"
    fi
fi

cd /root/ICLR/IRA-RL/eval
"$PY_BIN" eval.py \
    --model_name "$AGENT_MODEL" \
    --port "$AGENT_PORT" \
    --max_turns 20 \
    --pass_k 1 \
    --temperature 0 \
    --envs tau \
    --save_name outputs/results_ira_tau $@
