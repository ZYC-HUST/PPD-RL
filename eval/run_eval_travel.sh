#!/bin/bash
# =====================================================================
# IRA-RL：TravelGym 评测（从 UserRL 最小拷贝而来）
# 被评测 Agent：本地 sglang serve 的 Qwen3-4B（先用 host_qwen3_4b_sglang.sh 起在 :8500）
# 用户模拟器：hy3 API，经本地限流代理 :8600 接入（QPM≤40）
#
# 用法：
#   1) 起 hy3 代理（务必用 userrl 环境的解释器，否则会 ModuleNotFoundError: httpx）：
#        /opt/conda/envs/userrl/bin/python eval/hy3_proxy.py &
#      也可直接让本脚本自动拉起：AUTO_START_PROXY=1 bash eval/run_eval_travel.sh
#   2) 起 Agent：    bash eval/host_qwen3_4b_sglang.sh        （占 1 张 GPU，默认 :8500）
#   3) 跑评测：      bash eval/run_eval_travel.sh
#      冒烟：        bash eval/run_eval_travel.sh --limit 2 --envs travel22
#
# 注意：eval.py 启动时会做 preflight 健康检查（用户模拟器 + Agent），
#       任一不可用会直接退出，避免跑出"看似正常实则全是兜底"的废数据。
# =====================================================================
set -x
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl

PY_BIN="/opt/conda/envs/userrl/bin/python"

# 自包含：让 eval.py 内部 import travelgym / verl 解析到 IRA-RL 自己的副本
export PYTHONPATH="/root/ICLR/IRA-RL:/root/ICLR/IRA-RL/gyms/TravelGym:$PYTHONPATH"

# eval.py 用 PROJECT_ROOT 定位 ../data/{env}_multiturn_onechoice/test.parquet
export PROJECT_ROOT="/root/ICLR/IRA-RL/eval"

# 用户模拟器（hy3，经本地限流代理 :8600）
# 注意：TravelGym 每一步都要调用户模拟器 LLM，且开启画像层后每条轨迹还多1 次终局体验评分。
# 并发过高会在 hy3 QPM 限制下造成排队超时 → 大量轨迹失败（曾实测 37% 空轨迹）。
# 因此默认并发调低，并配合异步退避重试（见 eval.py 的 GEN_RETRY / ROLLOUT_RETRY）。
export MAX_WORKER_NUM="${MAX_WORKER_NUM:-12}"
# ---- 超时/重试层级（务必保持STEP_TIMEOUT > 2 × USER_SIM_TIMEOUT）----
# interact 动作一步内有2 次串行的用户模拟器调用（先判断类型、再生成回复），
# 所以外层单步超时必须能覆盖两次调用 + 至少一次重试，否则重试还没做完就被掐断。
#   hy3 代理单次: 120s  <  USER_SIM_TIMEOUT: 150s  <  STEP_TIMEOUT: 480s
export USER_SIM_TIMEOUT="${USER_SIM_TIMEOUT:-150}"  # 单次用户模拟器调用超时
export USER_SIM_RETRY="${USER_SIM_RETRY:-3}"        # 单次调用的重试次数(含JSON解析失败)
export STEP_TIMEOUT="${STEP_TIMEOUT:-480}"          # env.step_async 单步超时
export GEN_RETRY="${GEN_RETRY:-6}"                  # Agent 生成重试次数
export ROLLOUT_RETRY="${ROLLOUT_RETRY:-2}"          # 整条轨迹失败后的重试次数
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
# 本次事故复盘：曾用系统 python 起代理 → ModuleNotFoundError: httpx → 代理未启动，
# 但评测因层层兜底仍"跑完"，产出 completion_rate=100% 的废数据。故此处强制用 $PY_BIN。
if ! ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}"; then
    if [ "${AUTO_START_PROXY:-0}" = "1" ]; then
        echo "[run_eval] hy3 proxy not listening on :${PROXY_PORT}, starting with $PY_BIN ..."
        HY3_QPM="${HY3_QPM:-38}" HY3_PROXY_PORT="$PROXY_PORT" \
            nohup "$PY_BIN" /root/ICLR/IRA-RL/eval/hy3_proxy.py > /tmp/hy3_proxy.log 2>&1 &
        for i in $(seq 1 30); do
            sleep 1
            ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}" && break
        done
        if ! ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}"; then
            echo "[run_eval] FATAL: hy3 proxy 启动失败，见 /tmp/hy3_proxy.log"
            tail -20 /tmp/hy3_proxy.log
            exit 2
        fi
        echo "[run_eval] hy3 proxyready on :${PROXY_PORT}"
    else
        echo "[run_eval] WARNING: :${PROXY_PORT} 未监听。请先用以下命令启动代理（注意解释器）："
        echo "    $PY_BIN /root/ICLR/IRA-RL/eval/hy3_proxy.py &"
        echo "  或加 AUTO_START_PROXY=1 让本脚本自动拉起。"
        echo "  （eval.py 的 preflight 检查会拦住不可用的情况，不会跑出废数据）"
    fi
fi

cd /root/ICLR/IRA-RL/eval
"$PY_BIN" eval.py \
    --model_name "$AGENT_MODEL" \
    --port "$AGENT_PORT" \
    --max_turns 16 \
    --pass_k 1 \
    --temperature 0 \
    --envs travel22 travel33 travel44 travel233 travel333 travel334 travel444 travel2222 \
    --save_name outputs/results_ira_travel $@
