#!/bin/bash
# =====================================================================
# IRA-RL：ColGym 评测（ColBench Backend Programming 迁移）
# 被评测 Agent：本地 sglang serve 的 Qwen3-4B（host_qwen3_4b_sglang.sh 起在 :8500）
# 用户模拟器：hy3 代理 :8600（评测口径，与其他 Gym 完全对齐）
#
# 用法：
#   1) 起 hy3 代理（务必用 userrl 环境的解释器）：
#        /opt/conda/envs/userrl/bin/python eval/hy3_proxy.py &
#      或直接让本脚本自动拉起：AUTO_START_PROXY=1 bash eval/run_eval_colbench.sh
#   2) 起 Agent：    bash eval/host_qwen3_4b_sglang.sh        （占 1 张 GPU，默认 :8500）
#   3) 跑评测：      bash eval/run_eval_colbench.sh
#      随机抽样（可复现，同 seed 同子集）：
#        bash eval/run_eval_colbench.sh --shuffle 42 --limit 100 \
#            --save_name outputs/results_colgym_base100
#
# 注意0（评测口径，勿漂移）：与 tau2 评测同款口径 —— 用户模拟器 hy3（:8600）、
#       Agent Qwen3-4B 开 thinking、temperature=0、max_tokens=2048（eval.py 内置）、
#       TOOL_CHOICE=auto、max_turns=10（ColBench 原版轮数预算）。跑评测勿覆盖
#       USER_MODEL_NAME/OPENAI_BASE_URL（训练才用直连远端 Qwen3-32B）。新一批评测
#       务必换新 --save_name，否则 eval.py 按旧缓存跳过已评任务。
# 注意1：eval.py 启动时 preflight 检查（用户模拟器 + Agent），不可用直接退出。
# 注意2：ColGym 环境侧（oracle 探测/判分）全本地沙箱执行，无外部依赖；只有
#       [interact] 走用户模拟器（hy3），单条轨迹最多 10 次调用，量级与 tau2 相当。
# 注意3：判分沙箱每次 [answer] fork 一个子进程（~50ms），评测吞吐不受影响。
# =====================================================================
set -x
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl

PY_BIN="/opt/conda/envs/userrl/bin/python"

# 自包含：让 eval.py 内部 import colgym 解析到 IRA-RL 自己的副本
export PYTHONPATH="/root/ICLR/IRA-RL:/root/ICLR/IRA-RL/gyms/ColGym:$PYTHONPATH"

# eval.py 用 PROJECT_ROOT 定位 ../data/colbench_multiturn/test.parquet
export PROJECT_ROOT="/root/ICLR/IRA-RL/eval"

export MAX_WORKER_NUM="${MAX_WORKER_NUM:-12}"
export USER_SIM_TIMEOUT="${USER_SIM_TIMEOUT:-150}"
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
        echo "[run_eval_colbench] hy3 proxy not listening on :${PROXY_PORT}, starting with $PY_BIN ..."
        HY3_QPM="${HY3_QPM:-38}" HY3_PROXY_PORT="$PROXY_PORT" \
            nohup "$PY_BIN" /root/ICLR/IRA-RL/eval/hy3_proxy.py > /tmp/hy3_proxy.log 2>&1 &
        for i in $(seq 1 30); do
            sleep 1
            ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}" && break
        done
        if ! ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}"; then
            echo "[run_eval_colbench] FATAL: hy3 proxy 启动失败，见 /tmp/hy3_proxy.log"
            tail -20 /tmp/hy3_proxy.log
            exit 2
        fi
        echo "[run_eval_colbench] hy3 proxy ready on :${PROXY_PORT}"
    else
        echo "[run_eval_colbench] WARNING: :${PROXY_PORT} 未监听。请先启动代理（注意解释器）："
        echo "    $PY_BIN /root/ICLR/IRA-RL/eval/hy3_proxy.py &"
        echo "  或加 AUTO_START_PROXY=1 让本脚本自动拉起。"
        echo "  （eval.py 的 preflight 检查会拦住不可用的情况，不会跑出废数据）"
    fi
fi

cd /root/ICLR/IRA-RL/eval
"$PY_BIN" eval.py \
    --model_name "$AGENT_MODEL" \
    --port "$AGENT_PORT" \
    --max_turns 10 \
    --pass_k 1 \
    --temperature 0 \
    --envs colbench \
    --save_name outputs/results_colgym_base $@
