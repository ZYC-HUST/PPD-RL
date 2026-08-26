#!/bin/bash
# =====================================================================
# IRA-RL：Tau2Gym 评测（tau2-bench 迁移，Phase 1，纯迁移，暂不含用户画像层）
# 被评测 Agent：本地 sglang serve 的 Qwen3-4B（先用 host_qwen3_4b_sglang.sh 起在 :8500）
# 用户模拟器：tau2-bench 内部通过 litellm 调用，同样走 hy3 代理 :8600（OPENAI_BASE_URL）
#
# 用法：
#   1) 起 hy3 代理（务必用 userrl 环境的解释器，否则会 ModuleNotFoundError: httpx）：
#        /opt/conda/envs/userrl/bin/python eval/hy3_proxy.py &
#      也可直接让本脚本自动拉起：AUTO_START_PROXY=1 bash eval/run_eval_tau2.sh
#   2) 起 Agent：    bash eval/host_qwen3_4b_sglang.sh        （占 1 张 GPU，默认 :8500）
#   3) 跑评测：      bash eval/run_eval_tau2.sh
#      冒烟：        bash eval/run_eval_tau2.sh --limit 5
#      随机抽样（可复现同 seed 同子集，eval.py 2026-08-19 新增）：
#        bash eval/run_eval_tau2.sh --shuffle 42 --limit 30 --save_name outputs/results_ira_tau2_xxx
#
# 注意0（评测口径，勿漂移）：历史所有评测（30/50/100 条）均为本脚本默认配置 ——
#       用户模拟器 hy3（:8600 代理，USER_MODEL_NAME=hy3）、Agent Qwen3-4B 开 thinking、
#       temperature=0、max_tokens=2048（eval.py 内置）、TOOL_CHOICE=auto、max_turns=20。
#       跑评测请勿覆盖 USER_MODEL_NAME/OPENAI_BASE_URL（训练专用的"直连远端
#       Qwen3-32B"配置只属于 train_tau2.sh，两条路径刻意不同，见
#       markdown/Tau2Gym迁移设计.md §5.1）。新一批评测务必换新 --save_name，
#       否则 eval.py 会按旧缓存跳过已评任务。gyms/Tau2Gym 的三个兼容性补丁
#       （thinking 关闭/tool_choice/reasoning_content）在 hy3 路径下均为无操作
#       或纯兜底，不改变旧评测行为。
#
# 注意1：eval.py 启动时会做 preflight 健康检查（用户模拟器 + Agent），
#       任一不可用会直接退出，避免跑出"看似正常实则全是兜底"的废数据。
# 注意2（与 TauGym 相同的已知限制）：tau2-bench 底层同样是同步阻塞库（Tau2Env.step_async
#       内部用 asyncio.to_thread 包了一层，但每条轨迹真正调用用户模拟器/工具的那一刻仍会
#       占用一个线程池 worker），MAX_WORKER_NUM 并发度带来的加速效果弱于 TravelGym，建议
#       先用较小规模（--limit）验证正确性。
# 注意3（tau2 专属）：底层 tau2 AgentGymEnv 每个存活 episode 会常驻一个 orchestrator 后台
#       daemon 线程，若某条轨迹被我们自己的 max_turns 截断而非 tau2 自然结束，该线程会
#       停留在阻塞等待状态直到进程退出（daemon 线程，不影响正确性，但长跑评测/训练进程
#       可能有轻微线程数堆积，详见 markdown/Tau2Gym迁移设计.md §5.2）。
# =====================================================================
set -x
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl

PY_BIN="/opt/conda/envs/userrl/bin/python"

# 自包含：让 eval.py 内部 import tau2gym 解析到 IRA-RL 自己的副本
# （tau2_bench 库本身不改，直接 pip 装在 userrl 环境里，无需额外 PYTHONPATH）
export PYTHONPATH="/root/ICLR/IRA-RL:/root/ICLR/IRA-RL/gyms/Tau2Gym:$PYTHONPATH"

# tau2_bench 读数据用这个环境变量（自包含数据目录，见 gyms/Tau2Gym/data/）
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-/root/ICLR/IRA-RL/gyms/Tau2Gym/data}"

# eval.py 用 PROJECT_ROOT 定位 ../data/tau2_multiturn/test.parquet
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
        echo "[run_eval_tau2] hy3 proxy not listening on :${PROXY_PORT}, starting with $PY_BIN ..."
        HY3_QPM="${HY3_QPM:-38}" HY3_PROXY_PORT="$PROXY_PORT" \
            nohup "$PY_BIN" /root/ICLR/IRA-RL/eval/hy3_proxy.py > /tmp/hy3_proxy.log 2>&1 &
        for i in $(seq 1 30); do
            sleep 1
            ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}" && break
        done
        if ! ss -ltn 2>/dev/null | grep -q ":${PROXY_PORT}"; then
            echo "[run_eval_tau2] FATAL: hy3 proxy 启动失败，见 /tmp/hy3_proxy.log"
            tail -20 /tmp/hy3_proxy.log
            exit 2
        fi
        echo "[run_eval_tau2] hy3 proxy ready on :${PROXY_PORT}"
    else
        echo "[run_eval_tau2] WARNING: :${PROXY_PORT} 未监听。请先用以下命令启动代理（注意解释器）："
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
    --envs tau2 \
    --save_name outputs/results_ira_tau2 $@
