#!/bin/bash
# =====================================================================
# IRA-RL：ColGym 上的 GRPO 多轮 RL 训练验证（5 steps 冒烟，不存 checkpoint）
# 训练端：本机 8×A100-40G，Agent = Qwen3-4B
# 用户模拟器：ColGym 自带 OpenAI 兼容调用，对齐 train_tau2.sh 口径——默认用
#            你自己部署的远端 Qwen3-32B（http://29.77.193.240:8000/v1），不是
#            hy3 代理。ColGymConfig 从 OPENAI_BASE_URL/OPENAI_API_KEY 环境变量
#            读取端点（2026-08-20 修复后的环境变量驱动模式），与评测口径
#            （hy3）通过脚本各自 export 区分，同一份 Config 通用。
#
# 【重要，务必先读】：
#   1) ColGym = ColBench Backend Programming 迁移（markdown/ColGym搭建方案.md）。
#      train 1000 / test 500（seed=42 抽样+质检），DSL prompt 已注入
#      （eval/generate_colbench_multiturn.py）。动作空间 [search/interact/answer]，
#      [search]=oracle 探测（沙箱执行 ground_truth），[answer]=提交终局判分。
#   2) 任务奖励 0/1（10 个隐藏测试全过=1）。轨迹级 rollout：未提交/语法错/
#      超时/部分通过均=0。基线（v3，防泄题补丁后）：Succ 36%、连续 Pass 0.554。
#   3) reward 结算走 verl interact_tool 通用路径（环境 total_reward 在终局步
#      返回），框架级机制（死循环检测/salvage）自动生效。
#   4) 关键参数对比 tau2：
#      - max_turns=10（ColBench 原版轮数预算，tau2 是 20）
#      - max_prompt_length=2048（实测 system 755 + user 需求 mean119/max203
#        ≈ 958 tokens 首轮，2048 留足余量；tau2 是 8192 因为三域 policy 文本大）
#      - max_response_length=8192（10 轮 × thinking+tool_call 平均 500-800
#        token/轮 ≈ 5000-8000，与 tau2 的 20×~400 量级相当；顶格风险已被
#        ColGym 回复短的特征对冲，跑完看 clip_ratio 再议）
#   5) 环境侧沙箱：[search] 探测与 [answer] 判分全在一次性子进程执行（含
#      rlimit + 超时），主进程零 exec，训练进程安全。
#   6) 用户模拟器远端 Qwen3-32B thinking 默认关闭（USER_SIM_ENABLE_THINKING=0，
#      ColGymConfig 与三 Gym 同名开关语义一致），防 <think> 污染对话历史。
#   7) 本次是"跑5步看流程"的验证性训练，save_freq=-1 / val_before_train=False，
#      不代表正式训练配置。
# =====================================================================
set -x

# ---------- 环境 ----------
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl
export SETUPTOOLS_USE_DISTUTILS=local
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
ulimit -n 65535

# ---------- 自包含路径（关键）----------
PROJECT_DIR="/root/ICLR/IRA-RL"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/gyms/ColGym:$PYTHONPATH"

# ---------- 启动前自清理（避免残留进程占用分布式端口）----------
ray stop --force >/dev/null 2>&1 || true
pkill -9 -f "verl.trainer.main_ppo" 2>/dev/null || true
pkill -9 -f "WorkerDict" 2>/dev/null || true
sleep 3

# ---------- CUDA 库修复（前置 pip 的 CUDA 12.8 库，避免系统 12.4 符号冲突）----------
NV_LIBS=$(python -c "import os,glob,nvidia; b=os.path.dirname(nvidia.__file__); print(':'.join(sorted(glob.glob(os.path.join(b,'*','lib')))))")
export LD_LIBRARY_PATH="$NV_LIBS:$LD_LIBRARY_PATH"

# ---------- 用户模拟器（对齐 train_tau2.sh：直连远端 Qwen3-32B）----------
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://29.77.193.240:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export MULTITURN_MODEL_NAME="${MULTITURN_MODEL_NAME:-Qwen3-32B}"

# ---------- 工具调用解析器（否则 reward 恒 0）----------
export SGLANG_TOOL_CALL_PARSER="qwen25"

# ---------- thinking 泄漏预防（远端 Qwen3-32B 用户模拟器，三 Gym 同语义开关）----------
export USER_SIM_ENABLE_THINKING="${USER_SIM_ENABLE_THINKING:-0}"

# ---------- 代理绕过（含远端用户模拟器地址）----------
export no_proxy="0.0.0.0,127.0.0.1,localhost,29.77.193.240,${no_proxy}"
export NO_PROXY="0.0.0.0,127.0.0.1,localhost,29.77.193.240,${NO_PROXY}"

# ---------- 路径 ----------
CONFIG_PATH="$PROJECT_DIR/examples/sglang_multiturn/config"
MODEL_PATH="${MODEL_PATH:-/dev/shm/Qwen3-4B}"
TRAIN_FILES="${TRAIN_FILES:-$PROJECT_DIR/data/colbench_multiturn/train.parquet}"
VAL_FILES="${VAL_FILES:-$PROJECT_DIR/data/colbench_multiturn/test.parquet}"
cd "$PROJECT_DIR"

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='grpo_multiturn' \
    algorithm.adv_estimator=grpo_multiturn \
    algorithm.gamma=0.8 \
    data.train_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.multi_turn.max_turns=10 \
    actor_rollout_ref.rollout.multi_turn.model_name="$MULTITURN_MODEL_NAME" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$CONFIG_PATH/tool_config/interact_tool_config_colbench.yaml" \
    actor_rollout_ref.rollout.multi_turn.turn_level_method="Equalized" \
    actor_rollout_ref.rollout.multi_turn.trajectory_score_method="R2G" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='IRA-RL' \
    trainer.experiment_name='ira_colgym_5step_smoke' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    trainer.total_epochs=1 $@
