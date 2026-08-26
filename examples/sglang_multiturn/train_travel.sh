#!/bin/bash
# =====================================================================
# IRA-RL：TravelGym 上的 GRPO 多轮 RL 训练（从 UserRL 最小拷贝而来）
# 训练端：本机 8×A100-40G，Agent = Qwen3-4B
# 用户模拟器：远端 H20 的 Qwen3-32B (http://29.77.193.240:8000/v1)
#
# 自包含要点：用 PYTHONPATH 前置，使 verl / travelgym 解析到 IRA-RL 自己的副本
#            （而非 UserRL 的 editable 安装），改本目录代码即时生效、不影响 UserRL。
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
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/gyms/TravelGym:$PYTHONPATH"

# ---------- 启动前自清理（避免残留进程占用分布式端口）----------
ray stop --force >/dev/null 2>&1 || true
pkill -9 -f "verl.trainer.main_ppo" 2>/dev/null || true
pkill -9 -f "WorkerDict" 2>/dev/null || true
sleep 3

# ---------- CUDA 库修复（前置 pip 的 CUDA 12.8 库，避免系统 12.4 符号冲突）----------
NV_LIBS=$(python -c "import os,glob,nvidia; b=os.path.dirname(nvidia.__file__); print(':'.join(sorted(glob.glob(os.path.join(b,'*','lib')))))")
export LD_LIBRARY_PATH="$NV_LIBS:$LD_LIBRARY_PATH"

# ---------- 用户模拟器（远端 H20 的 Qwen3-32B）----------
export OPENAI_BASE_URL="http://29.77.193.240:8000/v1"
export OPENAI_API_KEY="EMPTY"
export MULTITURN_MODEL_NAME="Qwen3-32B"

# ---------- 工具调用解析器（否则 reward 恒 0）----------
export SGLANG_TOOL_CALL_PARSER="qwen25"

# ---------- 代理绕过 ----------
export no_proxy="0.0.0.0,127.0.0.1,localhost,29.77.193.240,${no_proxy}"
export NO_PROXY="0.0.0.0,127.0.0.1,localhost,29.77.193.240,${NO_PROXY}"

# ---------- 路径 ----------
CONFIG_PATH="$PROJECT_DIR/examples/sglang_multiturn/config"
MODEL_PATH="${MODEL_PATH:-/dev/shm/Qwen3-4B}"
# 数据：默认完整 TravelGym（925/471）；冒烟可用 travel22（570/101）
TRAIN_FILES="${TRAIN_FILES:-$PROJECT_DIR/data/travelgym_full/train.parquet}"
VAL_FILES="${VAL_FILES:-$PROJECT_DIR/data/travelgym_full/test.parquet}"
cd "$PROJECT_DIR"

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='grpo_multiturn' \
    algorithm.adv_estimator=grpo_multiturn \
    algorithm.gamma=0.8 \
    data.train_batch_size=64 \
    `# max_prompt_length：必须按"应用 chat template 且含 tools schema 之后"的长度来定。` \
    `# 实测（Qwen3-4B tokenizer + interact_tool schema）：train max=2062 / test max=2046，` \
    `# 其中 system prompt(完整版画像说明) ~1.5k + tools 定义 ~0.4k。设2048 时 train 有 7 条(0.76%)` \
    `# 超限，会被 filter_overlong_prompts 直接丢弃；故提到 2304 留出余量。` \
    data.max_prompt_length=2304 \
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
    actor_rollout_ref.rollout.multi_turn.max_turns=16 \
    actor_rollout_ref.rollout.multi_turn.model_name="$MULTITURN_MODEL_NAME" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$CONFIG_PATH/tool_config/interact_tool_config.yaml" \
    actor_rollout_ref.rollout.multi_turn.turn_level_method="Equalized" \
    actor_rollout_ref.rollout.multi_turn.trajectory_score_method="R2G" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='IRA-RL' \
    trainer.experiment_name='ira_travelfull_b64' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    trainer.total_epochs=3 $@
