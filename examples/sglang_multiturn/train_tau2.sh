#!/bin/bash
# =====================================================================
# IRA-RL：Tau2Gym 上的 GRPO 多轮 RL 训练验证（1 epoch，不存 checkpoint）
# 训练端：本机 8×A100-40G，Agent = Qwen3-4B
# 用户模拟器：走 tau2-bench 内部 litellm 调用，对齐 TauGym 训练配置——默认用
#            你自己部署的远端 Qwen3-32B（http://29.77.193.240:8000/v1），不是
#            hy3 代理。Qwen3-32B 有 thinking 能力，正是 TauGym 训练阶段暴露过
#            thinking 泄漏问题的那个模型——Tau2Gym 已在 import 时预防性打上同款
#            补丁（gyms/Tau2Gym/tau2gym/env/_patches.py），默认关闭 thinking，
#            见下方 USER_SIM_ENABLE_THINKING。
#
# 自包含要点：用 PYTHONPATH 前置，使 verl / tau2gym 解析到 IRA-RL 自己的副本
#            （而非 UserRL 的 editable 安装），改本目录代码即时生效、不影响 UserRL。
#
# 【重要，务必先读】：
#   1) Tau2Gym 训练数据覆盖 3 个域（retail/airline/telecom），train 178 条 /
#      test 100 条，system prompt 已注入各域 policy 文本（见
#      eval/generate_tau2_multiturn.py）。
#   2) tau2-bench 底层是双线程 orchestrator 模型（同步阻塞库，见
#      markdown/Tau2Gym迁移设计.md §6 的详细讲解）；Tau2Env.step_async 已用
#      asyncio.to_thread 包装同步阻塞等待过程，但训练时的并发/吞吐表现会与
#      TravelGym/TauGym 不同，本次先跑 1 个 epoch 观察实际速度，不要直接照搬
#      TauGym 的时长预期。
#   3) 用户画像/记忆交互体验层（Phase 2）已全链路打通并做过全量审计（含
#      completed=True 样本复核，发现修复了 2 个 salvage 死循环 bug + 新增通用
#      死循环防御，见迁移设计文档）：train.parquet 已通过
#      eval/add_user_profile_tau2.py 注入画像（4:3:3 complete/missing/drift），
#      tool_config 用的是 interact_tool_config_tau2.yaml（choice 枚举含
#      memory），env_manager._create_tau2gym_environment 会自动读取
#      create_kwargs 里的 user_profile/init_memory/profile_meta 并开启
#      enable_user_profile。即：直接用本脚本训练，画像层默认就是开启状态，
#      无需额外开关。
#   4) 本次是"跑 1 个epoch看效果"的验证性训练，save_freq=-1（不存
#      checkpoint），val_before_train=False（不额外跑一次验证集，省时间），
#      不代表正式训练配置。
#   5) max_prompt_length=8192（而非 TauGym 训练脚本沿用的 2304）：用 Qwen3-4B
#      tokenizer 实测三域最长 system prompt（含新注入的 policy 文本）token 数，
#      retail 3249 / airline 3412 / telecom 6994（telecom 因为
#      main_policy+tech_support_manual 拼接后文本量明显更大）。若沿用
#      TauGym 的 2304，`data.filter_overlong_prompts=True` 会把 telecom 域的
#      训练数据几乎全部过滤掉，训练时实际只学到 retail+airline，因此本脚本
#      特意调大到 8192（留出安全余量）。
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
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/gyms/Tau2Gym:$PYTHONPATH"

# ---------- tau2_bench 数据目录（自包含，见 gyms/Tau2Gym/data/）----------
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$PROJECT_DIR/gyms/Tau2Gym/data}"

# ---------- 启动前自清理（避免残留进程占用分布式端口）----------
ray stop --force >/dev/null 2>&1 || true
pkill -9 -f "verl.trainer.main_ppo" 2>/dev/null || true
pkill -9 -f "WorkerDict" 2>/dev/null || true
sleep 3

# ---------- CUDA 库修复（前置 pip 的 CUDA 12.8 库，避免系统 12.4 符号冲突）----------
NV_LIBS=$(python -c "import os,glob,nvidia; b=os.path.dirname(nvidia.__file__); print(':'.join(sorted(glob.glob(os.path.join(b,'*','lib')))))")
export LD_LIBRARY_PATH="$NV_LIBS:$LD_LIBRARY_PATH"

# ---------- 用户模拟器（tau2-bench 走 litellm，同样读 OPENAI_BASE_URL/OPENAI_API_KEY）----------
# 对齐 train_tau.sh：默认你自己部署的远端 Qwen3-32B
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://29.77.193.240:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export MULTITURN_MODEL_NAME="${MULTITURN_MODEL_NAME:-Qwen3-32B}"

# ---------- 工具调用解析器（否则 reward 恒 0）----------
export SGLANG_TOOL_CALL_PARSER="qwen25"

# ---------- thinking 泄漏预防（Qwen3-32B 有 thinking 能力，Tau2Gym import 时
# 已自动打补丁 gyms/Tau2Gym/tau2gym/env/_patches.py，默认关闭，与 TauGym/
# TravelGym 的 USER_SIM_ENABLE_THINKING 语义完全对齐）----------
export USER_SIM_ENABLE_THINKING="${USER_SIM_ENABLE_THINKING:-0}"

# ---------- telecom 域用户模拟器 tool_choice 兼容（2026-08-19 修复）----------
# tau2 对带 tools 的请求默认注入 tool_choice="auto"，远端 Qwen3-32B 服务端未开
# --enable-auto-tool-choice 时会被 400 拒绝，曾致 telecom 域 orchestrator 100%
# 假终止（详见 markdown/Tau2Gym迁移设计.md §5.1）。补丁默认把 "auto" 改写为
# "none"（用户模拟器退化为纯文本回复，对话正常）。若将来服务端开启了
# --enable-auto-tool-choice --tool-call-parser，可设本变量为 auto 恢复 tau2
# 原生行为（telecom 域用户侧工具调用才会真正生效）。
# export TAU2_USER_SIM_TOOL_CHOICE="auto"

# ---------- 代理绕过（含远端用户模拟器地址）----------
export no_proxy="0.0.0.0,127.0.0.1,localhost,29.77.193.240,${no_proxy}"
export NO_PROXY="0.0.0.0,127.0.0.1,localhost,29.77.193.240,${NO_PROXY}"

# ---------- 路径 ----------
CONFIG_PATH="$PROJECT_DIR/examples/sglang_multiturn/config"
MODEL_PATH="${MODEL_PATH:-/dev/shm/Qwen3-4B}"
TRAIN_FILES="${TRAIN_FILES:-$PROJECT_DIR/data/tau2_multiturn/train.parquet}"
VAL_FILES="${VAL_FILES:-$PROJECT_DIR/data/tau2_multiturn/test.parquet}"
cd "$PROJECT_DIR"

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='grpo_multiturn' \
    algorithm.adv_estimator=grpo_multiturn \
    algorithm.gamma=0.8 \
    data.train_batch_size=64 \
    data.max_prompt_length=8192 \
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
    actor_rollout_ref.rollout.multi_turn.max_turns=20 \
    actor_rollout_ref.rollout.multi_turn.model_name="$MULTITURN_MODEL_NAME" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$CONFIG_PATH/tool_config/interact_tool_config_tau2.yaml" \
    actor_rollout_ref.rollout.multi_turn.turn_level_method="Equalized" \
    actor_rollout_ref.rollout.multi_turn.trajectory_score_method="R2G" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='IRA-RL' \
    trainer.experiment_name='ira_tau2_phase2_1epoch_smoke' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    trainer.total_epochs=1 $@
