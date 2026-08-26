"""
IRA-RL Tau2Gym —— 将 tau2-bench（tau2_bench pip 包）迁移为 IRA-RL 统一 Gym 接口。

Phase 1（纯迁移，当前状态）：
  - `Tau2Env` 把官方 `tau2.gym.gym_agent.AgentGymEnv`（dual-thread orchestrator 模型）
    翻译成 [search]/[interact]/[answer] DSL 动作空间，与 TauGym/TravelGym 同构。
  - 覆盖全部 3 个 benchmark 域：retail / airline / telecom；不支持 solo_mode。
  - 尚不含用户画像/记忆交互体验层（Phase 2 再补，对齐 TauGym 的做法）。

import 时会自动应用全部兼容性补丁（见 env/_patches.py）：
  1. thinking 泄漏预防（关闭用户模拟器 thinking + 兜底剥离 <think>）；
  2. tool_choice="auto" 移除（自部署 sglang/vLLM 未开 auto-tool-choice 时会被
     400 拒绝，曾致 telecom 域 orchestrator 100% 假终止）；
  3. litellm Message.reasoning_content 属性兜底（litellm 1.93.0 下缺失该属性，
     曾致 retail/airline 域 ~83% rollout 假终止）。
"""
from .env._patches import apply_tau2_llm_patches
apply_tau2_llm_patches()

from .config import Tau2GymConfig, get_default_config, get_demo_config
from .env.tau2_env import Tau2Env

__all__ = ["Tau2GymConfig", "get_default_config", "get_demo_config", "Tau2Env"]
