"""
Environment Manager for Multi-turn Interactions
Handles environment lifecycle and persistence across conversation turns.
"""

import logging
import os
import sys
from typing import Any, Dict, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class EnvironmentManager:
    """Manages environment instances for multi-turn conversations."""
    
    def __init__(self):
        self._environments: Dict[str, Any] = {}  # request_id -> environment
        self._env_configs: Dict[str, Dict] = {}   # request_id -> config
    
    def create_environment(self, request_id: str, env_name: str, **kwargs) -> str:
        """Create and store environment for a conversation.
        
        Args:
            request_id: Unique identifier for the conversation
            env_name: Type of environment (TurtleGym, TelepathyGym, etc.)
            **kwargs: Environment-specific configuration
            
        Returns:
            request_id for the created environment
        """
        if request_id in self._environments:
            logger.warning(f"Environment for request_id {request_id} already exists")
            return request_id
            
        env = None
        
        if env_name == "TurtleGym":
            env = self._create_turtlegym_environment(**kwargs)
        elif env_name == "TelepathyGym":
            env = self._create_telepathygym_environment(**kwargs)
        elif env_name == "PersuadeGym":
            env = self._create_persuadegym_environment(**kwargs)
        elif env_name == "IntentionGym":
            env = self._create_intentiongym_environment(**kwargs)
        elif env_name == "TravelGym":
            env = self._create_travelgym_environment(**kwargs)
        elif env_name == "SearchGym":
            env = self._create_searchgym_environment(**kwargs)
        elif env_name == "TauGym":
            env = self._create_taugym_environment(**kwargs)
        elif env_name == "Tau2Gym":
            env = self._create_tau2gym_environment(**kwargs)
        elif env_name == "FunctionGym":
            env = self._create_functiongym_environment(**kwargs)
        elif env_name == "ColGym":
            env = self._create_colbenchenv_environment(**kwargs)
        else:
            raise ValueError(f"Unknown environment type: {env_name}")
        
        self._environments[request_id] = env
        self._env_configs[request_id] = {
            "env_name": env_name,
            "kwargs": kwargs
        }
        
        logger.info(f"Created {env_name} environment for request {request_id}")
        return request_id
    
    def get_environment(self, request_id: str) -> Optional[Any]:
        """Get environment for a conversation."""
        return self._environments.get(request_id)
    
    def release_environment(self, request_id: str) -> None:
        """Clean up environment for a conversation."""
        if request_id in self._environments:
            # Cleanup environment if it has cleanup methods
            env = self._environments[request_id]
            if hasattr(env, 'close'):
                env.close()
            
            del self._environments[request_id]
            del self._env_configs[request_id]
            logger.info(f"Released environment for request {request_id}")
    
    def _create_turtlegym_environment(self, **kwargs):
        """Create TurtleGym environment."""
        import turtlegym
        
        env_config = turtlegym.get_default_config()
        
        # Configure from kwargs
        title = kwargs.get("title")
        max_turns = kwargs.get("max_turns", 15)
        model_name = kwargs.get("model_name", "gpt-4o-mini")
        
        env_config.max_steps = max_turns
        env_config.success_threshold = 1.0
        env_config.data_mode = "single"
        env_config.data_source = title
        env_config.model_name = model_name
        
        env = turtlegym.StoryEnv(config=env_config)
        env.reset()
        
        return env
    
    def _create_telepathygym_environment(self, **kwargs):
        """Create TelepathyGym environment."""
        import telepathygym
        
        env_config = telepathygym.get_default_config()
        
        # Configure from kwargs
        title = kwargs.get("title")
        max_turns = kwargs.get("max_turns", 15)
        model_name = kwargs.get("model_name", "gpt-4o-mini")
        
        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = title
        env_config.model_name = model_name

        env = telepathygym.TelepathyEnv(config=env_config)
        env.reset()
        
        return env

    def _create_persuadegym_environment(self, **kwargs):
        """Create PersuadeGym environment."""
        import persuadegym
        
        env_config = persuadegym.get_default_config()
        
        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 15)
        model_name = kwargs.get("model_name", "gpt-4o-mini")
        id = kwargs.get("id")
        
        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        env_config.model_name = model_name
        
        env = persuadegym.PersuadeEnv(config=env_config)
        env.reset()
        
        return env

    def _create_intentiongym_environment(self, **kwargs):
        """Create IntentionGym environment."""
        import intentiongym
        
        env_config = intentiongym.get_default_config()

        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 15)
        model_name = kwargs.get("model_name", "gpt-4o-mini")
        id = kwargs.get("id")

        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        env_config.model_name = model_name

        env = intentiongym.IntentionEnv(config=env_config)
        env.reset()

        return env

    def _create_travelgym_environment(self, **kwargs):
        """Create TravelGym environment."""
        import travelgym
        
        env_config = travelgym.get_default_config()

        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 20)
        model_name = kwargs.get("model_name", "gpt-4o")
        id = kwargs.get("id")

        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        env_config.model_name = model_name
        env_config.one_choice_per_aspect = True

        # ---- IRA-RL改进：规则化（无 LLM）Search 工具奖励 ----
        # 训练与评测口径统一：search 作为确定性 Tool，产出两段式奖励
        #   format(0.1) + usage(0.2)，满分 0.3（低于偏好澄清 0.8 / 推荐 1.0，避免盖过终局奖励）
        env_config.use_rule_based_search = True
        env_config.search_format_reward = 0.1
        env_config.search_usage_reward = 0.2
        # search 负奖励：原先 reward∈[0,0.3] 永不为负，"失败零成本"导致大量无进步的
        # 重复查询（实测占 search 的 31.9%）。两项惩罚均远小于单次成功奖励 0.3。
        # 注意：环境模拟故障不惩罚（非 Agent 之过，该分支不进规则判分函数）。
        env_config.search_repeat_penalty = 0.05   # 参数不全且相比历史最好毫无进步
        env_config.search_invalid_penalty = 0.05  # 格式非法 / aspect 非法 / 已检索过还重复查
        env_config.search_correct_reward = 0.0   # 旧 LLM 评审奖励关闭（改用规则化两段式）
        env_config.preference_correct_reward = 0.8

        # ---- IRA-RL改进：用户画像与记忆 交互体验层 ----
        # profile/memory 随任务从parquet 的 create_kwargs 注入
        user_profile = kwargs.get("user_profile")
        init_memory = kwargs.get("init_memory")
        profile_meta = kwargs.get("profile_meta")
        if user_profile is not None:
            env_config.enable_user_profile = True
            env_config.user_profile = user_profile
            env_config.init_memory = init_memory
            env_config.profile_meta = profile_meta
            env_config.memory_correct_reward = 0.5
            env_config.memory_wrong_penalty = 0.5
            env_config.experience_reward_weight = 1.0

        env = travelgym.TravelEnv(config=env_config)
        env.reset()

        return env

    def _create_searchgym_environment(self, **kwargs):
        """Create SearchGym environment."""
        import searchgym
        
        env_config = searchgym.get_default_config()
        model_name = kwargs.get("model_name", "gpt-4o")
        
        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 20)
        id = kwargs.get("id")

        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        env_config.eval_method = "llm"
        env_config.model_name = model_name

        env = searchgym.SearchEnv(config=env_config)
        env.reset()

        return env
    
    def _create_taugym_environment(self, **kwargs):
        """Create TauGym environment."""
        import taugym
        
        env_config = taugym.get_default_config()
        
        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 20)
        model_name = kwargs.get("model_name", "gpt-4o")
        id = kwargs.get("id")
        
        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        env_config.user_model = model_name

        if "retail" in id:
            env_config.task_category = "retail"
        else:
            env_config.task_category = "airline"
        if "train" in id:
            env_config.task_split = "train"
        else:
            env_config.task_split = "test"

        # ---- IRA-RL改进（Phase 2）：用户画像与记忆 交互体验层 ----
        # profile/memory 随任务从 parquet 的 create_kwargs 注入，机制与 TravelGym 完全对齐
        # （详见 markdown/TauGym用户画像与记忆.md）。默认不注入时 enable_user_profile 保持
        # False，Phase 1 现有行为不受影响。
        user_profile = kwargs.get("user_profile")
        init_memory = kwargs.get("init_memory")
        profile_meta = kwargs.get("profile_meta")
        if user_profile is not None:
            env_config.enable_user_profile = True
            env_config.user_profile = user_profile
            env_config.init_memory = init_memory
            env_config.profile_meta = profile_meta
            env_config.memory_correct_reward = 0.5
            env_config.memory_wrong_penalty = 0.5
            env_config.experience_reward_weight = 1.0

        env = taugym.TauEnv(config=env_config)
        env.reset()
        
        return env

    def _create_tau2gym_environment(self, **kwargs):
        """Create Tau2Gym environment（tau2-bench 迁移，Phase 1，暂不含用户画像层）。"""
        import tau2gym

        env_config = tau2gym.get_default_config()

        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 20)
        model_name = kwargs.get("model_name", "gpt-4o")
        id = kwargs.get("id")

        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        env_config.user_model = model_name

        # id 格式："{domain}:{split}:{task_id}"（Tau2Gym 自定义三段式编码，与 TauGym
        # 的 "retail-019" 风格不同——tau2 原生 task id 在不同 split 间会重复，必须
        # 带 split 才能唯一定位，详见 tau2gym/config.py 的字段注释）。
        parts = str(id).split(":", 2)
        if len(parts) == 3:
            env_config.task_category = parts[0]
            env_config.task_split = parts[1]

        # ---- 用户画像与记忆交互体验层（Phase 2，机制与 TauGym 对齐）----
        user_profile = kwargs.get("user_profile")
        init_memory = kwargs.get("init_memory")
        profile_meta = kwargs.get("profile_meta")
        if user_profile is not None:
            env_config.enable_user_profile = True
            env_config.user_profile = user_profile
            env_config.init_memory = init_memory
            env_config.profile_meta = profile_meta
            env_config.memory_correct_reward = 0.5
            env_config.memory_wrong_penalty = 0.5
            env_config.experience_reward_weight = 1.0

        env = tau2gym.Tau2Env(config=env_config)
        env.reset()

        return env

    def _create_functiongym_environment(self, **kwargs):
        """Create FunctionGym environment."""
        import functiongym
        
        env_config = functiongym.get_default_config()

        # Configure from kwargs
        max_turns = kwargs.get("max_turns", 20)
        id = kwargs.get("id")
        
        env_config.max_steps = max_turns
        env_config.data_mode = "single"
        env_config.data_source = id
        
        env = functiongym.FunctionEnv(config=env_config)
        env.reset()

        return env

    def _create_colbenchenv_environment(self, **kwargs):
        """Create ColGym environment（ColBench Backend Programming 迁移，Phase 2）。

        与 tau2 的 id-registry 定位机制不同：完整 task dict（problem_description/
        ground_truth/test_cases）随 parquet 的 create_kwargs.task 携带，这里直接
        消费。用户模拟器端点走 ColGymConfig 默认值（训练口径：远端自部署
        Qwen3-32B），model_name 仅在显式传入时覆盖。
        """
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "gyms", "ColGym"))
        import colgym

        env_config = colgym.get_default_config()

        env_config.max_steps = kwargs.get("max_turns", 10)
        env_config.data_mode = "single"
        env_config.data_source = kwargs.get("task")
        model_name = kwargs.get("model_name")
        if model_name:
            env_config.user_model = model_name
        # 画像层三元组（add_user_profile_colgym.py 注入的数据才有；Phase 5）
        if kwargs.get("user_profile"):
            env_config.enable_user_profile = True
            env_config.user_profile = kwargs["user_profile"]
            env_config.init_memory = kwargs["init_memory"]
            env_config.profile_meta = kwargs.get("profile_meta")

        env = colgym.ColBenchEnv(config=env_config)
        env.reset()

        return env

# Global environment manager instance
_env_manager = EnvironmentManager()


def get_environment_manager() -> EnvironmentManager:
    """Get the global environment manager instance."""
    return _env_manager 