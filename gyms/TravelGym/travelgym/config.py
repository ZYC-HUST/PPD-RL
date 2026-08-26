"""
Configuration management for TravelGym environments.
"""

from dataclasses import dataclass, field
from typing import Optional, Union, List, Dict, Any
import os


@dataclass
class TravelGymConfig:
    """Configuration class for TravelGym environments."""
    
    # Data configuration
    data_mode: str = "random"  # "random", "single", "list"
    data_source: Union[str, List[str]] = "random"  # path, scenario key, or list of keys
    data_path: Optional[str] = None  # Override default data path
    
    # Model configuration
    api_key: Optional[str] = ""
    model_name: str = "gpt-4o"
    base_url: str = ""  # Custom base URL for the API endpoint
    temperature: float = 0.0
    max_tokens: int = 2048
    # 用户模拟器调用的客户端超时。原为 60s，但评测经hy3 限流代理时，
    # 代理侧 REQUEST_TIMEOUT=120s，客户端 60s 会先断开 → 重试全部打空、
    # 并触发上层静默降级（丢失偏好澄清奖励）。
    # 超时层级需满足：STEP_TIMEOUT > 2 × timeout（interact 一步内是2 次串行调用）。
    # 默认 150s（>代理 120s），可用环境变量 USER_SIM_TIMEOUT 覆盖。
    timeout: float = 150.0
    
    # Environment configuration
    max_steps: int = 20
    search_failure_interval: int = 5 # every N times of search will yeild an system error on purpose
    elicitation_interval: int = 3 # will proactively elicit a preference if the conversation is off topic for N times consecutively
    
    # Reward configuration
    reward_scale: float = 1.0
    step_penalty: float = 0.0
    search_correct_reward: float = 0.2
    preference_correct_reward: float = 0.2
    choice_best_reward: float = 1.0
    choice_correct_reward: float = 0.8
    wrong_choice_penalty: float = 0.0

    # ---- Rule-based (no-LLM) search tool reward (IRA-RL 改进) ----
    # 当 use_rule_based_search=True 时，[search] 分支不再调用评审 LLM，
    # 而是要求 Agent 在 content 里写结构化 JSON（含 aspect + 各参数），
    # 由环境用规则判定，产出两段式奖励：
    #   - 格式分（format）：content 能否解析为合法 JSON、必需字段是否齐全（对应"工具是否成功调用"）
    #   - 参数分（usage）：各参数值是否匹配 ground-truth arguments（对应"参数是否符合任务需求"）
    # 总奖励 = search_format_reward * format_score + search_usage_reward * usage_score
    use_rule_based_search: bool = False
    search_format_reward: float = 0.1   # 格式准确性权重（满分时得到）
    search_usage_reward: float = 0.2    # 参数准确性权重（满分时得到）
    # 负奖励（IRA-RL 改进）：原先search 的 reward ∈ [0, 0.3] 永不为负，导致
    # "失败零成本"——实测 5174 次 search 里有 1650 次（31.9%）是"参数不全且相比
    # 历史最好成绩毫无进步"的纯浪费重复，却一分不亏，Agent 没有动力停止试错；
    # 且"格式写错"与"根本不发起 search"在即时奖励上完全等价，学不到写对的压力。
    # 两个惩罚都远小于单次成功奖励(0.3)，避免压制必要探索。
    #注意：环境模拟故障（每第 N 次强制失败）**不惩罚**，那不是 Agent 的过错，
    # 惩罚它等于往奖励里注入不可学习的噪声（该分支不经过规则判分函数，天然豁免）。
    search_repeat_penalty: float = 0.0   # 参数不全且无任何进步的重复查询
    search_invalid_penalty: float = 0.0  # 格式非法 / aspect 非法 / 已检索过还重复查

    # ---- User Profile & Memory 交互体验层（IRA-RL 改进）----
    # 详见 markdown/用户画像与记忆.md。默认关闭，训练/评测显式开启。
    enable_user_profile: bool = False
    user_profile: Optional[Dict[str, Any]] = None   # 真值画像（评分/memory 判分依据，不给Agent）
    init_memory: Optional[Dict[str, Any]] = None     # 给 Agent 的初始记忆（可能缺/漂）
    profile_meta: Optional[Dict[str, Any]] = None    # {profile_case, affected_attribute, disclosure_text, disclosure_turn_hint}
    memory_correct_reward: float = 0.5   # [memory] 改对
    memory_wrong_penalty: float = 0.5    # [memory] 改错（扣分）
    experience_reward_weight: float = 1.0  # 终局体验分总权重（满分 1.0）
    profile_disclosure_default_turn: int = 2  # 未指定时，隐性透露默认在第几轮注入
    profile_early_max_turn: int = 3           # disclosure_turn_hint="early" 时，随机透露轮次的上限（第 1~该值轮）

    # Choice number customization
    wrong_choice_number: int = 10  # Number of wrong choices to allow before penalty
    noise_choice_number: int = 5  # Number of noise choices to allow in the environment
    
    one_choice_per_aspect: bool = True  # Only one final choice per aspect allowed

    normalize_rewards: bool = False
    
    # Environment behavior
    verbose: bool = False
    seed: Optional[int] = None
    silent_fallback: bool = True
    enable_async: bool = True
    
    # Tracking configuration  
    track_conversation_history: bool = True
    track_preference_states: bool = True
    track_function_calls: bool = True
    
    def __post_init__(self):
        """Post-initialization validation and setup."""
        # Set API key from environment if not provided
        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.base_url:
            self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        
        # Set default data path if not provided
        if self.data_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_path = os.path.join(current_dir, "data", "usergym_data_sample.json")
    
    def validate(self):
        """Validate configuration parameters."""
        if self.data_mode not in ["random", "single", "list"]:
            raise ValueError(f"Invalid data_mode: {self.data_mode}")
        
        if self.data_mode == "single" and not isinstance(self.data_source, str):
            raise ValueError("data_source must be a string when data_mode is 'single'")
        
        if self.data_mode == "list" and not isinstance(self.data_source, list):
            raise ValueError("data_source must be a list when data_mode is 'list'")
        
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TravelGymConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)


def get_default_config() -> TravelGymConfig:
    """Get the default TravelGym configuration."""
    return TravelGymConfig()


def get_demo_config() -> TravelGymConfig:
    """Get a demonstration configuration with verbose output."""
    return TravelGymConfig(
        verbose=True,
        max_steps=15,
        temperature=0.5,
        user_response_style="natural",
        track_conversation_history=True,
        track_preference_states=True,
    ) 