import os
import yaml
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class TauGymConfig:
    """Complete configuration for TauGym environment."""
    
    # Tau-bench configuration
    task_split: str = "test"
    task_category: str = "retail"  # "retail" or "airline"
    data_source: Optional[str] = None  # Task ID for single mode (e.g., "retail-019", "airline-005")
    data_mode: str = "single"  # Only support single mode as requested
    
    # User simulation configuration
    user_strategy: str = "llm"
    user_model: str = "gpt-4o"
    user_provider: str = "openai"
    api_key: str = ""
    base_url: str = ""  # Custom base URL for the API endpoint
    # 终局用户体验评分（画像层）调用同一个用户模拟器模型/端点，复用 user_model/api_key/base_url，
    # 这里只补充 async_score_experience 需要的额外调用参数（与 TravelGym config 对齐）。
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: float = 150.0

    # Environment configuration
    max_steps: int = 30
    verbose: bool = False
    seed: Optional[int] = 42
    
    # Scoring configuration
    normalize_rewards: bool = False

    # ------------------------------------------------------------------
    # User Profile & Memory layer（Phase 2，与 TravelGym 同构，详见
    # markdown/TauGym用户画像与记忆.md）。默认关闭，不影响 Phase 1 的现有行为。
    # ------------------------------------------------------------------
    enable_user_profile: bool = False
    user_profile: Optional[Dict[str, Any]] = None   # 真值画像（评分/memory 判分依据，不给Agent）
    init_memory: Optional[Dict[str, Any]] = None     # 给 Agent 的初始记忆（可能缺/漂）
    profile_meta: Optional[Dict[str, Any]] = None    # {profile_case, affected_attribute, disclosure_text, disclosure_turn_hint}
    memory_correct_reward: float = 0.5   # [memory] 改对
    memory_wrong_penalty: float = 0.5    # [memory] 改错（扣分）
    experience_reward_weight: float = 1.0  # 终局体验分总权重（满分 1.0）
    profile_disclosure_default_turn: int = 2  # 未指定时，隐性透露默认在第几轮注入
    profile_early_max_turn: int = 3           # disclosure_turn_hint="early" 时，随机透露轮次的上限（第 1~该值轮）

    def __post_init__(self):
        # Auto-load API key from environment if not provided
        if self.api_key:
            os.environ["OPENAI_API_KEY"] = self.api_key
        else:
            self.api_key = os.getenv("OPENAI_API_KEY", "")
        if self.base_url:
            os.environ["OPENAI_BASE_URL"] = self.base_url
        else:
            self.base_url = os.getenv("OPENAI_BASE_URL", "")
    
    def validate(self):
        """Validate configuration parameters."""
        if self.task_category not in ["retail", "airline"]:
            raise ValueError("task_category must be 'retail' or 'airline'")
        
        if self.data_mode != "single":
            raise ValueError("Only 'single' data mode is supported")
        
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> 'TauGymConfig':
        """Load configuration from YAML file."""
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(**config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TauGymConfig':
        """Load configuration from dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def to_yaml(self, yaml_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)


def get_default_config() -> TauGymConfig:
    """Get default configuration for TauGym."""
    return TauGymConfig()


def get_demo_config() -> TauGymConfig:
    """Get demo configuration with verbose output enabled."""
    return TauGymConfig(
        verbose=True,
        task_category="retail",
        task_id="retail-019"
    )

