import os
import yaml
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Tau2GymConfig:
    """Complete configuration for Tau2Gym environment.

    Phase 2：叠加用户画像/记忆交互体验层（与 TauGymConfig 同构）。
    """

    # ------------------------------------------------------------------
    # Task selection
    # ------------------------------------------------------------------
    # data_source 用自定义 "domain:split:task_id" 三段式编码（冒号分隔），例如
    # "retail:test:5"。之所以不能像 TauGym 那样直接用纯数字/"retail-019" 格式，
    # 是因为 tau2 原生 task id 在同一域的不同 split 之间会重复（例如 retail 的
    # train/test 都存在 id="5"，指向不同任务），必须带 split 才能唯一定位。
    # task_category / task_split 由 data_source 解析得到，仅作为访问入口的镜像
    # 字段保留（与 TauGymConfig 字段命名对齐），不建议单独设置。
    task_split: str = "test"       # "train" / "test" / "base"（base = 该域全量任务）
    task_category: str = "retail"  # "retail" / "airline" / "telecom"
    data_source: Optional[str] = None  # 完整格式："retail:test:5"
    data_mode: str = "single"      # 仅支持 single（与其余 IRA-RL Gym 一致）

    # ------------------------------------------------------------------
    # User simulation configuration（复用同一个用户模拟器端点；tau2 的
    # UserSimulator 通过 litellm 调用，model 名需按 "openai/xxx" 风格传入，
    # 由 Tau2Env 内部拼接前缀，这里只需填裸模型名）
    # ------------------------------------------------------------------
    user_model: str = "gpt-4o"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: float = 150.0

    # ------------------------------------------------------------------
    # Environment configuration
    # ------------------------------------------------------------------
    max_steps: int = 30
    verbose: bool = False
    seed: Optional[int] = 42

    # ------------------------------------------------------------------
    # User Profile & Memory layer（Phase 2，与 TauGym/TravelGym 同构，详见
    # markdown/Tau2Gym用户画像与记忆.md）。默认关闭，不影响 Phase 1 的现有行为。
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
        if self.task_category not in ["retail", "airline", "telecom"]:
            raise ValueError("task_category must be 'retail', 'airline' or 'telecom'")

        if self.data_mode != "single":
            raise ValueError("Only 'single' data mode is supported")

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> 'Tau2GymConfig':
        """Load configuration from YAML file."""
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        return cls(**config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Tau2GymConfig':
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


def get_default_config() -> Tau2GymConfig:
    """Get default configuration for Tau2Gym."""
    return Tau2GymConfig()


def get_demo_config() -> Tau2GymConfig:
    """Get demo configuration with verbose output enabled."""
    return Tau2GymConfig(
        verbose=True,
        task_category="retail",
        data_source="retail:test:0",
    )
