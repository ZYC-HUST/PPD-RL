import os
from typing import Any, Dict, Optional
from dataclasses import dataclass, asdict


@dataclass
class ColGymConfig:
    """ColGym（ColBench Backend Programming）环境配置，风格对齐 TauGym。

    任务自包含于 data_source（verl 格式行的 task dict：problem_description /
    ground_truth / test_cases），环境不需要外部数据服务。
    """

    # 数据配置（与 TauGym 对齐：single 模式，data_source 即任务内容）
    data_mode: str = "single"
    data_source: Optional[Dict[str, Any]] = None  # task dict（不是 ID 字符串）

    # 用户模拟器（OpenAI 兼容 API）。base_url/api_key 默认从环境变量
    # OPENAI_BASE_URL/OPENAI_API_KEY 读取（对齐 tau2gym 的 Config 模式）：
    #   - 评测口径：run_eval_colbench.sh export OPENAI_BASE_URL=http://localhost:8600/v1（hy3 代理）
    #   - 训练口径：train_colbench.sh export OPENAI_BASE_URL=http://29.77.193.240:8000/v1（直连远端）
    # 2026-08-20 修复：此前默认硬编码远端地址，评测时 USER_MODEL_NAME=hy3 的
    # 请求被发到远端 Qwen3-32B 服务端 → 404 model 'hy3' does not exist
    # （首批评测 83/100 轨迹因此全废）。
    user_model: str = "Qwen3-32B"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.0            # InfoPO 原版口径：temperature=0
    max_tokens: int = 4096              # InfoPO 原版口径
    timeout: float = 60.0
    human_response_char_limit: int = 400  # InfoPO 原版口径：模拟器回复截断
    # Qwen3 系用户模拟器默认关 thinking（对齐 TauGym/Tau2Gym 的
    # USER_SIM_ENABLE_THINKING 语义；避免 <think> 污染对话历史）。
    # 2026-08-20 补齐：同样从 USER_SIM_ENABLE_THINK env 读取默认值，三 Gym
    # 同名开关语义完全一致（train 脚本 export 0/1 即可控制）。
    user_sim_enable_thinking: bool = False

    # 环境配置
    max_steps: int = 10                 # ColBench 原版轮数预算
    verbose: bool = False
    seed: int = 42

    # [search] 代码沙箱（2026-08-20 工具改造：oracle 探测 → execute；
    # probe_budget 随 oracle 一并删除）
    execute_timeout_s: float = 10.0     # Agent 代码在沙箱中的单次执行超时

    # 判分（[answer] 提交时）
    grade_timeout_s: float = 10.0       # Agent 代码在沙箱中的整体执行超时
    reward_full_pass: float = 1.0       # 10 个测试全过 = 1（0/1 奖励，用户决策）

    # ------------------------------------------------------------------
    # Phase 5：用户画像与记忆层（默认值与三 Gym 对齐）
    # ------------------------------------------------------------------
    # 画像层总开关（False 时环境行为与 Phase 3/4 完全一致）
    enable_user_profile: bool = False
    # 数据注入脚本写入的三元组（create_kwargs 携带；None = 该条数据无画像）
    user_profile: Optional[Dict[str, Any]] = None
    init_memory: Optional[Dict[str, Any]] = None
    profile_meta: Optional[Dict[str, Any]] = None
    # [memory] 判分
    memory_correct_reward: float = 0.5
    memory_wrong_penalty: float = 0.5
    # 终局体验评分权重
    experience_reward_weight: float = 1.0
    # 披露时机
    profile_disclosure_default_turn: int = 1
    profile_early_max_turn: int = 3

    def __post_init__(self):
        # 环境变量驱动（对齐 tau2gym）：显式传参优先，未传时从环境变量取——
        # 评测/训练脚本各自 export 不同端点，同一 Config 两种口径通用
        if not self.base_url:
            self.base_url = os.getenv("OPENAI_BASE_URL", "")
        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY", "") or "EMPTY"
        # thinking 开关环境变量语义对齐三 Gym（train 脚本统一 export 控制）
        env_think = os.getenv("USER_SIM_ENABLE_THINKING", "")
        if env_think:
            self.user_sim_enable_thinking = env_think.strip().lower() in ("1", "true", "yes")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_default_config() -> ColGymConfig:
    return ColGymConfig()
