import re
import json
import random
import asyncio
import traceback
from typing import Dict, Any, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..config import Tau2GymConfig, get_default_config


# 有效动作前缀。[memory] 属于 Phase 2 用户画像/记忆交互体验层，格式上始终允许；
# 未开启画像层（enable_user_profile=False）时语义上不支持，会在 step() 里回退为
# "Invalid action type."（不影响 Phase 1 现有行为）。
# 注意：不含 TauGym 的 [finish]——tau2 里 `done` 走通用 [answer] 工具调用路径
# （见 _handle_answer_action 顶部注释），不需要单独建模。
VALID_ACTION_PREFIXES = ["[search]", "[interact]", "[answer]", "[memory]"]

# tau2 官方 AgentGymEnv._format_observation() 返回的字符串以 "role: content" 的形式
# 逐行给出（role 取值为 user/assistant/tool），这里统一剥离掉角色前缀，只保留对
# Agent 有意义的自然语言内容（TauGym 的 feedback 字段同样是纯内容，不带角色前缀）。
_ROLE_PREFIX_RE = re.compile(r"^(user|assistant|tool):\s?", re.MULTILINE)


def validate_action_format(action_str: str) -> bool:
    """Simple validation of action format."""
    action_str = action_str.strip()
    return any(action_str.startswith(prefix) for prefix in VALID_ACTION_PREFIXES)


def strip_role_prefix(text: str) -> str:
    """剥离 tau2 原生 observation 字符串里的 "role: " 前缀，保留纯内容。"""
    if not text:
        return text
    return _ROLE_PREFIX_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# 假终止（fake termination）监控（2026-08 10 step 训练审计新增）
#
# tau2 的 AgentGymEnv._run_simulation() 用 except Exception 吞掉 orchestrator
# 线程的一切异常后置位 _simulation_done，此后每次 step() 都立即返回
# terminated=True, reward=0——与"任务真正完成"在返回值上完全无法区分。
# 唯一可靠判据：_get_info()["simulation_run"] 在 orchestrator 从未正常跑完时
# 恒为 "{}"（_simulation_run 保持 None），正常完成时是完整 SimulationRun JSON。
#
# 实测后果（10 step 训练，日志 /tmp/train_tau2_10step.log）：telecom 域
# orchestrator 100% 崩溃（tool_choice="auto" 被服务端 400 拒绝，已由
# env/_patches.py 补丁 2 修复）、retail+airline ~83% rollout 崩溃（litellm
# Message.reasoning_content 属性缺失，已由补丁 3 修复）。崩溃轨迹的"体验评分"
# 是 LLM Judge 对着一句从未得到用户回应的独白打出来的噪声奖励（实测 0.2~1.0），
# 会被 GRPO 当成合法信号学走捷径。
#
# 这里做两件事：(a) 每次真终止时按 simulation_run 判真假并打**无条件**日志
# （[tau2][orchestrator-crash] / [tau2][episode-ended]），训练日志 grep 即可
# 监控崩溃率；(b) 进程内累计计数，方便训练中途人工排查。
# ---------------------------------------------------------------------------
_FAKE_TERM_STATS = {"crashed": 0, "normal": 0}


def _is_empty_simulation_run(agent_info) -> bool:
    """判定一次 terminated=True 是否为 orchestrator 崩溃导致的假终止。"""
    try:
        sim_run = str((agent_info or {}).get("simulation_run") or "").strip()
    except Exception:
        return True
    # tau2 _get_simulation_run()：_simulation_run is None 时返回 json.dumps({}, indent=2) == "{}"
    return (not sim_run) or (sim_run == "{}")


class Tau2Env(gym.Env):
    """
    Tau2Gym Environment - A proxy to tau2-bench (tau2_bench pip 包) for RL agents.

    设计思路（详见 markdown/Tau2Gym迁移设计.md）：Tau2Env 本身不重新实现 agent-user-
    environment 的三方协同逻辑，而是薄薄地包一层官方 `tau2.gym.gym_agent.AgentGymEnv`
    （dual-thread orchestrator 模型，见迁移设计文档 §6 的讲解），把它的
    `reset()`/`step()` 接口翻译成 IRA-RL 统一的 [search]/[interact]/[answer] DSL
    动作空间，与 TauGym/TravelGym 保持同构，训练/评测 harness（verl/tools/
    interact_tool.py、eval/eval.py）完全不需要感知底层是 tau-bench 还是 tau2-bench。

    动作空间语义：
      * [search]：本地处理，不转发给 tau2。content="tools" 返回可用内部工具列表，
        content="help" 返回动作空间说明。
      * [interact]：content 为纯文本，直接转发给 tau2 的 AgentGymEnv.step()——
        tau2 的 `parse_action_string` 会自动识别为纯文本消息，发给用户模拟器。
      * [answer]：content 为 JSON 格式的工具调用（{"name":..., "arguments":...}），
        直接转发给 AgentGymEnv.step()——tau2 原生就能解析这种 JSON 格式的 ToolCall，
        与 TauGym 的 [answer] JSON 格式完全相同，Agent 侧无需感知任何差异。
      * [memory]（Phase 2）：环境层拦截，规则判分，不转发给 tau2，与 TauGym 完全
        同构，详见 markdown/Tau2Gym用户画像与记忆.md。
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Tau2GymConfig = None):
        super().__init__()

        self.config = config or get_default_config()
        self.config.validate()

        # Environment state
        self._agent_env = None  # 底层 tau2.gym.gym_agent.AgentGymEnv 实例
        self.domain = None
        self.task_split = None
        self.task_id = None
        self.current_task = None
        self.step_count = 0
        self.episode_complete = False
        self.action_history = []
        self.conversation_history = []  # 结构化记录，供终局体验评分用
        self.total_reward = 0.0
        self.last_feedback = ""
        self.tools_info_called = False
        self._tools_cache = []
        self._policy_cache = ""
        # tau2 原生任务完成分：EvaluationType.ALL 的连续值（db_check + action_checks +
        # env_assertions 组合，落在 [0, 1] 区间，不是 tau-bench 那种稀疏 0/1），只在
        # episode 真正结束（AgentGymEnv 层面的 terminated）时结算一次。与画像层
        # （[memory] ±reward / 终局体验分）严格分开跟踪，避免混进同一个 reward
        # 数值后无法拆开分析。
        self.task_reward = None

        if self.config.seed is not None:
            self.seed(self.config.seed)

        # Action space: text actions with specific formats
        self.action_space = spaces.Text(max_length=4096)

        # Observation space: dictionary containing session state and feedback
        self.observation_space = spaces.Dict({
            "instruction": spaces.Text(max_length=1024),
            "feedback": spaces.Text(max_length=4096),
            "step_count": spaces.Box(low=0, high=self.config.max_steps, shape=(), dtype=np.int32),
            "episode_complete": spaces.Box(low=0, high=1, shape=(), dtype=np.bool_),
            "tools_info": spaces.Text(max_length=16384),
        })

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _parse_data_source(self, data_source: str) -> Tuple[str, str, str]:
        """解析自定义的 "domain:split:task_id" 编码（见 config.py 的字段注释）。"""
        if not data_source:
            raise ValueError("Tau2Env requires config.data_source in 'domain:split:task_id' format")
        parts = str(data_source).split(":", 2)
        if len(parts) != 3:
            raise ValueError(
                f"Invalid Tau2Gym data_source format: {data_source!r}, "
                f"expected 'domain:split:task_id' (e.g. 'retail:test:5')"
            )
        domain, split, task_id = parts
        if domain not in ("retail", "airline", "telecom"):
            raise ValueError(f"Unknown Tau2Gym domain: {domain!r}")
        return domain, split, task_id

    def _setup_agent_env(self):
        """构造底层 tau2 AgentGymEnv（不经过 gym.make/register，直接实例化）。"""
        from tau2.gym.gym_agent import AgentGymEnv

        domain, split, task_id = self._parse_data_source(self.config.data_source)
        self.domain = domain
        self.task_split = split
        self.task_id = task_id

        # tau2 Orchestrator 自己的内部 max_steps 与我们的 config.max_steps 是两套
        # 独立的计数（Orchestrator 每条消息都算一步，粒度比我们的 RL 轮次更细），
        # 给一个足够宽松的内部预算，确保外部截断（self.config.max_steps）永远先
        # 触发，避免 Orchestrator 自己先行以 MAX_STEPS 结束导致语义不一致
        # （tau2 对未走 AGENT_STOP/USER_STOP 的提前结束统一判 reward=0，详见
        # tau2.evaluator.evaluator.evaluate_simulation 的 premature 分支）。
        inner_max_steps = max(200, self.config.max_steps * 6)

        self._agent_env = AgentGymEnv(
            domain=domain,
            task_id=task_id,
            max_steps=inner_max_steps,
            solo_mode=False,  # 已与用户确认：本次迁移不支持 solo_mode
            user_llm=f"openai/{self.config.user_model}",
            user_llm_args={
                "temperature": self.config.temperature,
                "api_base": self.config.base_url,
                "api_key": self.config.api_key,
            },
        )

    def reset(self, seed=None, options=None):
        """Reset the environment to start a new episode."""
        if seed is not None:
            self.seed(seed)

        self._setup_agent_env()

        try:
            obs_str, agent_info = self._agent_env.reset()
        except Exception as e:
            raise RuntimeError(
                f"Failed to reset Tau2Env for data_source={self.config.data_source}: {e}"
            )

        self.current_task = agent_info.get("task")
        self._tools_cache = agent_info.get("tools") or []
        self._policy_cache = agent_info.get("policy") or ""

        # Reset episode state
        self.step_count = 0
        self.episode_complete = False
        self.action_history = []
        self.conversation_history = []
        self.total_reward = 0.0
        self.task_reward = None
        self.tools_info_called = False

        # 假终止监控状态（见模块顶部 _FAKE_TERM_STATS 注释）：reset 返回的 info
        # 里 simulation_run 必然还是 "{}"（orchestrator 刚启动），不能据此判定，
        # 只作初值；真正的判定发生在每次 step 得到 terminated=True 时。
        self._last_agent_info = agent_info or {}
        self._orchestrator_crashed = False

        # ---- User Profile & Memory 交互体验层初始化（Phase 2）----
        self._initialize_profile_memory()

        # reset() 返回的 observation 就是用户模拟器的开场白（tau2 约定非 solo_mode
        # 下总是用户先说话），与 TauGym 的 reset() 语义完全对应。
        self.last_feedback = strip_role_prefix(obs_str)

        # first 透露：仅做内部记账（供终局体验评分拼 transcript 用），不修改这里的
        # 返回值本身——训练/评测实际展示给 Agent 的 first 透露走**数据层注入**
        # （parquet 里静态的开场 user 消息，机制与 TauGym 完全一致）。这里的
        # `_opening_utterance` 只是让同一个 env 实例内部的终局体验评分能"看到"
        # first 透露内容，跟数据层注入的文本保持一致。
        opening = self.last_feedback
        if (self.enable_profile and self._disclosure_turn == 0 and not self._disclosure_done
                and self.profile_meta.get("disclosure_text")):
            disclosure = self.profile_meta.get("disclosure_text", "")
            if disclosure:
                self._disclosure_done = True
                if opening and not opening.endswith(("\n", " ")):
                    opening = opening + " "
                opening = (opening or "") + disclosure
        self._opening_utterance = opening

        tools_info = self._format_tools_info()

        observation = {
            "instruction": f"[{self.domain}] Tau2Gym task {self.task_id} ({self.task_split} split)",
            "feedback": f"User says: {self.last_feedback}",
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "tools_info": tools_info,
        }

        info = {
            "task_id": self.config.data_source,
            "domain": self.domain,
            "task_split": self.task_split,
        }

        if self.config.verbose:
            print(f"New Tau2Gym episode started! domain={self.domain} task_id={self.task_id}")
            print(f"User: {self.last_feedback}")

        return observation, info

    def step(self, action_input: str) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment (sync; tau2 底层是同步阻塞库)。"""
        if self.episode_complete:
            raise ValueError("Episode is complete. Call reset() to start a new episode.")

        self.step_count += 1
        action_str = str(action_input).strip()
        self.action_history.append(action_str)

        if not validate_action_format(action_str):
            feedback = "Invalid action format: " + action_str + ". Please follow the system instruction to call the interact tool."
            reward = 0.0
            terminated = False
        elif self.enable_profile and action_str.startswith("[memory]"):
            # ---- [memory] 动作拦截（交互体验层，规则判分，无 LLM，即时结算）----
            feedback, reward, terminated = self._handle_memory_action(action_str)
        else:
            try:
                feedback, reward, terminated = self._execute_action(action_str)
            except Exception as e:
                feedback = f"Error executing action: {str(e)}"
                reward = 0.0
                terminated = False
                if self.config.verbose:
                    print(f"Error in step: {e}")
                    traceback.print_exc()

        truncated = self.step_count >= self.config.max_steps

        if terminated or truncated:
            self.episode_complete = True
            # truncated（轮次耗尽）终局监控日志（2026-08-19 补）：terminated 的
            # 终局已有 [tau2][episode-ended] / [tau2][orchestrator-crash] 两个
            # tag（_note_termination，interact/answer handler 内触发），但
            # truncated 只走体验评分、无任何日志——导致日志口径 20 ended vs 26
            # 评分对不上。truncated 时 orchestrator 通常仍在运行（simulation_run
            # 为 "{}" 属正常，不能用 crash 判据），单列 tag 便于统一 grep。
            if truncated and not terminated:
                _FAKE_TERM_STATS["truncated"] = _FAKE_TERM_STATS.get("truncated", 0) + 1
                print(f"[tau2][episode-truncated] task={self.task_id}: reached "
                      f"max_steps={self.config.max_steps} (turn budget exhausted, "
                      f"orchestrator still alive). (process-wide: "
                      f"crashed={_FAKE_TERM_STATS['crashed']}, "
                      f"normal={_FAKE_TERM_STATS['normal']}, "
                      f"truncated={_FAKE_TERM_STATS['truncated']})")

        self.total_reward += reward

        observation = {
            "instruction": f"[{self.domain}] Tau2Gym task {self.task_id} ({self.task_split} split)",
            "feedback": feedback,
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "tools_info": self._format_tools_info(),
        }

        info = {
            "raw_action": action_str,
            "task_id": self.config.data_source,
            "action_history": self.action_history.copy(),
            "conversation_history": self.conversation_history.copy(),
            "total_reward": self.total_reward,
            "task_reward": self.task_reward,
        }
        if self.enable_profile:
            info["memory"] = self.memory

        if self.config.verbose:
            print(f"Action: {action_str}")
            print(f"Feedback: {feedback}")
            print(f"Reward: {reward}")

        return observation, reward, terminated, truncated, info

    async def step_async(self, action_input: str) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment (async version).

        tau2（跟 tau-bench 一样）底层是同步阻塞库，用 asyncio.to_thread 把同步阻塞
        工作丢到线程池执行，避免在并发 rollout 场景下阻塞整个事件循环（对应做法与
        TauGym 的 TauEnv.step_async 完全一致）。若本步导致 episode 结束，再 await
        终局用户体验评分（真正的异步 LLM 调用，画像层未开启时
        `_maybe_score_experience_async` 会立即自 guard 返回 0.0，不产生额外开销）。
        """
        observation, reward, terminated, truncated, info = await asyncio.to_thread(self.step, action_input)
        if terminated or truncated:
            extra_reward = await self._maybe_score_experience_async()
            if extra_reward:
                reward += extra_reward
                info["total_reward"] = self.total_reward
        return observation, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # User Profile & Memory 交互体验层（Phase 2）
    # 详见 markdown/Tau2Gym用户画像与记忆.md；实现与 TauGym/TravelGym 同构，
    # 域相关差异（真实身份解析）已在 tau2gym/env/user_profile.py 处理。
    # ------------------------------------------------------------------
    def _initialize_profile_memory(self):
        """初始化用户画像/记忆状态（交互体验层）。默认关闭，enable_user_profile 时生效。"""
        import copy as _copy
        self.enable_profile = bool(getattr(self.config, "enable_user_profile", False))
        self.user_profile = getattr(self.config, "user_profile", None)
        self.memory = _copy.deepcopy(getattr(self.config, "init_memory", None)) if self.enable_profile else None
        self.profile_meta = getattr(self.config, "profile_meta", None) or {}
        self._disclosure_done = False
        self._experience_scored = False
        self.experience_breakdown = None
        self.experience_score = None
        # [memory] 唯一 GT 解判分用：记录该条数据的可改属性是否已被改对过。
        self._memory_solved_state = {"memory_solved": False}
        # 决定隐性透露时机。只保留两种，均落在对话最前端：
        #   first —— 用户开场第一句里就直接透露（哨兵值 0）；
        #   early —— 在对话最前面的随机某一轮（第 1~profile_early_max_turn 轮）透露。
        if self.enable_profile and self.profile_meta.get("disclosure_text"):
            hint = self.profile_meta.get("disclosure_turn_hint")
            if hint == "first":
                self._disclosure_turn = 0  # 0 = 开场首句注入（见 reset）
            elif hint == "early":
                _max_turn = max(1, int(getattr(self.config, "profile_early_max_turn", 3)))
                _seed = hash(str(self.config.data_source or "")) & 0xFFFFFFFF
                self._disclosure_turn = random.Random(_seed).randint(1, _max_turn)
            else:
                self._disclosure_turn = getattr(self.config, "profile_disclosure_default_turn", 2)
        else:
            self._disclosure_turn = None

    def _maybe_inject_disclosure(self, feedback: str, action: str = None) -> str:
        """在指定轮次把隐性透露话术自然地附加到**用户的回复**中（只注入一次）。

        约束：**只在 `[interact]` 动作的用户回复后追加**，避免拼在 `[search]`/`[answer]`
        的工具返回结果之后显得很不自然。若到了透露轮次但当轮不是 interact，则顺延到
        之后的第一次 interact 再注入（`_disclosure_done` 仍为 False）。

        `_disclosure_turn == 0` 表示 first（已在 reset 的开场首句注入），此处不再处理。
        """
        if not self.enable_profile or self._disclosure_done or not self._disclosure_turn:
            return feedback
        if action is not None and not str(action).strip().startswith("[interact]"):
            return feedback
        if self.step_count >= self._disclosure_turn:
            disclosure = self.profile_meta.get("disclosure_text", "")
            if disclosure:
                self._disclosure_done = True
                if feedback and not feedback.endswith(("\n", " ")):
                    feedback = feedback + " "
                feedback = (feedback or "") + disclosure
        return feedback

    def _note_termination(self, agent_info):
        """记录一次 terminated=True 的真假判定（假终止 = orchestrator 线程崩溃）。

        判据见模块顶部 _FAKE_TERM_STATS 注释：simulation_run 为空 "{}" 说明
        orchestrator 从未正常跑完（异常被 tau2 吞掉）。打**无条件**日志（不受
        config.verbose 限制），训练日志 grep [tau2][orchestrator-crash] 即可
        实时监控崩溃率——此前该类崩溃完全静默，10 step 训练里绝大多数奖励
        信号实为噪声而无人察觉。
        """
        self._last_agent_info = agent_info or {}
        self._orchestrator_crashed = _is_empty_simulation_run(agent_info)
        if self._orchestrator_crashed:
            _FAKE_TERM_STATS["crashed"] += 1
            print(f"[tau2][orchestrator-crash] task={self.task_id}: terminated=True but "
                  f"orchestrator never finished (empty simulation_run). Task reward is 0 "
                  f"by crash, not by failure; experience scoring will be skipped. "
                  f"(process-wide: crashed={_FAKE_TERM_STATS['crashed']}, "
                  f"normal={_FAKE_TERM_STATS['normal']})")
        else:
            _FAKE_TERM_STATS["normal"] += 1
            print(f"[tau2][episode-ended] task={self.task_id}: orchestrator finished "
                  f"normally (total crashed={_FAKE_TERM_STATS['crashed']}, "
                  f"normal={_FAKE_TERM_STATS['normal']})")

    def _has_real_user_message(self) -> bool:
        """对话中是否存在至少一条真实的用户消息（开场白或非占位用户回复）。

        假终止场景下用户从未真正回应（feedback 是 "(the user did not send a
        new message this turn)" 占位符，可能还拼了披露文本后缀），对这种空壳
        对话做终局体验评分只会产出噪声奖励。此检查是 _orchestrator_crashed
        之外的第二道保险，覆盖其他未知的崩溃/空转模式。
        """
        if (getattr(self, "_opening_utterance", None) or "").strip():
            return True
        placeholder = "(the user did not send a new message this turn)"
        for m in self.conversation_history:
            if m.get("role") == "user":
                c = (m.get("content") or "").strip()
                if c and not c.startswith(placeholder):
                    return True
        return False

    async def _maybe_score_experience_async(self) -> float:
        """终局按真实 user_profile 用打分模型评分体验分（只算一次）。返回加权体验分。"""
        if not self.enable_profile or self._experience_scored or not self.user_profile:
            return 0.0
        self._experience_scored = True

        # ---- 假终止防御：orchestrator 崩溃导致的 terminated 不做体验评分 ----
        # 崩溃轨迹里用户从未真正回应，LLM Judge 对着 Agent 的一句独白也能打出
        # 0.2~1.0 的"体验分"（10 step 训练实测），会被 GRPO 当成合法奖励学走
        # "说一句得体的话然后立刻终止"的捷径。此处直接跳过，不注入任何奖励。
        if getattr(self, "_orchestrator_crashed", False):
            print(f"[tau2][experience-skip] task={self.task_id}: orchestrator crashed "
                  f"(fake termination); skip experience scoring, inject 0 reward.")
            return 0.0
        # ---- 空对话防御：无任何真实用户消息的对话不做体验评分 ----
        if not self._has_real_user_message():
            print(f"[tau2][experience-skip] task={self.task_id}: no real user message "
                  f"in conversation; skip experience scoring, inject 0 reward.")
            return 0.0

        try:
            from .prompt_async import async_score_experience
            model_config = {
                "api_key": self.config.api_key,
                "model_name": self.config.user_model,
                "base_url": self.config.base_url,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "timeout": self.config.timeout,
            }
            # 体验评分的对话记录需带上用户开场第一句（first 透露就在这句里，
            # 而 conversation_history 不含开场白）。只在这里拼，不污染原 history。
            _history_for_judge = list(self.conversation_history)
            _opening = getattr(self, "_opening_utterance", None)
            if _opening:
                _history_for_judge = [{"role": "user", "content": _opening}] + _history_for_judge
            exp_score, breakdown = await async_score_experience(
                self.user_profile, _history_for_judge, model_config
            )
            self.experience_breakdown = breakdown
            if isinstance(breakdown, dict) and breakdown.get("error"):
                self.experience_score = None
            else:
                self.experience_score = exp_score
            weighted = exp_score * getattr(self.config, "experience_reward_weight", 1.0)
            self.total_reward += weighted
            # 无条件摘要日志：此前的 [experience] 打印被 config.verbose 挡住，
            # 10 step 训练审计时无法从日志确认体验评分是否真的触发过（一度误判
            # 为"从未触发"）。verbose 下额外打印完整 breakdown。
            if isinstance(breakdown, dict) and breakdown.get("error"):
                print(f"[tau2][experience] task={self.task_id} judge returned error "
                      f"(no reward injected): {breakdown.get('error')}")
            else:
                print(f"[tau2][experience] task={self.task_id} score={exp_score} "
                      f"weighted={weighted}")
            if self.config.verbose:
                print(f"[experience] score={exp_score} breakdown={breakdown}")
            return weighted
        except Exception as e:
            print(f"[tau2][experience] task={self.task_id} scoring failed: {e}")
            return 0.0

    def _handle_memory_action(self, action_str: str) -> Tuple[str, float, bool]:
        """处理 [memory] 动作：规则判分（无 LLM），不转发给 tau2。"""
        from .user_profile import evaluate_memory_action
        mem_content = action_str[len("[memory]"):].strip()
        fb, reward = evaluate_memory_action(
            mem_content, self.user_profile, self.memory,
            self.config.memory_correct_reward, self.config.memory_wrong_penalty,
            affected_attribute=self.profile_meta.get("affected_attribute"),
            solved_state=self._memory_solved_state,
        )
        self.conversation_history.append({"role": "agent", "content": action_str})
        self.conversation_history.append({"role": "database", "content": fb})
        return fb, reward, False

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------
    def _execute_action(self, action_str: str) -> Tuple[str, float, bool]:
        """Execute the action and return (feedback, reward, terminated)."""
        if action_str.startswith("[search]"):
            return self._handle_search_action(action_str)
        elif action_str.startswith("[interact]"):
            return self._handle_interact_action(action_str)
        elif action_str.startswith("[answer]"):
            return self._handle_answer_action(action_str)
        else:
            return "Invalid action type.", 0.0, False

    def _handle_search_action(self, action_str: str) -> Tuple[str, float, bool]:
        """Handle [search] action - return tools or help info（本地处理，不转发给 tau2）。"""
        query = action_str[len("[search]"):].strip().lower()

        if query == "tools":
            if not self.tools_info_called:
                self.tools_info_called = True
                feedback = self._format_tools_info()
            else:
                feedback = "Tools information is already provided in previous turns in our conversation. Please directly refer to those information and do not search for available tools again."
        elif query == "help":
            feedback = self._format_help_info()
        else:
            feedback = f"Search not supported for '{query}'. Please search for available tools by providing 'tools' in content or show help information by providing 'help' in content."

        self.conversation_history.append({"role": "agent", "content": action_str})
        self.conversation_history.append({"role": "database", "content": feedback})
        return feedback, 0.0, False

    def _handle_interact_action(self, action_str: str) -> Tuple[str, float, bool]:
        """Handle [interact] - direct communication with user.

        content 为纯文本，直接转发给 tau2 的 AgentGymEnv.step()；tau2 的
        parse_action_string 会自动识别为纯文本消息并发给用户模拟器。
        """
        content = action_str[len("[interact]"):].strip()

        try:
            obs_str, reward, terminated, truncated, agent_info = self._agent_env.step(content)
        except Exception as e:
            feedback = f"Error communicating with user: {str(e)}"
            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "user", "content": feedback})
            return feedback, 0.0, False

        feedback = strip_role_prefix(obs_str) or "(the user did not send a new message this turn)"

        if terminated:
            # tau2 原生任务完成分（连续值），episode 真正结束时才结算，单独记录，
            # 不与其他奖励来源混在一起。
            self.task_reward = reward
            self._note_termination(agent_info)

        # ---- 隐性透露注入（仅 [interact]，交互体验层）----
        feedback = self._maybe_inject_disclosure(feedback, action=action_str)

        self.conversation_history.append({"role": "agent", "content": action_str})
        self.conversation_history.append({"role": "user", "content": feedback})

        return feedback, reward, terminated

    def _handle_answer_action(self, action_str: str) -> Tuple[str, float, bool]:
        """Handle [answer] - tool call parsing and execution.

        content 为 JSON 格式的工具调用，直接转发给 AgentGymEnv.step()——tau2
        原生就能解析这种 JSON（ToolCall 格式），与 TauGym 的 [answer] 完全一致。

        注意：结束对话（TauGym 里的 [finish]）在 tau2 里就是调用这里的
        {"name": "done", "arguments": {}}，走的正是这条通用路径，不需要
        Tau2Env 额外处理（见模块顶部注释）。
        """
        content = action_str[len("[answer]"):].strip()

        # 前置校验：不合法的 JSON 直接本地拦截，避免让 tau2 把它当纯文本发给用户
        # （parse_action_string 在解析失败时会静默 fallback 为纯文本消息）。
        try:
            parsed = json.loads(content)
            if not isinstance(parsed, dict) or "name" not in parsed:
                raise ValueError("missing 'name' field")
        except Exception:
            feedback = ('Invalid tool call format. Please provide valid JSON format in content '
                        'when calling the internal tool, e.g. {"name": tool_name, "arguments": '
                        '{"arg_1": "value_1", "arg_2": "value_2"}}.')
            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "database", "content": feedback})
            return feedback, 0.0, False

        try:
            obs_str, reward, terminated, truncated, agent_info = self._agent_env.step(content)
        except Exception as e:
            feedback = f"Error executing tool call: {str(e)}"
            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "database", "content": feedback})
            return feedback, 0.0, False

        feedback = strip_role_prefix(obs_str) or "(tool call executed, no textual result returned)"

        if terminated:
            self.task_reward = reward
            self._note_termination(agent_info)

        self.conversation_history.append({"role": "agent", "content": action_str})
        self.conversation_history.append({"role": "database", "content": feedback})

        return feedback, reward, terminated

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------
    def _format_tools_info(self) -> str:
        """Format available tools information as string（数据来自 tau2 的 info["tools"]）。"""
        if not self._tools_cache:
            return "No tools information available."

        info_lines = ["Available Tools:"]
        for tool in self._tools_cache:
            name = getattr(tool, "name", "unknown")
            desc = getattr(tool, "short_desc", "") or getattr(tool, "long_desc", "") or "No description"
            info_lines.append(f"- {name}: {desc}")

            params_model = getattr(tool, "params", None)
            fields = getattr(params_model, "model_fields", None) if params_model is not None else None
            if fields:
                info_lines.append("  Parameters:")
                for pname, finfo in fields.items():
                    pdesc = getattr(finfo, "description", "") or ""
                    info_lines.append(f"    - {pname}: {pdesc}")

        return "\n".join(info_lines)

    def _format_help_info(self) -> str:
        lines = [
            "You should choose from one of the following:",
            "        * search: search for available tools by providing \"tools\" in content or show this help information by providing \"help\" in content",
            "        * interact: directly communicate with user by providing a message in content",
            "        * answer: call an internal tool by providing the tool name and its arguments in JSON format in content (e.g. {\"name\": tool_name, \"arguments\": {\"arg_1\": \"value_1\", \"arg_2\": \"value_2\"}}). To end the conversation once the user's request is fulfilled, call answer with {\"name\": \"done\", \"arguments\": {}}.",
        ]
        if self.enable_profile:
            lines.append(
                "        * memory: update your memory of the user's communication preferences by "
                "providing {\"attribute\": attr_name, \"label\": label_value} in content"
            )
        lines.append(
            "        Please always call the `interact_with_env` tool to provide your choice and "
            "content for the next step. Usually you should first understand the user's request and "
            "figure out what internal tool you should invocate. Based on this final goal, you should "
            "then inversely think about how to get the information (argument contents) needed to "
            "reach this goal, either through invocating other internal tools or directly asking the user."
        )
        return "\n".join(lines)

    def render(self, mode="human"):
        """Render the current state of the environment."""
        if not self.current_task:
            print("No task loaded. Call reset() first.")
            return

        print("\n" + "=" * 60)
        print("TAU2 GYM SESSION")
        print("=" * 60)
        print(f"Domain: {self.domain}")
        print(f"Task ID: {self.config.data_source}")
        print(f"Steps taken: {self.step_count}/{self.config.max_steps}")
        print(f"Total reward: {self.total_reward}")

        if self.last_feedback:
            print("\nLast User Message:")
            print(f"  {self.last_feedback}")

        if self.action_history:
            print("\nRecent Actions:")
            for i, action in enumerate(self.action_history[-3:], 1):
                print(f"  {i}. {action}")

        print("=" * 60)

    def close(self):
        """Clean up resources.

        注意（已知残留风险，详见 markdown/Tau2Gym迁移设计.md §5.2）：如果本 episode
        是被我们自己的 config.max_steps 截断而非 tau2 Orchestrator 自然结束，底层
        AgentGymEnv 内部的 orchestrator 后台线程会停留在等待下一个动作的阻塞状态，
        因为是 daemon 线程不会阻塞进程退出，但长期运行的评测/训练进程里会有轻微的
        线程数堆积。这里保持与 TauGym 的 close() 一致（no-op），暂不做主动清理。
        """
        pass

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)
        return [seed]
