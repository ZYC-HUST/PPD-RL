import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json
import traceback
from typing import Dict, Any, Tuple, List
import random
import asyncio

# Tau-bench imports
from tau_bench.envs import get_env
from tau_bench.types import Action, RESPOND_ACTION_NAME

from ..config import TauGymConfig, get_default_config


def validate_action_format(action_str: str) -> bool:
    """Simple validation of action format."""
    action_str = action_str.strip()
    # 注意：[action] 已重命名为 [interact]（与 TravelGym 术语统一，Phase 2）。
    # [memory] 属于 User Profile & Memory 交互体验层（Phase 2），格式上始终允许；
    # 未开启画像层（enable_user_profile=False）时语义上不支持，会在 step() 里回退为
    # "Invalid action type."（不影响 Phase 1 现有行为）。
    valid_prefixes = ["[search]", "[interact]", "[answer]", "[finish]", "[memory]"]
    return any(action_str.startswith(prefix) for prefix in valid_prefixes)


def parse_tau_action(action_str: str) -> Action:
    """Parse TauGym action into tau-bench Action object.

    注意：[memory] 不在这里解析——它在到达 tau-bench 之前就被 TauEnv.step() 拦截、
    规则判分，tau-bench 库完全不知道这个动作存在（详见 TauEnv._handle_memory_action）。
    """
    action_str = action_str.strip()

    if action_str.startswith("[search]"):
        content = action_str[len("[search]"):].strip()
        if content in ["tools", "help"]:
            return Action(name="search_help", kwargs={"query": content})
        else:
            return Action(name="search_tools", kwargs={"query": content})

    elif action_str.startswith("[interact]"):
        # Direct user communication - use respond action
        content = action_str[len("[interact]"):].strip()
        return Action(name=RESPOND_ACTION_NAME, kwargs={"content": content})

    elif action_str.startswith("[answer]"):
        # Parse tool call from answer
        content = action_str[len("[answer]"):].strip()
        try:
            # Try to parse as JSON for tool call
            if content.startswith('{') and content.endswith('}'):
                tool_call = json.loads(content)
                name = tool_call.get("name", "")
                arguments = tool_call.get("arguments", {})
                return Action(name=name, kwargs=arguments)
            else:
                parts = content.split(':', 1)
                name = parts[0].strip()
                kwargs = json.loads(parts[1].strip())
                return Action(name=name, kwargs=kwargs)
        except Exception:
            # If parsing fails, treat as invalid action
            return Action(name="invalid_action", kwargs={"content": content})

    elif action_str.startswith("[finish]"):
        return Action(name="finish", kwargs={})

    else:
        return Action(name="invalid_action", kwargs={"content": action_str})


class TauEnv(gym.Env):
    """
    TauGym Environment - A proxy to tau-bench for RL agents.

    This environment translates between gym-style interactions and tau-bench,
    supporting [search], [interact], [answer], and [finish] actions
    (以及 Phase 2 新增的 [memory]，仅在 enable_user_profile=True 时语义生效)。

    [interact] 即 Phase 1 里的 [action]（Phase 2 按需求统一改名为 interact，
    与 TravelGym 术语保持一致；语义不变，仍对应 tau-bench 的 RESPOND_ACTION_NAME）。
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: TauGymConfig = None):
        """
        Initialize the TauGym Environment.

        Args:
            config: TauGymConfig instance with all configuration settings
        """
        super().__init__()

        # Use provided config or default
        self.config = config or get_default_config()
        self.config.validate()

        # Environment state
        self.tau_env = None
        self.current_task = None
        self.step_count = 0
        self.episode_complete = False
        self.action_history = []
        self.conversation_history = []  # Phase 2: 结构化记录，供终局用户体验评分用
        self.total_reward = 0.0
        self.last_observation = ""
        self.last_tau_response = None
        # ---- IRA-RL 改进（Phase 2）----
        # tau-bench 原生任务完成分（0/1，稀疏，仅在 episode 结束时结算一次），单独跟踪，
        # 与画像层的 [memory] ±reward / 终局体验分严格区分，避免评测/训练把三者混进
        # 同一个 reward 数值后无法拆开分析（详见 markdown/TauGym迁移设计.md §5 的风险提示）。
        self.task_reward = None

        # Set random seed if provided
        if self.config.seed is not None:
            self.seed(self.config.seed)

        # Action space: text actions with specific formats
        self.action_space = spaces.Text(max_length=2048)

        # Observation space: dictionary containing session state and feedback
        self.observation_space = spaces.Dict({
            "instruction": spaces.Text(max_length=1024),
            "feedback": spaces.Text(max_length=2048),
            "step_count": spaces.Box(low=0, high=self.config.max_steps, shape=(), dtype=np.int32),
            "episode_complete": spaces.Box(low=0, high=1, shape=(), dtype=np.bool_),
            "tools_info": spaces.Text(max_length=8192)  # Available tools info
        })

    def _setup_tau_env(self, task_index: int = None):
        """Setup the tau-bench environment."""
        try:
            self.tau_env = get_env(
                env_name=self.config.task_category,
                user_strategy=self.config.user_strategy,
                user_model=self.config.user_model,
                task_split=self.config.task_split,
                user_provider=self.config.user_provider,
                task_index=task_index
            )

            if self.config.verbose:
                print(f"Tau-bench environment created: {self.config.task_category}")
                print(f"Total tasks available: {len(self.tau_env.tasks)}")

        except Exception as e:
            if self.config.verbose:
                print(f"Failed to create tau-bench environment: {e}")
                traceback.print_exc()
            raise RuntimeError(f"Failed to create tau-bench environment: {e}")

    def _get_task_index_from_id(self, task_id: str) -> int:
        """Extract task index from task ID (e.g., 'retail-019' -> 19)."""
        if task_id is None:
            return 0

        try:
            # Extract number from task_id like "retail-019" or "airline-005"
            parts = str(task_id).split('-')
            if len(parts) >= 2:
                return int(parts[-1])
            else:
                return int(task_id)
        except (ValueError, IndexError):
            if self.config.verbose:
                print(f"Invalid task_id format: {task_id}, using index 0")
            return 0

    def reset(self, seed=None, options=None):
        """Reset the environment to start a new episode."""
        if seed is not None:
            self.seed(seed)

        # Get task index from config
        task_index = self._get_task_index_from_id(self.config.data_source)

        # Setup tau-bench environment
        self._setup_tau_env(task_index)

        # Reset tau-bench environment
        reset_response = self.tau_env.reset(task_index=task_index)
        self.last_observation = reset_response.observation
        self.current_task = reset_response.info.task

        # Reset episode state
        self.step_count = 0
        self.episode_complete = False
        self.action_history = []
        self.conversation_history = []
        self.total_reward = 0.0
        self.last_tau_response = None
        self.task_reward = None

        self.tools_info_called = False

        # ---- User Profile & Memory 交互体验层 初始化（Phase 2）----
        self._initialize_profile_memory()

        # first 透露：仅做内部记账（供终局体验评分拼 transcript 用），不修改这里的
        # 返回值本身——训练/评测实际展示给 Agent 的 first 透露走**数据层注入**
        # （parquet 里静态的开场 user 消息，见 markdown/TauGym用户画像与记忆.md §6），
        # 因为 env_manager 里 reset() 的返回值本就被训练管线丢弃（与 TravelGym 早期
        # 同款 bug 同源）。这里的 `_opening_utterance` 只是让同一个 env 实例内部的
        # 终局体验评分能"看到"first 透露内容，跟数据层注入的文本保持一致（相同的
        # profile_meta、相同的模板选择逻辑）。
        opening = self.last_observation
        if (self.enable_profile and self._disclosure_turn == 0 and not self._disclosure_done
                and self.profile_meta.get("disclosure_text")):
            disclosure = self.profile_meta.get("disclosure_text", "")
            if disclosure:
                self._disclosure_done = True
                if opening and not opening.endswith(("\n", " ")):
                    opening = opening + " "
                opening = (opening or "") + disclosure
        self._opening_utterance = opening

        # Create tools info string
        tools_info = self._format_tools_info()

        # Create initial observation
        observation = {
            "instruction": self.current_task.instruction,
            "feedback": f"User says: {self.last_observation}",
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "tools_info": tools_info
        }

        # Create info dictionary
        info = {
            "task_id": self.config.data_source,
            "task_category": self.config.task_category,
            "task_index": task_index,
            "tau_task": self.current_task.model_dump()
        }

        if self.config.verbose:
            print(f"New episode started!")
            print(f"Task: {self.current_task.instruction}")
            print(f"User: {self.last_observation}")

        return observation, info

    def step(self, action_input: str) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment (sync; tau-bench 本身是同步库)."""
        if self.episode_complete:
            raise ValueError("Episode is complete. Call reset() to start a new episode.")

        self.step_count += 1
        action_str = str(action_input).strip()

        # Add action to history
        self.action_history.append(action_str)

        # Validate action format
        if not validate_action_format(action_str):
            feedback = "Invalid action format: " + action_str + ". Please follow the system instruction to call the interact tool."
            reward = 0.0
            terminated = False
            truncated = False
        elif self.enable_profile and action_str.startswith("[memory]"):
            # ---- [memory] 动作拦截（交互体验层，规则判分，无 LLM，即时结算）----
            feedback, reward, terminated, truncated = self._handle_memory_action(action_str)
        else:
            try:
                feedback, reward, terminated, truncated = self._execute_action(action_str)
            except Exception as e:
                feedback = f"Error executing action: {str(e)}"
                reward = 0.0
                terminated = False
                truncated = False
                if self.config.verbose:
                    print(f"Error in step: {e}")
                    traceback.print_exc()

        # Check truncation
        truncated = truncated or self.step_count >= self.config.max_steps

        if terminated or truncated:
            self.episode_complete = True

        self.total_reward += reward

        # Create observation
        observation = {
            "instruction": self.current_task.instruction,
            "feedback": feedback,
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "tools_info": self._format_tools_info()
        }

        # Create info dictionary
        info = {
            "raw_action": action_str,
            "task_id": self.config.data_source,
            "task_category": self.config.task_category,
            "action_history": self.action_history.copy(),
            "conversation_history": self.conversation_history.copy(),
            "total_reward": self.total_reward,
            "task_reward": self.task_reward,
            "tau_response": self.last_tau_response.model_dump() if self.last_tau_response else None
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

        IRA-RL 修复（Phase 2）：原实现直接同步调用 `self.step()`（`return self.step(action_input)`），
        而 tau-bench 库本身是**同步阻塞**的（内部同步调用 litellm 用户模拟器 / 同步执行工具），
        在并发 rollout 场景下这会**阻塞整个事件循环**，让同一批次里其他协程的 IO 等待被"插队"
        卡住（对应 TauGym迁移设计.md §6.3 提到的风险）。现改为用 `asyncio.to_thread` 把这部分
        同步阻塞工作丢到线程池执行，真正释放事件循环；若本步导致 episode 结束，再 await
        终局用户体验评分（真正的异步 LLM 调用，画像层未开启时 `_maybe_score_experience_async`
        会立即自guard 返回 0.0，不产生额外开销）。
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
    # 详见 markdown/TauGym用户画像与记忆.md；实现与 TravelGym 同构，
    # 域相关差异（真实姓名复用 users.json 等）已在 taugym/env/user_profile.py 处理。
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
                # 基于任务 id 派生确定性 rng，保证同一条数据每次注入轮次稳定、可复现
                _seed = hash(str(self.config.data_source or "")) & 0xFFFFFFFF
                self._disclosure_turn = random.Random(_seed).randint(1, _max_turn)
            else:
                # 兜底（旧数据/未知 hint）：默认在前几轮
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

    async def _maybe_score_experience_async(self) -> float:
        """终局按真实 user_profile 用打分模型评分体验分（只算一次）。返回加权体验分。"""
        if not self.enable_profile or self._experience_scored or not self.user_profile:
            return 0.0
        self._experience_scored = True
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
            if self.config.verbose:
                print(f"[experience] score={exp_score} breakdown={breakdown}")
            return weighted
        except Exception as e:
            if self.config.verbose:
                print(f"[experience] scoring failed: {e}")
            return 0.0

    def _handle_memory_action(self, action_str: str) -> Tuple[str, float, bool, bool]:
        """处理 [memory] 动作：规则判分（无 LLM），不转发给 tau-bench。"""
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
        return fb, reward, False, False

    def _execute_action(self, action_str: str) -> Tuple[str, float, bool, bool]:
        """Execute the action and return feedback, reward, terminated, truncated."""

        if action_str.startswith("[search]"):
            return self._handle_search_action(action_str)
        elif action_str.startswith("[interact]"):
            return self._handle_interact_action(action_str)
        elif action_str.startswith("[answer]"):
            return self._handle_answer_action(action_str)
        elif action_str.startswith("[finish]"):
            return self._handle_finish_action(action_str)
        else:
            return "Invalid action type.", 0.0, False, False

    def _handle_search_action(self, action_str: str) -> Tuple[str, float, bool, bool]:
        """Handle [search] action - return tools or help info."""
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
        return feedback, 0.0, False, False

    def _handle_interact_action(self, action_str: str) -> Tuple[str, float, bool, bool]:
        """Handle [interact] - direct communication with user（Phase 1 里叫 [action]）。"""
        tau_action = parse_tau_action(action_str)

        try:
            response = self.tau_env.step(tau_action)
            self.last_tau_response = response
            feedback = response.observation
            reward = response.reward
            terminated = response.done
            if terminated:
                # tau-bench 原生任务完成分（0/1），episode 结束时才结算，单独记录。
                self.task_reward = reward

            # ---- 隐性透露注入（仅 [interact]，交互体验层）----
            feedback = self._maybe_inject_disclosure(feedback, action=action_str)

            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "user", "content": feedback})

            return feedback, reward, terminated, False

        except Exception as e:
            feedback = f"Error communicating with user: {str(e)}"
            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "user", "content": feedback})
            return feedback, 0.0, False, False

    def _handle_answer_action(self, action_str: str) -> Tuple[str, float, bool, bool]:
        """Handle [answer] - tool call parsing and execution."""
        tau_action = parse_tau_action(action_str)

        if tau_action.name == "invalid_action":
            feedback = "Invalid tool call format. Please provide valid JSON format in content when calling the internal tool."
            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "database", "content": feedback})
            return feedback, 0.0, False, False

        try:
            response = self.tau_env.step(tau_action)
            self.last_tau_response = response
            feedback = response.observation
            reward = response.reward
            terminated = response.done
            if terminated:
                self.task_reward = reward

            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "database", "content": feedback})

            return feedback, reward, terminated, False

        except Exception as e:
            feedback = f"Error executing tool call: {str(e)}"
            self.conversation_history.append({"role": "agent", "content": action_str})
            self.conversation_history.append({"role": "database", "content": feedback})
            return feedback, 0.0, False, False

    def _handle_finish_action(self, action_str: str) -> Tuple[str, float, bool, bool]:
        """Handle [finish] - end episode.

        注意：模型侧的工具 schema（interact_tool_tau.yaml / interact_tool_config_tau.yaml）
        已按用户要求移除 `finish` 选项，正常训练/评测中不会被模型主动触发；这里保留纯粹是
        防御性兜底（例如 test_human.py 手测、或未来需要恢复该选项时无需再改环境代码）。
        """
        # Check if we have any final reward from tau-bench
        final_reward = 0.0
        if self.last_tau_response and hasattr(self.last_tau_response, 'reward'):
            final_reward = self.last_tau_response.reward
        # [finish] 属主动放弃兜底，不代表 tau-bench 真正判定完成；只有在此之前从未
        # 真正 terminated 过（task_reward 仍为 None）时才记为 0，避免覆盖此前已经
        # 真实结算过的 task_reward。
        if self.task_reward is None:
            self.task_reward = final_reward

        feedback = f"Episode finished. Final reward: {final_reward}"
        self.conversation_history.append({"role": "agent", "content": action_str})
        self.conversation_history.append({"role": "database", "content": feedback})
        return feedback, final_reward, True, False

    def _format_tools_info(self) -> str:
        """Format available tools information as string."""
        if not self.tau_env or not hasattr(self.tau_env, 'tools_info'):
            return "No tools information available."

        info_lines = ["Available Tools:"]
        for tool in self.tau_env.tools_info:
            func_info = tool.get("function", {})
            name = func_info.get("name", "unknown")
            description = func_info.get("description", "No description")
            info_lines.append(f"- {name}: {description}")

            # Add parameters info
            params = func_info.get("parameters", {}).get("properties", {})
            if params:
                info_lines.append("  Parameters:")
                for param_name, param_info in params.items():
                    param_desc = param_info.get("description", "")
                    info_lines.append(f"    - {param_name}: {param_desc}")

        return "\n".join(info_lines)

    def _format_help_info(self) -> str:
        lines = [
            "You should choose from one of the following:",
            "        * search: search for available tools by providing \"tools\" in content or show this help information by providing \"help\" in content",
            "        * interact: directly communicate with user by providing a message in content",
            "        * answer: call an internal tool by providing the tool name and its arguments in JSON format in content (e.g. {\"name\": tool_name, \"arguments\": {\"arg_1\": \"value_1\", \"arg_2\": \"value_2\"}})",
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
        print(f"TAU GYM SESSION")
        print("=" * 60)
        print(f"Category: {self.config.task_category}")
        print(f"Task ID: {self.config.data_source}")
        print(f"Instruction: {self.current_task.instruction}")
        print(f"Steps taken: {self.step_count}/{self.config.max_steps}")
        print(f"Total reward: {self.total_reward}")

        if self.last_observation:
            print(f"\nLast User Message:")
            print(f"  {self.last_observation}")

        if self.action_history:
            print(f"\nRecent Actions:")
            for i, action in enumerate(self.action_history[-3:], 1):  # Show last 3 actions
                print(f"  {i}. {action}")

        print("=" * 60)

    def close(self):
        """Clean up resources."""
        pass

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)
        return [seed]
