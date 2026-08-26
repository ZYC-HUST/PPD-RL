"""
TravelEnv: A Gymnasium environment for travel planning preference elicitation.

This module provides a Gymnasium environment where agents interact with simulated
users to elicit travel preferences and provide recommendations.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Tuple, List, Set
import random
import asyncio
import json

from .prompts import evaluate_action
from .prompt_async import async_evaluate_action
from .task_data import load_tasks, get_task_by_id
from ..config import TravelGymConfig, get_default_config


class TravelEnv(gym.Env):
    """
    TravelGym Environment for travel planning preference elicitation.
    
    This environment simulates a conversation between an agent and a user
    where the agent needs to elicit travel preferences and provide recommendations.
    """
    
    def __init__(self, config: TravelGymConfig = None):
        """Initialize the TravelGym environment."""
        super().__init__()
        
        # Set configuration
        self.config = config if config is not None else get_default_config()
        self.config.validate()
        
        # Set random seed if provided
        if self.config.seed is not None:
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)
        
        # Load available tasks based on configuration
        self.current_task_index = 0
        self._load_tasks()
        
        # Define action and observation spaces
        # Action space is text input (we'll use Box for simplicity)
        self.action_space = spaces.Text(max_length=1000)
        
        # Observation space is a dictionary
        self.observation_space = spaces.Dict({
            "task_description": spaces.Text(max_length=5000),
            "goal": spaces.Text(max_length=500),
            "feedback": spaces.Text(max_length=5000),
            "step_count": spaces.Box(low=0, high=self.config.max_steps, shape=(), dtype=int),
            "episode_complete": spaces.Discrete(2),
            "total_preferences": spaces.Box(low=0, high=100, shape=(), dtype=int),
            "remaining_preferences": spaces.Box(low=0, high=100, shape=(), dtype=int),
            "elicitation_ratio": spaces.Box(low=0.0, high=1.0, shape=(), dtype=float),
            "last_reward": spaces.Box(low=-10.0, high=10.0, shape=(), dtype=float)
        })
        
        # Initialize state variables
        self.reset()
    
    def _load_tasks(self):
        """Load tasks based on configuration."""
        if self.config.data_mode == "random":
            self.tasks = load_tasks(self.config)
        elif self.config.data_mode == "single":
            # Find the specific task
            task = get_task_by_id(self.config.data_source)
            self.tasks = [task]
        elif self.config.data_mode == "list":
            # Load multiple specific tasks
            self.tasks = []
            for task_id in self.config.data_source:
                try:
                    task = get_task_by_id(task_id)
                    self.tasks.append(task)
                except ValueError:
                    if self.config.verbose:
                        print(f"Warning: Task '{task_id}' not found, skipping")
            
            if not self.tasks:
                raise ValueError("No valid tasks found in data_source list")
        
        if self.config.verbose:
            print(f"Loaded {len(self.tasks)} tasks in {self.config.data_mode} mode")
    
    def _get_next_task(self):
        """Get the next task based on data mode."""
        if self.config.data_mode == "random":
            return random.choice(self.tasks)
        elif self.config.data_mode == "single":
            return self.tasks[0]
        elif self.config.data_mode == "list":
            # Cycle through the list
            task = self.tasks[self.current_task_index]
            self.current_task_index = (self.current_task_index + 1) % len(self.tasks)
            return task
    
    def reset(self, *, seed=None, options=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Reset the environment to start a new episode.
        
        Returns:
            Tuple of (observation, info)
        """
        # Set seed if provided
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Reset episode state
        self.episode_complete = False
        self.step_count = 0
        self.total_reward = 0.0
        
        # Reset history tracking
        self.action_history = []
        self.conversation_history = []
        self.elicited_preferences = []
        
        # Select task based on configuration
        self.current_task = self._get_next_task()
        
        # Process task data and initialize preferences
        self._initialize_preferences()
        
        # Initialize state tracking for search and choices
        self._initialize_state_list()

        # ---- User Profile & Memory 交互体验层 初始化 ----
        self._initialize_profile_memory()
        
        # Create initial observation
        initial_desc = self.current_task.get("initial_desc", "Let's start the conversation!")
        # first 透露：在用户开场第一句里就直接带上隐性透露话术（只注入一次）
        if (self.enable_profile and self._disclosure_turn == 0 and not self._disclosure_done
                and self.profile_meta.get("disclosure_text")):
            disclosure = self.profile_meta.get("disclosure_text", "")
            if disclosure:
                self._disclosure_done = True
                if initial_desc and not initial_desc.endswith(("\n", " ")):
                    initial_desc = initial_desc + " "
                initial_desc = (initial_desc or "") + disclosure
        # 记录用户开场第一句（含first 透露）。注意：不写入 conversation_history，
        # 以免改变用户模拟器看到的上下文（保持原 UserRL 行为不变）；
        # 仅供终局体验评分拼 transcript 用，否则 first 透露评分模型看不到。
        self._opening_utterance = initial_desc
        observation = {
            "task_description": self.current_task.get("scenario", ""),
            "goal": "Elicit travel preferences and provide appropriate recommendations.",
            "feedback": initial_desc,
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
            "remaining_preferences": len(self.remaining_preferences),
            "elicitation_ratio": self._calculate_elicitation_ratio(),
            "last_reward": 0.0
        }
        
        # Create info dictionary
        info = {
            "task_id": self.current_task.get("id", ""),
            "preferences_summary": self._get_remaining_preferences_summary(),
            "action_history": self.action_history.copy(),
            "conversation_history": self.conversation_history.copy(),
            "elicited_preferences": self.elicited_preferences.copy(),
            "total_reward": self.total_reward
        }
        
        if self.config.verbose:
            print(f"🎯 New Episode Started")
            print(f"Task ID: {info['task_id']}")
            print(f"Total Preferences: {observation['total_preferences']}")
            print(f"Scenario: {observation['task_description'][:100]}...")
        
        return observation, info
    
    def _initialize_preferences(self):
        """Initialize preferences from the current task."""
        self.remaining_preferences = []
        
        # Extract preferences from task data
        preferences_data = self.current_task.get("preferences", {})
        dimensions = self.current_task.get("dimensions", [])
        
        pref_id_counter = 1
        for dimension in dimensions:
            if dimension in preferences_data:
                dim_data = preferences_data[dimension]
                if "preferences" in dim_data:
                    for pref_list in dim_data["preferences"]:
                        if isinstance(pref_list, list) and len(pref_list) >= 4:
                            # Format: [aspect, subcategory, preference_text, implicit_elicitation, ...]
                            preference = {
                                "id": f"P{pref_id_counter}",
                                "aspect": pref_list[0],
                                "subcategory": pref_list[1], 
                                "preference": pref_list[2],
                                "implicit_elicitation": pref_list[3],
                                "dimension": dimension,
                                "elicited": False
                            }
                            self.remaining_preferences.append(preference)
                            pref_id_counter += 1
        
        # If no preferences found, create empty list
        if not self.remaining_preferences:
            self.remaining_preferences = []
    
    def _initialize_state_list(self):
        """Initialize state tracking for search and answer evaluation."""
        self.state_list = {
            "search_times": 0,
            "nonpreference_times": 0,
            "search_arguments": [],
            "remaining_best_options": [],
            "remaining_correct_options": [],
            "choice_initials": [],
            "active_elicited_preferences": 0,
            "passive_elicited_preferences": 0,
            # 每个 aspect 已获得的 search 最高分（potential-based shaping 用）。
            # 规则化 search 奖励改为"只给相对历史最好成绩的增量"，防止 Agent
            # 反复提交同一个"参数不全对"的查询来重复刷取部分分（实测曾占 search 总奖励 33%）。
            "search_best_score": {},
        }
        
        # Initialize search arguments from task dimensions
        dimensions = self.current_task.get("dimensions", [])
        self.state_list["search_arguments"] = dimensions.copy()
        
        # Initialize best and correct options from task data
        preferences_data = self.current_task.get("preferences", {})
        for dimension in dimensions:
            if dimension in preferences_data:
                dim_data = preferences_data[dimension]
                # Add correct options
                if "correct_ids" in dim_data:
                    self.state_list["remaining_correct_options"].extend(dim_data["correct_ids"])
                # Add best options using best_id
                if "best_id" in dim_data:
                    self.state_list["remaining_best_options"].append(dim_data["best_id"])
    
    def _initialize_profile_memory(self):
        """初始化用户画像/记忆状态（交互体验层）。默认关闭，enable_user_profile 时生效。"""
        import copy as _copy
        import random as _random
        self.enable_profile = bool(getattr(self.config, "enable_user_profile", False))
        self.user_profile = getattr(self.config, "user_profile", None)
        self.memory = _copy.deepcopy(getattr(self.config, "init_memory", None)) if self.enable_profile else None
        self.profile_meta = getattr(self.config, "profile_meta", None) or {}
        self._disclosure_done = False
        self._experience_scored = False
        self.experience_breakdown = None
        self.experience_score = None
        # [memory] 唯一 GT 解判分用：记录该条数据的可改属性是否已被改对过。
        # 每条轨迹只允许在affected_attribute 上得分一次，防止"改对后反复再改"刷分。
        self._memory_solved_state = {"memory_solved": False}
        # 决定隐性透露时机。只保留两种，均落在对话最前端（Agent 才有足够轮次体现调整）：
        #   first —— 用户开场第一句（initial_desc）里就直接透露（哨兵值 0，reset 时注入）；
        #   early —— 在对话最前面的随机某一轮（第 1~profile_early_max_turn 轮）透露。
        if self.enable_profile and self.profile_meta.get("disclosure_text"):
            hint = self.profile_meta.get("disclosure_turn_hint")
            if hint == "first":
                self._disclosure_turn = 0   # 0 = 开场首句注入（见 reset）
            elif hint == "early":
                _max_turn = max(1, int(getattr(self.config, "profile_early_max_turn", 3)))
                # 基于任务 id 派生确定性 rng，保证同一条数据每次注入轮次稳定、可复现
                _seed = hash(str(self.current_task.get("id", ""))) & 0xFFFFFFFF
                self._disclosure_turn = _random.Random(_seed).randint(1, _max_turn)
            else:
                # 兜底（旧数据/未知 hint）：默认在前几轮
                self._disclosure_turn = getattr(self.config, "profile_disclosure_default_turn", 2)
        else:
            self._disclosure_turn = None

    async def _maybe_score_experience_async(self) -> float:
        """终局按真实 user_profile 用打分模型评分体验分（只算一次）。返回加权体验分。"""
        if not self.enable_profile or self._experience_scored or not self.user_profile:
            return 0.0
        self._experience_scored = True
        try:
            from .prompt_async import async_score_experience
            model_config = {
                "api_key": self.config.api_key,
                "model_name": self.config.model_name,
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
            # 单独保存原始体验分（未加权），供评测/日志作为独立指标读取。
            # 注意：打分模型调用失败时 async_score_experience 会兜底返回 (0.0, {"error":...})，
            # 这种"失败"不能等同于"真的 0 分"，否则会把评测的体验均值虚假拉低 →
            # 这里置为 None，让统计侧自动排除（reward 仍按 0 计，不影响原有稳定性）。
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

    def _maybe_inject_disclosure(self, feedback: str, action: str = None) -> str:
        """在指定轮次把隐性透露话术自然地附加到**用户的回复**中（只注入一次）。

        约束：**只在 `[interact]` 动作的用户回复后追加**。
        原实现对任意动作的feedback 都注入，导致透露话术被拼在 `[search]` 的
        数据库检索结果之后，例如：
            ... "id": "A19"}  Hey buddy, why so formal? We can talk in a more relaxed way.
        —— 数据库返回里突然插进一句用户的话，很不自然。
        现在若到了透露轮次但当轮不是 interact（是 search/answer/memory），
        则**顺延**到之后的第一次 interact再注入（`_disclosure_done` 仍为 False）。

        `_disclosure_turn == 0` 表示 first（已在 reset 的开场首句注入），此处不再处理。
        """
        if not self.enable_profile or self._disclosure_done or not self._disclosure_turn:
            return feedback
        # 只在 interact 的用户回复里注入；其它动作顺延到下一次 interact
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

    def _calculate_elicitation_ratio(self) -> float:
        """Calculate the ratio of elicited preferences."""
        total_prefs = len(self.remaining_preferences) + len(self.elicited_preferences)
        if total_prefs == 0:
            return 0.0
        return len(self.elicited_preferences) / total_prefs
    
    def _get_remaining_preferences_summary(self) -> List[str]:
        """Get a summary of remaining preferences."""
        return [
            f"{pref['aspect']}-{pref['subcategory']}: {pref['preference'][:50]}..."
            for pref in self.remaining_preferences
        ]
    
    def close(self):
        """Clean up the environment."""
        pass

    def step(self, action_input: str) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.episode_complete:
            raise ValueError("Episode is complete. Call reset() to start a new episode.")
        
        self.step_count += 1
        action = str(action_input).strip()
        
        # Add action to history
        self.action_history.append(action)
        
        # Check for finish command
        if action.lower().startswith("[finish]"):
            self.episode_complete = True
            reward = 0.0  # No reward for finishing
            
            # Final observation
            observation = {
                "task_description": self.current_task.get("scenario", ""),
                "goal": "Elicit travel preferences and provide appropriate recommendations.",
                "feedback": f"Session ended. You elicited {len(self.elicited_preferences)}/{len(self.remaining_preferences) + len(self.elicited_preferences)} preferences. Final elicitation ratio: {self._calculate_elicitation_ratio():.2%}",
                "step_count": self.step_count,
                "episode_complete": self.episode_complete,
                "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
                "remaining_preferences": len(self.remaining_preferences),
                "elicitation_ratio": self._calculate_elicitation_ratio(),
                "last_reward": reward
            }
            
            info = {
                "task_id": self.current_task.get("id", ""),
                "preferences_summary": self._get_remaining_preferences_summary(),
                "action_history": self.action_history.copy(),
                "conversation_history": self.conversation_history.copy(),
                "elicited_preferences": self.elicited_preferences.copy(),
                "final_elicitation_ratio": self._calculate_elicitation_ratio(),
                "total_reward": self.total_reward
            }
            
            return observation, reward, True, False, info
        
        # Create model config dict for evaluation
        model_config = {
            "api_key": self.config.api_key,
            "model_name": self.config.model_name,
            "base_url": self.config.base_url,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.timeout,
        }

        # state_config
        state_config = {
            "search_correct_reward": self.config.search_correct_reward,
            "preference_correct_reward": self.config.preference_correct_reward,
            "choice_correct_reward": self.config.choice_correct_reward,
            "choice_best_reward": self.config.choice_best_reward,
            "search_failure_interval": self.config.search_failure_interval,
            "elicitation_interval": self.config.elicitation_interval,
            "wrong_choice_penalty": self.config.wrong_choice_penalty,
            "one_choice_per_aspect": self.config.one_choice_per_aspect,
            "use_rule_based_search": self.config.use_rule_based_search,
            "search_format_reward": self.config.search_format_reward,
            "search_usage_reward": self.config.search_usage_reward,
            "search_repeat_penalty": getattr(self.config, "search_repeat_penalty", 0.0),
            "search_invalid_penalty": getattr(self.config, "search_invalid_penalty", 0.0),
        }
        
        # ---- [memory] 动作拦截（sync；规则判分，无 LLM）----
        if self.enable_profile and action.startswith("[memory]"):
            from .user_profile import evaluate_memory_action
            mem_content = action[len("[memory]"):].strip()
            fb, reward = evaluate_memory_action(
                mem_content, self.user_profile, self.memory,
                self.config.memory_correct_reward, self.config.memory_wrong_penalty,
                affected_attribute=self.profile_meta.get("affected_attribute"),
                solved_state=self._memory_solved_state,
            )
            self.conversation_history.append({"role": "agent", "content": action})
            self.conversation_history.append({"role": "database", "content": fb})
            self.total_reward += reward
            truncated = self.step_count >= self.config.max_steps
            if truncated:
                self.episode_complete = True
            observation = {
                "task_description": self.current_task.get("scenario", ""),
                "goal": "Maintain your memory of the user's communication preferences.",
                "feedback": fb, "step_count": self.step_count,
                "episode_complete": self.episode_complete,
                "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
                "remaining_preferences": len(self.remaining_preferences),
                "elicitation_ratio": self._calculate_elicitation_ratio(),
                "last_reward": reward,
            }
            info = {"task_id": self.current_task.get("id", ""),
                    "conversation_history": self.conversation_history.copy(),
                    "memory": self.memory, "total_reward": self.total_reward}
            return observation, reward, False, truncated, info

        # Evaluate the action using LLM
        response, elicited_preference_ids, reward = evaluate_action(
            action, self.current_task, state_config, model_config, 
            self.conversation_history, self.remaining_preferences, self.state_list
        )
        
        # Process elicited preferences and calculate reward
        newly_elicited_preferences = []
        for pref_id in elicited_preference_ids:
            for pref in self.remaining_preferences:
                if pref['id'] == pref_id:
                    pref['elicited'] = True
                    newly_elicited_preferences.append(pref)
                    self.elicited_preferences.append(pref)
                    break
        
        # Remove elicited preferences from remaining list
        self.remaining_preferences = [
            pref for pref in self.remaining_preferences
            if pref['id'] not in elicited_preference_ids
        ]
        
        # Calculate reward based on elicited preferences and action quality
        reward = reward * self.config.reward_scale - self.config.step_penalty
        # Normalize reward to [0, 1] if configured
        if self.config.normalize_rewards:
            reward = max(0.0, min(1.0, reward))
        
        self.total_reward += reward
        
        # Check termination conditions
        terminated = self.state_list["remaining_best_options"] == []
        truncated = self.step_count >= self.config.max_steps
        # Check if one choice per aspect is enforced to terminate
        if self.config.one_choice_per_aspect and len(self.current_task["dimensions"]) == len(self.state_list["choice_initials"]):
            terminated = True
        
        if terminated or truncated:
            self.episode_complete = True

        # ---- 隐性透露注入（sync）----
        # 仅在 [interact] 的用户回复后追加；其它动作顺延到下一次 interact
        response = self._maybe_inject_disclosure(response, action=action)
        
        # Create observation
        observation = {
            "task_description": self.current_task.get("scenario", ""),
            "goal": "Elicit travel preferences and provide appropriate recommendations.",
            "feedback": response,
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
            "remaining_preferences": len(self.remaining_preferences),
            "elicitation_ratio": self._calculate_elicitation_ratio(),
            "active_elicited_preferences": self.state_list["active_elicited_preferences"],
            "passive_elicited_preferences": self.state_list["passive_elicited_preferences"],
            "last_reward": reward
        }
        
        info = {
            "task_id": self.current_task.get("id", ""),
            "preferences_summary": self._get_remaining_preferences_summary(),
            "action_history": self.action_history.copy(),
            "conversation_history": self.conversation_history.copy(),
            "elicited_preferences": self.elicited_preferences.copy(),
            "newly_elicited_preferences": newly_elicited_preferences,
            "total_reward": self.total_reward
        }
        
        if self.config.verbose:
            print(f"A: {action}")
            print(f"U: {response}")
            print(f"Elicited preferences: {len(newly_elicited_preferences)}")
            print(f"Reward: {reward:.3f}")
            print(f"Remaining: {len(self.remaining_preferences)}/{len(self.remaining_preferences) + len(self.elicited_preferences)}")
        
        return observation, reward, terminated, truncated, info
        
    async def step_async(self, action_input: str) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment asynchronously."""
        if self.episode_complete:
            raise ValueError("Episode is complete. Call reset() to start a new episode.")
        
        self.step_count += 1
        action = str(action_input).strip()
        
        # Add action to history
        self.action_history.append(action)
        
        # Check for finish command
        if action.lower().startswith("[finish]"):
            self.episode_complete = True
            reward = 0.0  # No reward for finishing
            
            # Final observation
            observation = {
                "task_description": self.current_task.get("scenario", ""),
                "goal": "Elicit travel preferences and provide appropriate recommendations.",
                "feedback": f"Session ended. You elicited {len(self.elicited_preferences)}/{len(self.remaining_preferences) + len(self.elicited_preferences)} preferences. Final elicitation ratio: {self._calculate_elicitation_ratio():.2%}",
                "step_count": self.step_count,
                "episode_complete": self.episode_complete,
                "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
                "remaining_preferences": len(self.remaining_preferences),
                "elicitation_ratio": self._calculate_elicitation_ratio(),
                "last_reward": reward
            }
            
            info = {
                "task_id": self.current_task.get("id", ""),
                "preferences_summary": self._get_remaining_preferences_summary(),
                "action_history": self.action_history.copy(),
                "conversation_history": self.conversation_history.copy(),
                "elicited_preferences": self.elicited_preferences.copy(),
                "final_elicitation_ratio": self._calculate_elicitation_ratio(),
                "total_reward": self.total_reward
            }
            
            return observation, reward, True, False, info
        
        # Create model config dict for evaluation
        model_config = {
            "api_key": self.config.api_key,
            "model_name": self.config.model_name,
            "base_url": self.config.base_url,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.timeout,
        }

        # state_config
        state_config = {
            "search_correct_reward": self.config.search_correct_reward,
            "preference_correct_reward": self.config.preference_correct_reward,
            "choice_correct_reward": self.config.choice_correct_reward,
            "choice_best_reward": self.config.choice_best_reward,
            "search_failure_interval": self.config.search_failure_interval,
            "elicitation_interval": self.config.elicitation_interval,
            "wrong_choice_penalty": self.config.wrong_choice_penalty,
            "one_choice_per_aspect": self.config.one_choice_per_aspect,
            "use_rule_based_search": self.config.use_rule_based_search,
            "search_format_reward": self.config.search_format_reward,
            "search_usage_reward": self.config.search_usage_reward,
            "search_repeat_penalty": getattr(self.config, "search_repeat_penalty", 0.0),
            "search_invalid_penalty": getattr(self.config, "search_invalid_penalty", 0.0),
        }
        
        # ---- [memory] 动作拦截（交互体验层，规则判分，无 LLM，即时结算）----
        if self.enable_profile and action.startswith("[memory]"):
            from .user_profile import evaluate_memory_action
            mem_content = action[len("[memory]"):].strip()
            fb, reward = evaluate_memory_action(
                mem_content, self.user_profile, self.memory,
                self.config.memory_correct_reward, self.config.memory_wrong_penalty,
                affected_attribute=self.profile_meta.get("affected_attribute"),
                solved_state=self._memory_solved_state,
            )
            self.conversation_history.append({"role": "agent", "content": action})
            self.conversation_history.append({"role": "database", "content": fb})
            self.total_reward += reward
            truncated = self.step_count >= self.config.max_steps
            if truncated:
                self.episode_complete = True
                reward += await self._maybe_score_experience_async()
            observation = {
                "task_description": self.current_task.get("scenario", ""),
                "goal": "Maintain your memory of the user's communication preferences.",
                "feedback": fb,
                "step_count": self.step_count,
                "episode_complete": self.episode_complete,
                "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
                "remaining_preferences": len(self.remaining_preferences),
                "elicitation_ratio": self._calculate_elicitation_ratio(),
                "last_reward": reward,
            }
            info = {
                "task_id": self.current_task.get("id", ""),
                "conversation_history": self.conversation_history.copy(),
                "memory": self.memory,
                "total_reward": self.total_reward,
            }
            return observation, reward, False, truncated, info

        # Evaluate the action using async LLM
        response, elicited_preference_ids, reward = await async_evaluate_action(
            action, self.current_task, state_config, model_config, 
            self.conversation_history, self.remaining_preferences, self.state_list
        )
        
        # Process elicited preferences and calculate reward
        newly_elicited_preferences = []
        for pref_id in elicited_preference_ids:
            for pref in self.remaining_preferences:
                if pref['id'] == pref_id:
                    pref['elicited'] = True
                    newly_elicited_preferences.append(pref)
                    self.elicited_preferences.append(pref)
                    break
        
        # Remove elicited preferences from remaining list
        self.remaining_preferences = [
            pref for pref in self.remaining_preferences
            if pref['id'] not in elicited_preference_ids
        ]
        
        # Calculate reward based on elicited preferences and action quality
        reward = reward * self.config.reward_scale - self.config.step_penalty
        # Normalize reward to [0, 1] if configured
        if self.config.normalize_rewards:
            reward = max(0.0, min(1.0, reward))
        
        self.total_reward += reward
        
        # Check termination conditions
        terminated = self.state_list["remaining_best_options"] == []
        truncated = self.step_count >= self.config.max_steps
        # Check if one choice per aspect is enforced to terminate (与 sync step对齐)
        if self.config.one_choice_per_aspect and len(self.current_task["dimensions"]) == len(self.state_list["choice_initials"]):
            terminated = True
        
        if terminated or truncated:
            self.episode_complete = True

        # ---- 隐性透露注入（交互体验层）----
        # 仅在 [interact] 的用户回复后追加；其它动作顺延到下一次 interact
        response = self._maybe_inject_disclosure(response, action=action)

        # ---- 终局用户体验评分（交互体验层）----
        if self.episode_complete:
            reward += await self._maybe_score_experience_async()
        
        # Create observation
        observation = {
            "task_description": self.current_task.get("scenario", ""),
            "goal": "Elicit travel preferences and provide appropriate recommendations.",
            "feedback": response,
            "step_count": self.step_count,
            "episode_complete": self.episode_complete,
            "total_preferences": len(self.remaining_preferences) + len(self.elicited_preferences),
            "remaining_preferences": len(self.remaining_preferences),
            "elicitation_ratio": self._calculate_elicitation_ratio(),
            "active_elicited_preferences": self.state_list["active_elicited_preferences"],
            "passive_elicited_preferences": self.state_list["passive_elicited_preferences"],
            "last_reward": reward
        }
        
        info = {
            "task_id": self.current_task.get("id", ""),
            "preferences_summary": self._get_remaining_preferences_summary(),
            "action_history": self.action_history.copy(),
            "conversation_history": self.conversation_history.copy(),
            "elicited_preferences": self.elicited_preferences.copy(),
            "newly_elicited_preferences": newly_elicited_preferences,
            "total_reward": self.total_reward
        }
        
        if self.config.verbose:
            print(f"A: {action}")
            print(f"U: {response}")
            print(f"Elicited preferences: {len(newly_elicited_preferences)}")
            print(f"Reward: {reward:.3f}")
            print(f"Remaining: {len(self.remaining_preferences)}/{len(self.remaining_preferences) + len(self.elicited_preferences)}")
        
        return observation, reward, terminated, truncated, info
