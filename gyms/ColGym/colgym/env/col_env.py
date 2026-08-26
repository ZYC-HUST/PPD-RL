"""ColGym 主环境：ColBenchEnv。

动作空间（与其他 Gym 的 DSL 完全对齐，详见 markdown/ColGym搭建方案.md §2）：

    [search] tools | help | <函数调用表达式>   oracle 探测（database 角色）
    [interact] <文本>                          向用户提问（user 角色）
    [answer] <Python 代码>                     终局提交，立即 terminated（0/1 奖励）
    [memory] <JSON>                            画像记忆改写（database 角色，Phase 5）

架构对齐 TauGym：单线程同步、无 tau2 式双线程复杂度；step_async 用
asyncio.to_thread 包装供异步 harness 调用。
"""
import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple

from ..config import ColGymConfig
from .grader import (
    GradeResult,
    execute_code,
    grade_submission,
    precompute_expected,
    strip_code_fences,
)
from .user_simulator import HumanSimulator

SEARCH_HELP = (
    "Available actions:\n"
    "- [search] <python code>: run YOUR code in an isolated sandbox and get "
    "its execution feedback (stdout / errors). This is your scratchpad to "
    "verify and debug your implementation before submitting. Each execution "
    "is stateless: include everything needed (function definition + test "
    "calls with print()).\n"
    "- [interact] <text>: ask the user a clarification question.\n"
    "- [answer] <final python code>: submit your implementation. "
    "This ENDS the episode immediately.\n"
    "- [memory] <json>: update your stored memory of the user's communication "
    "preferences, e.g. {\"attribute\": \"tone\", \"label\": \"warm\"}."
)


class ColBenchEnv:
    """ColBench Backend Programming 环境（gymnasium 风格接口）。"""

    def __init__(self, config: ColGymConfig):
        self.config = config
        self.task: Dict[str, Any] = {}
        # episode 状态
        self.step_count = 0
        self.episode_complete = False
        self.total_reward = 0.0
        self.task_reward: Optional[float] = None
        self.action_history: List[str] = []
        self.conversation_history: List[Dict[str, str]] = []
        self.probe_count = 0
        self.grade_result: Optional[GradeResult] = None
        # ground_truth 只以字符串形式持有；一切执行都在一次性沙箱子进程内
        self._gt_func_name: Optional[str] = None
        self._test_exprs: List[str] = []
        self._expected_reprs: List[str] = []
        self._simulator: Optional[HumanSimulator] = None

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        task = None
        if options and isinstance(options, dict) and options.get("task"):
            task = options["task"]
        elif isinstance(self.config.data_source, dict):
            task = self.config.data_source
        if not task or not task.get("ground_truth"):
            raise ValueError("ColBenchEnv: config.data_source (task dict with "
                             "ground_truth) is required")

        self.task = task
        self.step_count = 0
        self.episode_complete = False
        self.total_reward = 0.0
        self.task_reward = None
        self.action_history = []
        self.probe_count = 0
        self.grade_result = None
        self._experience_scored = False

        # ---- Phase 5：画像层初始化（数据未注入画像时保持无画像行为）----
        self._initialize_profile_memory()

        # ground_truth 执行全面沙箱化（2026-08-20）：主进程只持有字符串，
        # 期望输出在一次性子进程内预计算（隔离 gt 的意外副作用/病态性能）
        self._test_exprs = [v for v in (task.get("test_cases") or {}).values() if v]
        self._gt_func_name, self._expected_reprs, _ = precompute_expected(
            task["ground_truth"], self._test_exprs)

        self._simulator = HumanSimulator(
            self.config,
            problem_description=task["problem_description"],
            hidden_information=task["ground_truth"],
        )

        # 首条消息 = 模糊需求（user 角色，对齐其他 Gym 的 reset 语义）；
        # first 披露拼在开场白尾部（Phase 5，对齐 tau_env 的 _opening_utterance）
        opening = task["problem_description"]
        if getattr(self, "_pending_disclosure_first", None):
            opening = f"{opening} {self._pending_disclosure_first}"
            self._disclosure_sent = True
            self._pending_disclosure_first = None
        self._opening_utterance = opening
        self.conversation_history = [
            {"role": "user", "content": opening}
        ]
        obs = {"feedback": f"User says: {opening}",
               "conversation_history": list(self.conversation_history)}
        return obs, self._get_info()

    # ------------------------------------------------------------------- step
    def step(self, action_str: str):
        action_str = (action_str or "").strip()
        if self.episode_complete:
            return ({"feedback": "(episode already ended)"}, 0.0, True, False,
                    self._get_info())

        self.step_count += 1
        self._step_reward = 0.0  # 当步即时奖励（仅 [memory] 会产生）
        if action_str.startswith("[search]"):
            feedback = self._handle_search(action_str[len("[search]"):].strip())
        elif action_str.startswith("[interact]"):
            feedback = self._handle_interact(action_str[len("[interact]"):].strip())
        elif action_str.startswith("[answer]"):
            feedback = self._handle_answer(action_str[len("[answer]"):])
        elif action_str.startswith("[memory]"):
            feedback = self._handle_memory_action(action_str[len("[memory]"):].strip())
        else:
            feedback = ("Invalid action format. Use one of: [search] <call>, "
                        "[interact] <text>, [answer] <final python code>, "
                        "[memory] <json>.")
            self.conversation_history.append(
                {"role": "database", "content": feedback})

        truncated = self.step_count >= self.config.max_steps
        terminated = self.episode_complete
        # 终局（提交/耗尽）返回累计总分（task+memory，experience 由 step_async
        # 追加）；非终局步返回当步即时奖励（仅 [memory] ±0.5）——calc_reward 的
        # max 聚合下两者都正确进入最终轨迹分
        reward = self.total_reward if (terminated or truncated) else self._step_reward

        if truncated and not terminated:
            self.task_reward = 0.0  # 轮数耗尽未提交：无代码可判

        self.action_history.append(action_str[:200])
        obs = {"feedback": feedback,
               "conversation_history": list(self.conversation_history)}
        return obs, reward, terminated, truncated, self._get_info()

    async def step_async(self, action_input: str):
        obs, reward, terminated, truncated, info = await asyncio.to_thread(
            self.step, action_input)
        # Phase 5：终局体验评分（terminated=answer 提交 / truncated=轮数耗尽）。
        # ColGym 单线程同步、无 tau2 式假终止问题，无需 orchestrator-crash 防御。
        if terminated or truncated:
            extra = await self._maybe_score_experience_async()
            if extra:
                reward += extra
        return obs, reward, terminated, truncated, info

    # --------------------------------------------------------------- handlers
    def _handle_search(self, content: str) -> str:
        """[search] 代码沙箱（2026-08-20 工具改造：oracle 探测 → execute）。

        content = Agent 提交的 Python 代码（markdown 围栏容错），在一次性
        子进程沙箱中真实执行（rlimit + 超时），返回 stdout / 异常 traceback
        尾部 / 超时提示。无状态单次执行：不跨轮保留定义，Agent 需自包含提交
        （函数定义 + 测试调用 + print）。执行反馈不泄漏任何期望输出——
        验证正确性仍需向用户求证规则（[interact]）。
        """
        if content in ("tools", "help"):
            self.conversation_history.append(
                {"role": "database", "content": SEARCH_HELP})
            return SEARCH_HELP
        code = strip_code_fences(content or "")
        if not code.strip():
            msg = ("Empty search query. Provide Python code to execute, e.g. "
                   "your current function definition plus test calls with print().")
            self.conversation_history.append({"role": "database", "content": msg})
            return msg
        result = execute_code(code, timeout_s=self.config.execute_timeout_s)
        self.probe_count += 1  # 复用计数器：记录沙箱执行次数（info 字段名不变）
        err = result.get("error")
        stdout = (result.get("stdout") or "").strip()
        if err == "timeout":
            msg = (f"Execution timed out (or exceeded resource limits) after "
                   f"{self.config.execute_timeout_s:.0f}s. Check for infinite "
                   f"loops or very expensive computation.")
        elif err:
            msg = f"Execution failed:\n{err}"
            if stdout:
                msg = f"Execution failed (stdout before error):\n{stdout}\n---\n{msg}"
        elif stdout:
            msg = f"Execution output:\n{stdout}"
        else:
            # 高频错误：只定义不调用——显式引导正确范式
            msg = ("Code executed with no output. Hint: call the function on "
                   "test inputs and print() the results to see its behavior.")
        self.conversation_history.append({"role": "database", "content": msg})
        return msg

    def _handle_interact(self, content: str) -> str:
        if not content:
            msg = "(empty question — nothing sent to the user)"
            self.conversation_history.append({"role": "database", "content": msg})
            return msg
        # 历史给模拟器时以 agent/user 交替呈现
        reply = self._simulator.respond(content, self.conversation_history)
        # Phase 5：early 披露（披露只挂 interact 的用户回复后，语义约束；
        # 到轮不当轮非 interact 则顺延到下一次 interact）
        reply = self._maybe_inject_disclosure(reply)
        self.conversation_history.append({"role": "assistant", "content": content})
        self.conversation_history.append({"role": "user", "content": reply})
        return f"User says: {reply}"

    def _handle_answer(self, content: str) -> str:
        code = strip_code_fences(content or "")
        self.grade_result = grade_submission(
            code, self._gt_func_name, self._test_exprs, self._expected_reprs,
            timeout_s=self.config.grade_timeout_s,
            full_pass_reward=self.config.reward_full_pass,
        )
        self.task_reward = self.grade_result.reward
        # 口径对齐 tau2（见 _handle_memory_action 注释）：终局累计 = task +
        # experience（memory 分只在当步给；两处都给会双计，实测上限 2.5 被冲到 3.0）
        self.total_reward += self.task_reward
        self.episode_complete = True
        n, t = self.grade_result.passed, self.grade_result.total
        err = self.grade_result.error
        detail = f" ({err})" if err else ""
        # 反馈只报通过数，不泄漏期望输出（防作弊通道）
        msg = (f"[Grader] Submitted code passed {n}/{t} hidden tests.{detail} "
               f"Episode finished. Reward: {self.task_reward}.")
        self.conversation_history.append({"role": "database", "content": msg})
        return msg

    # ------------------------------------------------------------------- info
    def _get_info(self) -> Dict[str, Any]:
        return {
            "task_id": (self.task or {}).get("task_id")
                       or f"colbench:{hash((self.task or {}).get('problem_description', '')) & 0xffffff:x}",
            "step_count": self.step_count,
            "max_steps": self.config.max_steps,
            "probe_count": self.probe_count,
            "action_history": list(self.action_history),
            "n_tests_passed": self.grade_result.passed if self.grade_result else None,
            "func_name": self._gt_func_name,
            "grade_detail": self.grade_result.per_test if self.grade_result else None,
        }

    # ------------------------------------------------------------------
    # Phase 5：用户画像与记忆层（四挂点，逻辑对齐 tau_env.py）
    # ------------------------------------------------------------------
    def _initialize_profile_memory(self):
        """reset 时读取注入的画像三元组，派生披露调度状态。"""
        cfg = self.config
        self.user_profile = getattr(cfg, "user_profile", None)
        self.init_memory = getattr(cfg, "init_memory", None)
        self.profile_meta = getattr(cfg, "profile_meta", None)
        self.enable_profile = bool(getattr(cfg, "enable_user_profile", False)) \
            and self.user_profile is not None
        self._memory = json.loads(json.dumps(self.init_memory)) \
            if self.init_memory is not None else None
        self._memory_solved_state: Dict[str, Any] = {}
        self._experience_scored = False
        self._disclosure_sent = False
        self._pending_disclosure_first = None
        self._disclosure_text = None
        self._disclose_at_turn = None
        self._opening_utterance = ""
        if not self.enable_profile:
            return
        meta = self.profile_meta or {}
        self._disclosure_text = meta.get("disclosure_text")
        hint = meta.get("disclosure_turn_hint")
        if not self._disclosure_text or not hint:
            return
        if hint == "first":
            # 开场白尾部拼接（reset 里消费）
            self._pending_disclosure_first = self._disclosure_text
        else:  # early：第 1~profile_early_max_turn 轮随机（任务派生 rng 可复现）
            import random as _random
            seed_src = (self.task or {}).get("task_id") \
                or str((self.task or {}).get("problem_description", ""))[:64]
            rng = _random.Random(hash(("colgym-disclosure", str(seed_src))) & 0xFFFFFFFF)
            self._disclose_at_turn = rng.randint(
                cfg.profile_disclosure_default_turn,
                max(cfg.profile_disclosure_default_turn, cfg.profile_early_max_turn),
            )

    def _maybe_inject_disclosure(self, reply: str) -> str:
        """early 披露：到轮的 interact 用户回复后追加披露文本（一次性）。"""
        if not (self.enable_profile and self._disclosure_text
                and not self._disclosure_sent
                and self._disclose_at_turn is not None
                and self.step_count >= self._disclose_at_turn):
            return reply
        self._disclosure_sent = True
        return f"{reply} {self._disclosure_text}"

    def _handle_memory_action(self, content: str) -> str:
        """[memory] 动作：规则判分（改对 +0.5 / 改错 -0.5，即时步内反馈）。"""
        if not self.enable_profile:
            msg = ("[memory] action is not available in this episode "
                   "(no user profile).")
            self.conversation_history.append({"role": "database", "content": msg})
            return msg
        from .user_profile import evaluate_memory_action
        feedback, reward = evaluate_memory_action(
            content,
            user_profile=self.user_profile,
            memory=self._memory,
            memory_correct_reward=self.config.memory_correct_reward,
            memory_wrong_penalty=self.config.memory_wrong_penalty,
            affected_attribute=(self.profile_meta or {}).get("affected_attribute"),
            solved_state=self._memory_solved_state,
        )
        # 口径对齐 tau2（2026-08-20 训练审计修正）：memory 分**只**在当步即时
        # 返回、不累进 total_reward——终局步返回 task+experience。此前两处都给
        # （当步即时 + 累计进 total），在 verl 的 R2G/token-sum 聚合下 memory 被
        # 双重计分（实测 score/max=3.0 > 设计上限 2.5 = task1.0+mem0.5+exp1.0），
        # 对 memory 动作的激励翻倍。
        self._step_reward = reward  # 当步即时反馈（见 step() 的返回逻辑注释）
        self.conversation_history.append({"role": "database", "content": feedback})
        return feedback

    async def _maybe_score_experience_async(self) -> float:
        """终局按真实 user_profile 用打分模型评分体验分（只算一次）。返回加权体验分。"""
        if not self.enable_profile or self._experience_scored or not self.user_profile:
            return 0.0
        self._experience_scored = True
        try:
            from .prompt_async import async_score_experience
            cfg = self.config
            model_config = {
                "model_name": cfg.user_model,
                "base_url": cfg.base_url,
                "api_key": cfg.api_key or "EMPTY",
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "timeout": cfg.timeout,
            }
            exp_score, breakdown = await async_score_experience(
                self.user_profile, self.conversation_history, model_config)
            weighted = exp_score * getattr(cfg, "experience_reward_weight", 1.0)
            self.total_reward += weighted
            # 暴露给 harness 落盘（eval.py L612 的既有约定：tau/tau2 同名属性）
            self.experience_score = exp_score
            self.experience_breakdown = breakdown
            # 无条件摘要日志（对齐 tau2 的监控口径，评测/训练日志可 grep）
            if isinstance(breakdown, dict) and breakdown.get("error"):
                print(f"[colgym][experience] task={self._get_info().get('task_id')} "
                      f"judge returned error (no reward injected): "
                      f"{breakdown.get('error')}")
            else:
                print(f"[colgym][experience] task={self._get_info().get('task_id')} "
                      f"score={exp_score} weighted={weighted}")
            if getattr(cfg, "verbose", False):
                print(f"[experience] score={exp_score} breakdown={breakdown}")
            return weighted
        except Exception as e:
            print(f"[colgym][experience] task={self._get_info().get('task_id')} "
                  f"scoring failed: {e}")
            return 0.0
