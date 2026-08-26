"""
IRA-RL 修复（tau2-bench 与自部署 LLM 服务端的兼容性补丁集合）。

包含三类问题，均在 Tau2Gym 包被 import 时自动打上（幂等），不改 tau2_bench
site-packages 源文件，仅在本包内做猴子补丁：

【补丁 1：thinking 泄漏预防（Phase 0 起）】
  tau2 的 `UserSimulator`（tau2/user/user_simulator.py）通过
  `tau2.utils.llm_utils.generate/agenerate` 统一调用 litellm，这两个函数内部
  又是通过**模块级符号** `completion`/`acompletion` 发起请求。调用时没有关闭
  Qwen3 系列的 thinking，训练/评测中如果用户模拟器直连 Qwen3 系列模型，会把
  完整 `<think>...</think>` 块写进 `AssistantMessage`/`UserMessage.content`，
  且该内容会被原样存入 tau2 自己的 `messages` 历史（下一轮继续带着发送）。
  修复：默认关闭 thinking（`extra_body.chat_template_kwargs.enable_thinking=False`），
  可用环境变量 `USER_SIM_ENABLE_THINKING=1` 显式打开（与 TravelGym/TauGym 同名
  开关语义完全一致）；兜底：即使 serving 丢弃了 `extra_body` 导致 thinking 没被
  真正关闭，也在返回前把 `<think>...</think>`（含未闭合）从响应 content 里剥离。

【补丁 2：tool_choice="auto" 兼容（2026-08 10 step 训练审计发现）】
  tau2 的 `_get_completion_args`（llm_utils.py）在有 tools 且未显式指定
  tool_choice 时默认注入 `tool_choice="auto"`。telecom 域用户模拟器自带工具
  （user_tools），自部署 sglang/vLLM 服务端若未开启
  `--enable-auto-tool-choice --tool-call-parser`，这类请求会被直接 400 拒绝：
      litellm.BadRequestError: "auto" tool choice requires
      --enable-auto-tool-choice and --tool-call-parser to be set
  实测后果：telecom 域 orchestrator 100% 崩溃（`_run_simulation` 吞掉异常后
  `_simulation_done` 置位，每次 step 立即返回 terminated=True, reward=0 的
  "假终止"，任务奖励信号全灭）。
  2026-08-19 对照实验（curl 直连远端 Qwen3-32B）进一步确认：该服务端对
  "带 tools 但缺 tool_choice"（隐式 auto）的请求**同样** 400 拒绝——即简单
  移除 tool_choice 无效；带 tools 时唯一能通过的合法 tool_choice 是 "none"。
  修复：默认把 `tool_choice="auto"` 改写为 `"none"`（模型退化为纯文本回复，
  telecom 用户模拟器工具调用暂不可用，但对话能正常进行、任务奖励信号恢复）。
  设 `TAU2_USER_SIM_TOOL_CHOICE=auto` 可保留 tau2 原生行为（当服务端已开启
  auto tool choice 时建议开启，此时 telecom 域用户侧工具调用才会真正生效）。

【补丁 3：litellm Message.reasoning_content 属性兜底（同次审计发现）】
  tau2 的 `_get_message_from_response`（llm_utils.py）无条件访问
  `response.message.reasoning_content`，而 litellm 1.93.0 的 `Message` 是
  `model_config = ConfigDict(extra="allow")` 的 pydantic 模型——**只有当响应
  JSON 里实际出现 reasoning_content 字段时该属性才存在**。本仓库默认关闭了
  用户模拟器的 thinking（见补丁 1），响应里不再携带 reasoning_content 字段，
  于是裸访问抛 `AttributeError: 'Message' object has no attribute
  'reasoning_content'`，同样导致 orchestrator 线程静默崩溃（实测 retail+airline
  域 84/101 个任务命中，~83% rollout 假终止；剩余不崩的样本是响应恰带 thinking
  或 litellm 某些分支显式设置了该属性）。
  修复：在 completion/acompletion 的包装器里，返回 response 前检查
  `choices[0].message`，属性缺失时补 `reasoning_content = None`
  （extra="allow" 允许直接赋值，已实测验证）。

打补丁位置说明：`generate`/`agenerate` 函数体内按运行时模块全局查找
`completion`/`acompletion`/`_get_completion_args` 这三个名字，替换模块级符号
后对 tau2 内所有引用生效。
"""
import os
import re
import functools

_PATCHED = False

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def _strip_think(text):
    """剥离 <think>...</think>（含未闭合情况）。若剥净后为空，兜底返回原文本
    （宁可让用户模拟器的回复带一点思考痕迹，也不要让 Agent 收到完全空的消息）。
    """
    if not text:
        return text
    cleaned = _THINK_CLOSED_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = cleaned.strip()
    return cleaned if cleaned else text.strip()


def _enable_thinking() -> bool:
    return os.environ.get("USER_SIM_ENABLE_THINKING", "0").strip().lower() in ("1", "true", "yes")


def _keep_auto_tool_choice() -> bool:
    """是否保留 tau2 原生的 tool_choice="auto" 注入。

    默认 False（移除）：自部署 sglang/vLLM 未开启 --enable-auto-tool-choice 时，
    "auto" 会被服务端直接 400 拒绝（见模块 docstring 补丁 2）。
    设 TAU2_USER_SIM_TOOL_CHOICE=auto 显式保留（服务端已支持时）。
    """
    return os.environ.get("TAU2_USER_SIM_TOOL_CHOICE", "").strip().lower() == "auto"


def _inject_disable_thinking(kwargs: dict) -> dict:
    if not _enable_thinking():
        extra_body = dict(kwargs.get("extra_body") or {})
        ctk = dict(extra_body.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = False
        extra_body["chat_template_kwargs"] = ctk
        kwargs["extra_body"] = extra_body
    return kwargs


def _strip_response_think(response):
    """兜底剥离 litellm ModelResponse 里 choices[0].message.content 的 <think> 泄漏。"""
    try:
        message = response.choices[0].message
        if getattr(message, "content", None):
            message.content = _strip_think(message.content)
    except Exception:
        pass  # 结构异常时不阻断主流程
    return response


def _ensure_reasoning_content(response):
    """兜底补齐 choices[0].message.reasoning_content 属性（见模块 docstring 补丁 3）。

    litellm 1.93.0 的 Message 为 extra="allow" 的 pydantic 模型：响应 JSON 里
    没出现 reasoning_content 字段时该属性根本不存在，而 tau2 的
    `_get_message_from_response` 会无条件访问导致 AttributeError。这里在响应
    进入 tau2 解析之前把缺失属性补成 None。
    """
    try:
        message = response.choices[0].message
        if not hasattr(message, "reasoning_content"):
            message.reasoning_content = None  # extra="allow"，可直接赋值
    except Exception:
        pass  # 结构异常时不阻断主流程
    return response


def apply_tau2_llm_patches():
    """给 `tau2.utils.llm_utils` 打全部兼容性补丁（幂等，可重复调用）。

    tau2_bench 未安装/不可用时静默跳过，不影响 Tau2Gym 包其余部分的可用性
    （跟 TauGym 的 `_patches.py` 行为保持一致）。
    """
    global _PATCHED
    if _PATCHED:
        return
    try:
        import tau2.utils.llm_utils as _tau2_llm_utils
    except Exception:
        return

    _original_completion = _tau2_llm_utils.completion
    _original_acompletion = _tau2_llm_utils.acompletion
    _original_get_completion_args = _tau2_llm_utils._get_completion_args

    @functools.wraps(_original_completion)
    def _patched_completion(*args, **kwargs):
        kwargs = _inject_disable_thinking(kwargs)
        response = _original_completion(*args, **kwargs)
        response = _strip_response_think(response)
        response = _ensure_reasoning_content(response)
        return response

    @functools.wraps(_original_acompletion)
    async def _patched_acompletion(*args, **kwargs):
        kwargs = _inject_disable_thinking(kwargs)
        response = await _original_acompletion(*args, **kwargs)
        response = _strip_response_think(response)
        response = _ensure_reasoning_content(response)
        return response

    @functools.wraps(_original_get_completion_args)
    def _patched_get_completion_args(*args, **kwargs):
        completion_args = _original_get_completion_args(*args, **kwargs)
        # tau2 默认注入 tool_choice="auto"（仅当传了 tools 且未显式指定时）。
        # 未开 auto-tool-choice 的服务端对 "auto" / 缺失（隐式 auto）都会 400，
        # 带 tools 时唯一合法值是 "none"（2026-08-19 curl 对照实验确认，见
        # 模块 docstring 补丁 2）。显式指定的 tool_choice（如 "required"）不动。
        if completion_args.get("tool_choice") == "auto" and not _keep_auto_tool_choice():
            completion_args["tool_choice"] = "none"
        return completion_args

    _tau2_llm_utils.completion = _patched_completion
    _tau2_llm_utils.acompletion = _patched_acompletion
    _tau2_llm_utils._get_completion_args = _patched_get_completion_args
    _PATCHED = True


# 向后兼容别名：旧入口名（仅 tau2gym/__init__.py 引用，已同步更新为统一入口）
apply_tau2_thinking_patch = apply_tau2_llm_patches
