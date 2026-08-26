"""
IRA-RL 修复（Phase 2）：tau-bench 用户模拟器 thinking 泄漏补丁。

问题：tau_bench.envs.user 里所有用户模拟策略（LLMUserSimulationEnv /
ReactUserSimulationEnv / VerifyUserSimulationEnv / ReflectionUserSimulationEnv /
verify() / reflect()）都通过模块级的 `completion` 符号统一调用 litellm，且：
  1. 调用时没有关闭 Qwen3 系列的 thinking（不传 chat_template_kwargs.enable_thinking），
     训练时直连 Qwen3-32B 会把完整 `<think>...</think>` 块写进 message.content；
  2. 该 content 被原样存入 self.messages（供下一轮继续发送）、原样作为返回值——
     导致：(a) Agent 收到的"用户消息"里混入大段内部推理噪音；
           (b) <think> 块逐轮累积，很快撑爆用户模拟器自己的上下文窗口
               （实测训练中一条轨迹在第2轮就报 ContextWindowExceededError，
               导致后续全部轮次失效）。

修复策略（不改动 tau_bench 源文件，仅在本包内做猴子补丁）：
  在 taugym 包被 import 时，一次性替换 `tau_bench.envs.user.completion`
  （模块级符号，Python 按调用时的模块全局查找，替换后对该模块内所有引用都生效）：
  - 默认关闭 thinking（extra_body.chat_template_kwargs.enable_thinking=False），
    可用环境变量 USER_SIM_ENABLE_THINKING=1 显式打开（与 TravelGym 侧同名开关
    语义一致，方便统一管理）；
  - 兜底：即使某些 serving/代理丢弃了 extra_body（如 hy3_proxy 只转发
    {model,messages,stream}）导致 thinking 没被真正关闭，也在返回前把
    `<think>...</think>`（含未闭合的情况）从 message.content 里剥离干净，
    避免泄漏给 Agent、避免污染存入 self.messages 的历史。

幂等：模块级标志位保证重复 import/多进程 fork 后不会重复打补丁。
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


def apply_tau_bench_thinking_patch():
    """给 tau_bench.envs.user 打补丁：关闭 thinking + 兜底剥离泄漏内容。"""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import tau_bench.envs.user as _tau_user_mod
    except Exception:
        return  # tau_bench 未安装/不可用时静默跳过，不影响其余功能

    _original_completion = _tau_user_mod.completion

    @functools.wraps(_original_completion)
    def _patched_completion(*args, **kwargs):
        enable_thinking = os.environ.get("USER_SIM_ENABLE_THINKING", "0").strip().lower() in ("1", "true", "yes")
        if not enable_thinking:
            extra_body = dict(kwargs.get("extra_body") or {})
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            extra_body["chat_template_kwargs"] = ctk
            kwargs["extra_body"] = extra_body
        res = _original_completion(*args, **kwargs)
        try:
            message = res.choices[0].message
            if getattr(message, "content", None):
                message.content = _strip_think(message.content)
        except Exception:
            pass  # 结构异常时不阻断主流程，交给上层原有的容错逻辑处理
        return res

    _tau_user_mod.completion = _patched_completion
    _PATCHED = True
