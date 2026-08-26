"""畸形工具调用兜底（salvage）——统一 DSL 动作协议的格式纠错层。

背景（2026-08-20 定位，详见 markdown/ColGym工具改造方案.md §10）：
- IRA-RL 四个 Gym（Travel/Tau/Tau2/ColGym）共享同一套 DSL：所有动作
  （search/interact/answer/memory/transfer/think/finish）都通过唯一注册
  工具 interact_with_env 的 {"choice": ..., "content": ...} 参数表达。
- 小模型（Qwen3-4B）在写长 payload（尤其 Python 代码）时，会系统性地把
  <tool_call> 的 name 写成 DSL 的 choice 枚举值（如 {"name": "answer",
  "arguments": {...}}），而不是注册的工具名 interact_with_env。
- sglang 的 parse_base_json（sglang/srt/function_call/base_format_detector.py）
  按 name 精确匹配工具名，不匹配则整个调用被静默丢弃（只留服务端 warning，
  客户端不可见），表现为 finish_reason="tool_calls" 但 tool_calls==[]。
- 评测侧（eval/eval.py）自 Tau2Gym 调试期起用本函数兜底；实测依赖度：
  ColGym exec100 的 90 次最终交卷中 81 次靠它救回（反事实 Succ 39%→7%）、
  tau2 评测 34% 动作级触发。训练侧此前没有等价机制，导致 ColGym 5-step
  冒烟中 76% 的会话死在第二个模型响应处（无有效调用 → episode 静默终止）。
- 2026-08-20 起本模块成为唯一事实来源：eval.py 与训练 rollout
  （verl/workers/rollout/sglang_rollout/sglang_rollout_customized.py）
  共享同一实现，保证评测-训练口径一致。

设计原则（与 eval.py 的历史实现语义逐字节一致，勿改动）：
- 只救"参数完整、仅 name 写错/写进纯文本"的调用，忠实还原模型意图；
- 不伪造任何模型没说过的内容（arguments 为空字典时返回 None——伪造空
  动作会在 temperature=0 下形成"每次都成功救回"的确定性死循环，历史教训
  见函数内注释）；
- 不触碰奖励/环境逻辑，纯动作解释层，环境感知不到 salvage 的存在。

历史 bug 修复记录（保留自 eval.py，两次真实事故）：
1. arguments 是裸字符串时直接当 content（曾致 8/30=26.7% 的 Tau2Gym
   轨迹陷入空 content 死循环）；
2. arguments 是空字典时返回 None（曾致"completed=True 但 max_turns 全耗
   在伪造空动作上"的隐蔽死循环）。
"""

import json
import re
from typing import Any, Dict, Optional

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# 已知的 DSL 动作枚举（四 Gym 并集）：
# - search/interact/answer/memory：四 Gym 通用
# - transfer：Tau2Gym 专属（转接人工等；2026-08-20 补入——此前 eval 侧
#   遗漏该值，畸形 transfer 调用救不回）
# - think：TauGym 训练日志观察到的偶发动作
# - finish：TauGym 旧版结束动作（schema 已移除，防御性保留兼容）
KNOWN_CHOICES = ("search", "interact", "answer", "memory", "transfer", "think", "finish")


def salvage_malformed_tool_call(raw_content: str) -> Optional[Dict[str, Any]]:
    """从裸文本里救回被 sglang 丢弃的畸形工具调用，返回 {"choice":..., "content":...}
    或 None（无法救回，维持原有失败路径）。

    触发前提：结构化 tool_calls 解析失败/为空（调用已被 sglang 服务端丢弃），
    但模型实际生成的文本里包含完整的 <tool_call>...</tool_call> JSON 块。
    """
    if not raw_content:
        return None
    m = _TOOL_CALL_TAG_RE.search(raw_content)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1))
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None

    name = parsed.get("name")
    raw_args = parsed.get("arguments")
    # 已确认的严重 bug（曾导致 8/30=26.7% 的 Tau2Gym 轨迹陷入死循环）：当模型把
    # `arguments` 直接写成一个**字符串**（即把消息正文本身当成 arguments 的值，
    # 而不是包进 {"message": "..."} / {"content": "..."} 里）时，此前的实现会因为
    # `not isinstance(args, dict)` 而把这段文本整个丢弃、回退成 `content=""`。空
    # content 会被 tau2/TauGym 的环境层拒绝（"Action cannot be empty"），模型看到
    # 报错后往往会用一模一样的文本重试，salvage 函数又原样丢弃一次——在
    # temperature=0 下形成确定性死循环，一直重复到 max_turns 耗尽。
    # 修复：`arguments` 是字符串时，直接把它当成 content 本身，不再兜底成空。
    if isinstance(raw_args, str):
        args = {}
        string_args = raw_args
    elif isinstance(raw_args, dict):
        args = raw_args
        string_args = None
    else:
        args = parsed.get("parameters") if isinstance(parsed.get("parameters"), dict) else {}
        string_args = None

    if name == "interact_with_env" and isinstance(args, dict) and "choice" in args and "content" in args:
        # 模型把正确的工具名/参数结构原样写进了纯文本里（未走结构化 tool_calls），
        # 直接复用即可。
        return {"choice": args["choice"], "content": args["content"]}

    if name in KNOWN_CHOICES:
        # 模型把 choice 枚举值误当成了独立工具名调用，把 arguments 里最像正文的字段
        # 捞出来当 content（依次尝试常见字段名，最后兜底整份 arguments 序列化）。
        if string_args is not None:
            content = string_args
        else:
            content = args.get("content", args.get("message"))
            if content is None:
                if args:
                    content = json.dumps(args, ensure_ascii=False)
                else:
                    # 修复（第二次发现，见 retail:test:71 复现记录）：此前这里在
                    # `args` 为空字典（如 `{"name":"search","arguments":{}}`，模型
                    # 想调用但没给出任何有效字段）时会兜底成空字符串 ""，看似"救回
                    # 了一次调用"，实际是伪造了一个毫无信息量的空动作。空 content
                    # 会被环境层拒绝（"Search not supported for ''"之类），而
                    # temperature=0 下模型会用完全相同的输出重试，伪造出的空动作
                    # 又被再次"成功救回"——形成比直接失败更隐蔽的确定性死循环
                    # （表现为 completed=True，因为循环没有抛异常，只是把
                    # max_turns 预算耗尽在无意义的空动作上）。这种情况没有任何
                    # 内容可以救，不应该强行伪造一个动作，返回 None 让外层走
                    # 失败路径（评测侧由 rollout() 的整段重试机制处理；训练侧
                    # 维持"无有效调用 → episode 终止"的既有语义）。
                    return None
        return {"choice": name, "content": content}

    return None
