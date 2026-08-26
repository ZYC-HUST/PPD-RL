"""ColGym 用户模拟器（human collaborator）。

复刻 InfoPO 的 human_simulator_code_prompt 模板（ICLR/InfoPO/gyms/ColBenchGym/
colbenchgym/prompts/human_simulator_code_prompt.txt）与调用参数：temperature=0、
max_tokens=4096、回复截断 400 字符。隐藏信息 = ground_truth 源码（InfoPO
run_simulate_api.py L339 的原始设计，一份答案两用）。

Qwen3 系列用户模拟器默认关闭 thinking（对齐 TauGym/Tau2Gym 的
USER_SIM_ENABLE_THINKING=0 语义），避免 <think> 块污染对话历史。
"""
from typing import List, Optional

from openai import OpenAI

HUMAN_SIMULATOR_CODE_PROMPT = """You are a helpful assistant
===
[Problem Description]
{problem_description}
===
[Hidden Information]
{hidden_information}
===
[Dialogue History]
{str_dialogue_history}




[New Message from AI Assistant]
{new_message}
"""

# 2026-08-20 v2 基线审计发现模拟器严重"泄题"（35% 回复直接贴完整实现代码、
# 97% 顶满 400 字符上限 → 基线 Pass 0.591 vs InfoPO 论文 ≈0.27 虚高一倍）。
# 根因：InfoPO 原版模板只有"根据隐藏信息回答"的约束，没有"仅答所问/禁贴码"
# ——hy3 上游模型过于主动。此系统约束将其角色钉死为"知道自己需求的用户"：
# 只用自然语言回答被问到的点，永不暴露隐藏实现。
SIMULATOR_SYSTEM_PROMPT = (
    "You are role-playing as a human user who knows the Hidden Information "
    "(the exact rules behind your request). Follow these rules STRICTLY:\n"
    "1. Answer ONLY the specific question the AI assistant asked. Never "
    "volunteer extra rules, examples, or details that were not asked for.\n"
    "2. NEVER write, show, or hint at Python code, function implementations, "
    "code blocks, or pseudo-code — describe behavior in plain natural language "
    "only. If the assistant asks you to write code, refuse politely: "
    "'I need YOU to write the code; I can only describe what it should do.'\n"
    "3. Keep each answer short (1-2 sentences) unless the question truly "
    "requires more.\n"
    "4. If the answer is not in the Hidden Information, say you don't know.\n"
    "5. Stay in character as a demanding but reasonable customer."
)


def str_dialogue_history(history: List[dict]) -> str:
    """InfoPO 原版对话历史格式：user/agent 交替，\\n\\n\\n\\n 分隔。"""
    turns = []
    for m in history:
        role = "user" if m.get("role") == "user" else "agent"
        turns.append(f"{role}: {m.get('content', '')}")
    return "\n\n\n\n".join(turns)


class HumanSimulator:
    def __init__(self, config, problem_description: str, hidden_information: str):
        self.config = config
        self.problem_description = problem_description
        self.hidden_information = hidden_information
        self.client = OpenAI(
            api_key=config.api_key or "EMPTY",
            base_url=config.base_url or None,
            timeout=config.timeout,
        )

    def respond(self, agent_message: str, history: List[dict]) -> str:
        prompt = HUMAN_SIMULATOR_CODE_PROMPT.format(
            problem_description=self.problem_description,
            hidden_information=self.hidden_information,
            str_dialogue_history=str_dialogue_history(history),
            new_message=agent_message,
        )
        extra_body = None
        if not getattr(self.config, "user_sim_enable_thinking", False):
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = self.client.chat.completions.create(
            model=self.config.user_model,
            messages=[
                {"role": "system", "content": SIMULATOR_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            extra_body=extra_body,
        )
        content = resp.choices[0].message.content or ""
        limit = getattr(self.config, "human_response_char_limit", 400)
        if limit and len(content) > limit:
            content = content[:limit]
        return content.strip()
