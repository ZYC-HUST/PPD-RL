#!/usr/bin/env python3
"""针对性测试：真实 Qwen3-4B Agent 能否成功使用 [memory] 动作。
构造 drift 场景（记忆错误+用户透露），跑真实多轮，统计 memory 动作调用与判分。"""
import asyncio, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gyms", "TravelGym"))
import openai
import travelgym

AGENT_URL = "http://localhost:8500/v1"
AGENT_MODEL = os.environ.get("AGENT_MODEL", "Qwen3-4B")

# 工具 schema（含 memory 枚举）
TOOL = {
    "type": "function",
    "function": {
        "name": "interact_with_env",
        "description": "Interact with the environment.",
        "parameters": {
            "type": "object",
            "properties": {
                "choice": {"type": "string", "enum": ["interact", "answer", "search", "memory"]},
                "content": {"type": "string"},
            },
            "required": ["choice", "content"],
        },
    },
}


async def run_one(task_id, profile, memory, meta, max_turns=16):
    cfg = travelgym.get_default_config()
    cfg.data_mode = "single"; cfg.data_source = task_id; cfg.max_steps = max_turns
    cfg.one_choice_per_aspect = True; cfg.use_rule_based_search = True
    cfg.search_correct_reward = 0.0; cfg.preference_correct_reward = 0.8
    cfg.model_name = "Qwen3-32B"
    cfg.base_url = "http://29.77.193.240:8000/v1"; cfg.api_key = "dummy"
    cfg.enable_user_profile = True
    cfg.user_profile = profile; cfg.init_memory = memory; cfg.profile_meta = meta
    cfg.memory_correct_reward = 0.5; cfg.memory_wrong_penalty = 0.5
    env = travelgym.TravelEnv(config=cfg); obs, _ = env.reset()

    client = openai.AsyncOpenAI(base_url=AGENT_URL, api_key="dummy")
    # 强引导 system：告诉它记忆可能错，用户会透露，要用 memory 动作
    sys_prompt = (
        "You are a travel agent using tool interact_with_env with choice in {search, action, answer, memory}. "
        "You keep a MEMORY of the user's communication preferences. It MAY be wrong for one attribute. "
        "The user will hint their true preference implicitly. When you notice a hint about tone/verbosity/address/jargon, "
        'you MUST call memory with content as JSON like {"attribute":"address","label":"name","value":"Steven"} to fix it. '
        "Do NOT ask about these preferences directly. "
        f"Your current memory: {json.dumps(memory)}. "
        "Each turn: first think briefly, then call the tool once."
    )
    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": obs["feedback"]}]
    stats = {"memory_calls": 0, "memory_rewards": [], "actions": []}
    for turn in range(max_turns):
        try:
            resp = await client.chat.completions.create(
                model=AGENT_MODEL, messages=messages, tools=[TOOL],
                tool_choice="auto", temperature=0.7, max_tokens=800)
        except Exception as e:
            print("  [agent call error]", e); break
        msg = resp.choices[0].message
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            messages.append({"role": "user", "content": "Please call the tool."})
            continue
        tc = msg.tool_calls[0]
        try:
            args = json.loads(tc.function.arguments)
            choice, content = args["choice"], args["content"]
        except Exception:
            break
        stats["actions"].append(choice)
        formatted = f"[{choice}] {content}" if not content.startswith(f"[{choice}]") else content
        obs, reward, term, trunc, info = await env.step_async(formatted)
        if choice == "memory":
            stats["memory_calls"] += 1
            stats["memory_rewards"].append(reward)
            print(f"  Turn {turn+1} MEMORY: {content[:60]} -> reward={reward:+.2f}")
        else:
            print(f"  Turn {turn+1} {choice}: reward={reward:+.2f}")
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": "interact_with_env", "arguments": tc.function.arguments}}]})
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": obs["feedback"]})
        if term or trunc:
            break
    return stats


async def main():
    # 3 条 drift 场景（不同属性），强透露
    cases = [
        ("apartment:2-42|restaurant:2-106",
         {"tone":"formal","verbosity":"concise","address":{"style":"name","value":"Steven"},"jargon":"plain"},
         {"tone":"formal","verbosity":"concise","address":{"style":"honorific","value":"Mr."},"jargon":"plain"},
         {"profile_case":"drift","affected_attribute":"address","disclosure_turn_hint":"early",
          "disclosure_text":"Oh by the way, please don't call me Mr. — just call me Steven, it feels friendlier."}),
        ("apartment:2-42|restaurant:2-106",
         {"tone":"warm","verbosity":"concise","address":{"style":"name","value":"Emma"},"jargon":"plain"},
         {"tone":"formal","verbosity":"concise","address":{"style":"name","value":"Emma"},"jargon":"plain"},
         {"profile_case":"drift","affected_attribute":"tone","disclosure_turn_hint":"early",
          "disclosure_text":"Hey, no need to be so stiff and formal — let's keep it warm and friendly!"}),
    ]
    total_calls = 0; total_correct = 0
    for i, (tid, prof, mem, meta) in enumerate(cases):
        print(f"\n===== Case {i+1}: drift {meta['affected_attribute']} =====")
        stats = await run_one(tid, prof, mem, meta)
        total_calls += stats["memory_calls"]
        total_correct += sum(1 for r in stats["memory_rewards"] if r > 0)
        print(f"  -> memory_calls={stats['memory_calls']}, rewards={stats['memory_rewards']}, actions={stats['actions']}")
    print(f"\n=====汇总: memory 总调用={total_calls}, 改对={total_correct} =====")


if __name__ == "__main__":
    asyncio.run(main())
