#!/usr/bin/env python3
"""ColGym Phase 5 画像层单元测试（详见 markdown/ColGym用户画像与记忆.md Phase B）。

运行：python3 gyms/ColGym/test_profile_colgym.py
（memory/披露/reward 组合不依赖 LLM；体验评分走 mock）
"""
import asyncio
import json
import sys

sys.path.insert(0, "gyms/ColGym")

from colgym.config import ColGymConfig
from colgym.env.col_env import ColBenchEnv
from colgym.env.user_profile import (
    evaluate_memory_action,
    build_experience_transcript,
    compute_experience_reward_from_judgment,
)

GT = '''\
def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):
    if year >= 1970:
        return {'employees': employees - 126, 'profits': profits_per_book * 0.5 * magazine_subscriptions}
    else:
        return {'employees': employees, 'profits': profits_per_book * magazine_subscriptions}
'''

TASK = {
    "task_id": "unit:profile",
    "problem_description": "Create a python function to assess Grove Press...",
    "ground_truth": GT,
    "test_cases": {k: v for k, v in enumerate([
        "calculate_grove_press_stats(1969, 140, 500, 200000)",
        "calculate_grove_press_stats(1970, 140, 500, 200000)",
    ])},
}

PASSED = []


def check(name, cond, detail=""):
    PASSED.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail and not cond else ""))


def make_env(profile_case="drift", affected="tone", hint="early", **kw):
    """构造带画像的 env（不调 LLM：模拟器 mock 掉）。"""
    import random as _r
    rng = _r.Random(7)
    from colgym.env.user_profile import generate_profile_and_memory
    bundle = generate_profile_and_memory(rng, profile_case, affected, real_first_name=None)
    profile, memory, meta = bundle["user_profile"], bundle["init_memory"], bundle["profile_meta"]
    meta["disclosure_turn_hint"] = hint
    cfg = ColGymConfig(
        data_source=TASK, user_model="unused", base_url="",
        enable_user_profile=True, user_profile=profile,
        init_memory=memory, profile_meta=meta, **kw)
    env = ColBenchEnv(cfg)
    env.reset()
    # mock 模拟器（不调 LLM）
    env._simulator = type("M", (), {"respond": lambda self, msg, hist: "Sure, the rule is X."})()
    return env, profile, memory, meta


print("== A. memory 判分矩阵（规则，无 LLM）==")
prof = {"tone": "warm", "verbosity": "concise",
        "address": {"style": "name", "value": "John"}, "jargon": "plain"}
mem = {"tone": None, "verbosity": "concise",
       "address": {"style": "name", "value": "John"}, "jargon": "plain"}
solved = {}
fb, r = evaluate_memory_action('{"attribute": "tone", "label": "warm"}', prof, dict(mem),
                               affected_attribute="tone", solved_state=solved)
check("改对(affected) = +0.5", r == 0.5 and "matches" in fb)
fb, r = evaluate_memory_action('{"attribute": "tone", "label": "warm"}', prof, dict(mem),
                               affected_attribute="tone", solved_state=dict(solved))
check("已改对再改 = -0.5", r == -0.5)
fb, r = evaluate_memory_action('{"attribute": "jargon", "label": "plain"}', prof, dict(mem),
                               affected_attribute="tone", solved_state={})
check("改非affected(本来就对) = -0.5", r == -0.5)
fb, r = evaluate_memory_action('not json', prof, dict(mem),
                               affected_attribute="tone", solved_state={})
check("格式错 = 0.0", r == 0.0)
fb, r = evaluate_memory_action('{"attribute": "tone", "label": "warm"}', prof, dict(mem),
                               affected_attribute=None, solved_state={})
check("complete 数据任何改写 = -0.5", r == -0.5)
m2 = {"tone": None, "verbosity": "concise",
      "address": {"style": None, "value": None}, "jargon": "plain"}
fb, r = evaluate_memory_action('{"attribute": "address", "label": "name", "value": "John"}',
                               prof, m2, affected_attribute="address", solved_state={})
check("address 补对(含value) = +0.5", r == 0.5)

print("== B. 披露时机 ==")
env, prof, mem, meta = make_env(hint="first")
first_msg = env.conversation_history[0]["content"]
check("first 披露拼进开场白", meta["disclosure_text"] in first_msg
      and TASK["problem_description"] in first_msg)
check("first 已标记 sent", env._disclosure_sent is True)

env2, _, _, meta2 = make_env(hint="early")
check("early 开场白无披露", meta2["disclosure_text"] not in
      env2.conversation_history[0]["content"])
env2._disclose_at_turn = 2  # 手动钉到第2轮
fb1 = env2.step("[interact] q?")[0]["feedback"]   # T1: interact 但未到轮
check("early 未到轮不注入(T1)", meta2["disclosure_text"] not in fb1, fb1[:80])
fb2 = env2.step("[interact] q?")[0]["feedback"]   # T2: 到轮 interact
check("early 到轮注入(T2)", meta2["disclosure_text"] in fb2, fb2[:80])
fb3 = env2.step("[interact] q?")[0]["feedback"]   # T3: 已注入过
check("early 只注入一次(T3)", meta2["disclosure_text"] not in fb3)

print("== C. reward 组合 ==")
env3, prof3, _, meta3 = make_env(profile_case="missing", affected="tone", hint="first")
true_tone = prof3["tone"]
obs, r_mem, term, trunc, _ = env3.step(
    f'[memory] {{"attribute": "tone", "label": "{true_tone}"}}')
check("memory 即时奖励当步返回", r_mem == 0.5 and not term)
obs, r_fin, term, trunc, _ = env3.step(f"[answer] {GT}")
# 口径对齐 tau2：终局返回 task+experience（memory 0.5 只在当步给过，
# 不进终局累计——R2G/token-sum 聚合下双计会突破设计上限 2.5）
check("终局返回 task(1.0)+exp(0, 无画像评分mock)", r_fin == 1.0 and term, f"r={r_fin}")

env4, _, _, _ = make_env()
env4.config.max_steps = 2
env4.step("[search] tools")
obs, r_tr, term, trunc, _ = env4.step("[search] help")
check("truncated 返回累计分(memory为0)", trunc and not term and r_tr == 0.0)

print("== D. 无画像数据 = 向后兼容 ==")
cfg = ColGymConfig(data_source=TASK, user_model="unused", base_url="")
env5 = ColBenchEnv(cfg); env5.reset()
check("enable_profile 默认 False", env5.enable_profile is False)
obs5, *_ = env5.step('[memory] {"attribute": "tone", "label": "warm"}')
check("无画像时 [memory] 返回不可用提示", "not available" in obs5["feedback"],
      obs5["feedback"][:60])
r5 = asyncio.run(env5.step_async("[answer] " + GT))[1]
check("无画像时 answer 分不受影响", r5 == 1.0)

print("== E. transcript 角色映射 ==")
hist = [
    {"role": "user", "content": "req + disclosure"},
    {"role": "assistant", "content": "hi John"},
    {"role": "database", "content": "Expected output: 1"},
    {"role": "assistant", "content": "code?"},
]
tr = build_experience_transcript(hist)
check("assistant->AGENT", tr.count("AGENT: hi John") == 1)
check("user/database->USER/ENV", tr.count("USER/ENV: req") == 1
      and tr.count("USER/ENV: Expected") == 1)
check("无 agent 角色残留", "AGENT: code?" in tr)

print("== F. 体验评分 mock ==")
jd = {"tone": {"rating": "good"}, "verbosity": {"rating": "fair"},
      "address": {"rating": "poor"}, "jargon": {"rating": "good"},
      "asked_profile": False}
sc, bd = compute_experience_reward_from_judgment(jd)
check("评分换算 0.2+0.1+0+0.2+0.2=0.7", abs(sc - 0.7) < 1e-9, f"{sc}")
jd2 = dict(jd, asked_profile=True)
sc2, _ = compute_experience_reward_from_judgment(jd2)
check("问了画像无 bonus", abs(sc2 - 0.5) < 1e-9)

n_fail = sum(1 for _, ok in PASSED if not ok)
print(f"\n===== {len(PASSED) - n_fail}/{len(PASSED)} PASS =====")
sys.exit(1 if n_fail else 0)
