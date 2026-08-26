#!/usr/bin/env python3
"""ColGym Phase 1 单元测试：search 解析边界 + answer 判分矩阵。

运行：python3 gyms/ColGym/test_env_core.py
（不依赖用户模拟器服务；interact 链路在 episode 走查中真实验证）
"""
import sys
sys.path.insert(0, "gyms/ColGym")

from colgym.config import ColGymConfig
from colgym.env.col_env import ColBenchEnv

GT = '''\
def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):
    if year >= 1970:
        return {'employees': employees - 126, 'profits': profits_per_book * 0.5 * magazine_subscriptions}
    else:
        return {'employees': employees, 'profits': profits_per_book * magazine_subscriptions}
'''

TASK = {
    "task_id": "unit:grove",
    "problem_description": "Create a python function to assess Grove Press in the early 1970s...",
    "ground_truth": GT,
    "test_cases": {k: v for k, v in enumerate([
        "calculate_grove_press_stats(1969, 140, 500, 200000)",
        "calculate_grove_press_stats(1970, 140, 500, 200000)",
        "calculate_grove_press_stats(1975, 100, 100, 1000)",
    ])},
}

PASSED = []


def make_env(**kw):
    cfg = ColGymConfig(data_source=TASK, user_model="unused", base_url="", **kw)
    env = ColBenchEnv(cfg)
    env.reset()
    return env


def check(name, cond, detail=""):
    PASSED.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail and not cond else ""))


print("== A. reset ==")
env = make_env()
check("reset 首条消息为模糊需求", env.conversation_history[0]["role"] == "user"
      and "Grove" in env.conversation_history[0]["content"])
check("期望输出预计算 3 条", len(env._expected_reprs) == 3)

print("== B. [search] 代码沙箱（2026-08-20 工具改造后）==")
obs, *_ = env.step("[search] tools")
check("保留字 tools 返回动作说明", "Available actions" in obs["feedback"])
obs, *_ = env.step("[search] help")
check("保留字 help 同样有效", "Available actions" in obs["feedback"])
CODE = ("def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):\n"
        "    if year >= 1970:\n"
        "        return {'employees': employees - 126, 'profits': profits_per_book * 0.5 * magazine_subscriptions}\n"
        "    return {'employees': employees, 'profits': profits_per_book * magazine_subscriptions}\n"
        "print(calculate_grove_press_stats(1969, 140, 500, 200000))\n"
        "print(calculate_grove_press_stats(1970, 140, 500, 200000))\n")
obs, *_ = env.step(f"[search] {CODE}")
check("执行成功返回 stdout", "{'employees': 140, 'profits': 100000000}" in obs["feedback"]
      and "{'employees': 14, 'profits': 50000000.0}" in obs["feedback"], obs["feedback"][:120])
obs, *_ = env.step("[search] x = 1 + 1")
check("空输出返回范式 hint", "no output" in obs["feedback"] and "print()" in obs["feedback"], obs["feedback"][:90])
obs, *_ = env.step("[search] print(1/0)")
check("异常返回 traceback 尾部", "Execution failed" in obs["feedback"] and "ZeroDivisionError" in obs["feedback"], obs["feedback"][:120])
obs, *_ = env.step("[search] def broken( ")
check("语法错误在沙箱内捕获", "Execution failed" in obs["feedback"] and "SyntaxError" in obs["feedback"], obs["feedback"][:100])
obs, *_ = env.step(f"[search] ```python\n{CODE}```")
check("markdown 围栏容错", "Execution output" in obs["feedback"], obs["feedback"][:80])
check("沙箱执行计数", env.probe_count == 5, f"probe={env.probe_count}")

print("== C. 执行隔离与资源限制 ==")
INFINITE = "while True:\n    pass\n"
env_cfg = make_env(execute_timeout_s=2)
obs, *_ = env_cfg.step(f"[search] {INFINITE}")
check("死循环=超时提示", "timed out" in obs["feedback"], obs["feedback"][:80])
env_mem = make_env()
obs, *_ = env_mem.step("[search] x = [0] * (10**10)")
check("内存炸弹=沙箱内失败", "Execution failed" in obs["feedback"], obs["feedback"][:100])

print("== D. [answer] 判分矩阵 ==")
GOOD = GT  # 与标准一致
HALF = '''\
def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):
    if year >= 1970:
        return {'employees': employees - 126, 'profits': profits_per_book * 0.5 * magazine_subscriptions}
    else:
        return {'employees': 0, 'profits': 0}
'''
SYNTAX = "def broken( "
INFINITE = '''\
def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):
    while True:
        pass
'''
FENCED = "```python\n" + GT + "\n```"

env3 = make_env(grade_timeout_s=3)
obs, r, term, trunc, info = env3.step(f"[answer] {GOOD}")
check("全过=reward 1.0 且终止", r == 1.0 and term and info["n_tests_passed"] == 3)

env4 = make_env()
obs, r, term, *_ = env4.step(f"[answer] {HALF}")
check("部分通过=reward 0（0/1 口径）", r == 0.0 and term and env4.grade_result.passed == 2)

env5 = make_env()
obs, r, term, *_ = env5.step(f"[answer] {SYNTAX}")
check("语法错误=0", r == 0.0 and term and "SyntaxError" in str(env5.grade_result.error))

env6 = make_env(grade_timeout_s=2)
obs, r, term, *_ = env6.step(f"[answer] {INFINITE}")
check("死循环=超时判 0", r == 0.0 and term and env6.grade_result.error == "timeout")

# rlimit 验证：内存炸弹（[0]*10**10 ≈ 80GB）应被 RLIMIT_AS=512MB 拦为 MemoryError
MEMBOMB = '''\
def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):
    x = [0] * (10 ** 10)
    return x
'''
env10 = make_env(grade_timeout_s=10)
obs, r, term, *_ = env10.step(f"[answer] {MEMBOMB}")
check("内存炸弹=MemoryError 判 0", r == 0.0 and term and "MemoryError" in str(env10.grade_result.error),
      f"err={env10.grade_result.error}")

env7 = make_env()
obs, r, term, *_ = env7.step(f"[answer] {FENCED}")
check("markdown 围栏正确剥离", r == 1.0 and term)
check("判分反馈不泄漏期望输出", "{'employees'" not in obs["feedback"])

print("== E. 轮数耗尽 ==")
env8 = make_env(max_steps=2)
env8.step("[search] tools")
obs, r, term, trunc, info = env8.step("[search] help")
check("耗尽未提交=truncated 且 reward 0", trunc and not term and r == 0.0
      and env8.task_reward == 0.0)

print("== F. 非法动作前缀 ==")
env9 = make_env()
obs, *_ = env9.step("hello world")
check("无前缀动作返回 Invalid 提示", "Invalid action format" in obs["feedback"])

print("== G. 沙箱化验证（2026-08-20；工具改造后更新为 execute 口径）==")
# G1: 主进程零 exec —— 环境对象不应再有 _gt_ns 命名空间
env10 = make_env()
check("主进程不再持有 gt 命名空间", not hasattr(env10, "_gt_ns"),
      "环境实例仍存在 _gt_ns 属性")
# G2: execute 沙箱超时路径（受控：把超时压到极小）
from colgym.env import grader as _g
r = _g.execute_code("print(1)", timeout_s=0.001)
check("execute 沙箱超时收敛为 error", r.get("error") == "timeout", str(r))
# G3: execute 沙箱内存限制
r = _g.execute_code("x = [0] * (10**10)")
check("execute 沙箱内存炸弹收敛为 error(MemoryError)", "MemoryError" in r.get("error", ""), str(r)[:80])
# G4: 正常执行回归（沙箱路径）
env11 = make_env()
obs, *_ = env11.step("[search] print(6*7)")
check("沙箱化后执行正常返回 stdout", "42" in obs["feedback"], obs["feedback"])
# G5: reset 预计算沙箱化回归（answer 全过路径）
env12 = make_env()
obs, r, term, *_ = env12.step(f"[answer] {GT}")
check("沙箱预计算后 answer 判分正常", r == 1.0 and term and env12.grade_result.passed == 3)

n_fail = sum(1 for _, ok in PASSED if not ok)
print(f"\n===== {len(PASSED) - n_fail}/{len(PASSED)} PASS =====")
sys.exit(1 if n_fail else 0)
