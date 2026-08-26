"""ColGym 判分器：differential testing（Agent 代码 vs ground_truth）。

设计要点（见 markdown/ColGym搭建方案.md §2.5）：

- **期望输出预计算**：ground_truth 是可信代码，reset 时在环境进程内直接 exec
  并对 10 个测试输入求值，缓存输出的 repr 字符串（repr 比对规避一切 JSON
  序列化问题：set/自定义对象/浮点格式）。
- **Agent 代码严格沙箱**：判分时模型代码在独立 subprocess 中执行（内联判分
  脚本 + stdin 传参），整体超时后 kill——死循环/危险代码不会伤到训练进程，
  也规避了 CUDA 进程 fork 风险。
- **0/1 奖励**：10 个测试输出 repr 与期望全部一致 = reward_full_pass(1.0)，
  否则 0（语法错误/超时/崩溃 = 0）。评测可另行读取 passed/total 报连续 Pass。
"""
import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# 子进程判分脚本：stdin 读 JSON {code, func_name, tests}，stdout 写
# {results: ["<repr>" | "ERROR: <why>"] }。任何顶层异常都被捕获为整体错误。
# 沙箱三层（对齐方案文档 §5：子进程 + 超时 + rlimit）：
#   1. 独立子进程（模型代码不进环境主进程，规避 CUDA fork 风险）
#   2. 外部 subprocess timeout 整体 kill（防死循环）
#   3. 进程内 rlimit（防资源滥用）：
#      - RLIMIT_AS=512MB：内存炸弹（如 [0]*10**10）转为 MemoryError 判 0，
#        不会吃光宿主内存；
#      - RLIMIT_CPU=8s：CPU 时间熔断（与外部 10s 超时双保险，防 busy-loop
#        在 kill 前拖垮整机调度）。
#      注意不设 RLIMIT_NPROC：它限制的是整个 uid 的进程总数，训练集群上
#      同 uid 下有大量 ray/sglang 进程，低阈值会误伤正常 fork。
_CHILD_SCRIPT = r'''
import json, sys, io, contextlib, resource

# 沙箱资源限制（rlimit）：与外部超时构成双保险
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))

def main():
    payload = json.load(sys.stdin)
    code = payload["code"]
    func_name = payload["func_name"]
    tests = payload["tests"]
    results = []
    try:
        ns = {}
        exec(code, ns)
        func = ns.get(func_name)
        if func is None:
            print(json.dumps({"results": ["ERROR: function '%s' not defined" % func_name] * len(tests)}))
            return
    except Exception as e:
        print(json.dumps({"results": ["ERROR: %s: %s" % (type(e).__name__, e)] * len(tests)}))
        return
    for t in tests:
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                out = eval(t, dict(ns))
            results.append(repr(out))
        except Exception as e:
            results.append("ERROR: %s: %s" % (type(e).__name__, e))
    print(json.dumps({"results": results}))

main()
'''

# ---------------------------------------------------------------------------
# 通用沙箱执行基础设施（2026-08-20：ground_truth 执行全面沙箱化）
# ---------------------------------------------------------------------------

# 预计算脚本：沙箱内 exec ground_truth + 逐测试 eval，返回期望 repr 列表
_SANDBOX_PRECOMPUTE = r'''
import json, sys, resource
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))

payload = json.load(sys.stdin)
ns = {}
exec(payload["gt_source"], ns)
out = []
for t in payload["tests"]:
    try:
        out.append(repr(eval(t, dict(ns))))
    except Exception as e:
        out.append("__UNGRADEABLE__:%s" % type(e).__name__)
print(json.dumps({"expected": out}))
'''

# 探测脚本已删除（2026-08-20 工具改造：oracle 探测 → 独立代码沙箱，
# 导师决策彻底删除 oracle 路径）。`_run_sandbox` 通用基础设施保留。

# 执行脚本：[search] 代码沙箱——exec Agent 提交的代码，捕获 stdout/异常
_SANDBOX_EXECUTE = r'''
import json, sys, io, traceback, contextlib, resource
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))

payload = json.load(sys.stdin)
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(payload["code"], {})
    print(json.dumps({"stdout": buf.getvalue()}))
except Exception:
    tb = traceback.format_exc().splitlines()
    print(json.dumps({"error": "\n".join(tb[-6:]), "stdout": buf.getvalue()}))
'''


def _run_sandbox(script: str, payload: dict, timeout_s: float = 10.0) -> dict:
    """一次性子进程执行任意沙箱脚本（每次全新进程：干净状态、用完即弃）。

    返回脚本的 JSON 输出 dict；超时/崩溃/解析失败统一收敛为 {"error": ...}。
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(payload),
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    try:
        return json.loads(proc.stdout)
    except Exception:
        return {"error": f"sandbox_failure:{(proc.stderr or '')[-200:]}"}


@dataclass
class GradeResult:
    passed: int = 0
    total: int = 0
    reward: float = 0.0            # 0/1（全过=1）
    error: Optional[str] = None    # 整体失败原因（语法错误/超时/未定义函数）
    per_test: List[str] = field(default_factory=list)  # "PASS"/"FAIL"/error 标记

    @property
    def pass_ratio(self) -> float:
        return self.passed / self.total if self.total else 0.0


def first_func_name(source: str) -> Optional[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node.name
    return None


def precompute_expected(ground_truth_source: str, test_exprs: List[str],
                        timeout_s: float = 10.0):
    """在独立子进程沙箱中预计算 10 个测试的期望输出 repr。

    2026-08-20 沙箱化改造：ground_truth 的执行**全部移出主进程**（含 reset
    预计算与 [search] 探测），主进程只持有字符串——即使数据代码有意外的
    全局副作用/病态性能，也被一次性子进程 + rlimit + 超时兜住。

    返回 (func_name, expected_reprs, error)；Phase 0 质检已保证全过，
    此处仍做运行时防御（异常时该测试期望记为不可判）。
    """
    func_name = first_func_name(ground_truth_source)  # 纯静态解析，不执行
    out = _run_sandbox(
        _SANDBOX_PRECOMPUTE,
        {"gt_source": ground_truth_source, "tests": test_exprs},
        timeout_s=timeout_s,
    )
    if out.get("error"):
        # 沙箱整体失败（超时/崩溃）：全部记为不可判，answer 判分时 SKIP
        return func_name, [f"__UNGRADEABLE__:{out['error']}"] * len(test_exprs), out["error"]
    expected = out.get("expected") or []
    expected = [e if isinstance(e, str) else f"__UNGRADEABLE__:{e}" for e in expected]
    # eval 异常在子进程内已标记 __UNGRADEABLE__ 前缀，保持原样
    return func_name, expected, None


def execute_code(code: str, timeout_s: float = 10.0, max_stdout_chars: int = 4000):
    """[search] 代码沙箱（2026-08-20 工具改造）：真实执行 Agent 提交的
    Python 代码，返回执行反馈（stdout / 异常 traceback 尾部 / 超时提示）。

    无状态单次执行：每次全新子进程，不跨轮保留任何定义（模型需自包含提交）。
    代码本身已在主进程剥过 markdown 围栏；这里只负责沙箱执行与结果封装。

    返回 dict：{"stdout": str} 或 {"error": str, "stdout": str}（error 时
    stdout 是异常抛出前已打印的部分）；超时/崩溃统一 {"error": "timeout"} /
    {"error": "sandbox_failure:..."}。
    """
    out = _run_sandbox(_SANDBOX_EXECUTE, {"code": code}, timeout_s=timeout_s)
    # 输出截断（防刷屏，口径对齐 eval.py 的 failure 截断）
    if isinstance(out.get("stdout"), str) and len(out["stdout"]) > max_stdout_chars:
        out["stdout"] = out["stdout"][:max_stdout_chars] + "\n... (output truncated)"
    return out


def grade_submission(
    agent_code: str,
    func_name: str,
    test_exprs: List[str],
    expected_reprs: List[str],
    timeout_s: float = 10.0,
    full_pass_reward: float = 1.0,
) -> GradeResult:
    """沙箱执行 Agent 代码并与期望输出比对。"""
    total = len(test_exprs)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_SCRIPT],
            input=json.dumps({"code": agent_code, "func_name": func_name,
                              "tests": test_exprs}),
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return GradeResult(0, total, 0.0, error="timeout",
                           per_test=["TIMEOUT"] * total)
    try:
        results = json.loads(proc.stdout)["results"]
    except Exception:
        err = (proc.stderr or proc.stdout or "")[-300:]
        return GradeResult(0, total, 0.0, error=f"grader_failure:{err}",
                           per_test=["GRADER_FAIL"] * total)

    # 整体性错误（exec 失败/函数未定义）在子进程里被展开为逐测试 ERROR——
    # 若全部相同则提取为整体 error，便于 info 追溯（不影响 0/1 判定）
    overall_error = None
    if results and all(r.startswith("ERROR:") for r in results):
        overall_error = results[0]

    per_test, passed = [], 0
    for got, want in zip(results, expected_reprs):
        if want.startswith("__UNGRADEABLE__"):
            per_test.append("SKIP")  # 期望本身不可计算（理论上不会出现，质检已挡）
        elif got == want:
            per_test.append("PASS"); passed += 1
        else:
            per_test.append("FAIL")
    reward = full_pass_reward if (passed == total and total > 0) else 0.0
    return GradeResult(passed, total, reward, error=overall_error, per_test=per_test)


def strip_code_fences(code: str) -> str:
    """剥掉模型可能包裹的 markdown 围栏（```python ... ```）。"""
    s = code.strip()
    if s.startswith("```"):
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1:]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()
