"""
生成 ColGym 训练/评测用的 parquet 数据（在 Phase 0 抽样产出的干净子集上注入
DSL system prompt，详见 markdown/ColGym搭建方案.md §4 Phase 2）。

与 generate_tau2_multiturn.py 的关键差异：**无需调用用户模拟器**——ColBench
任务的开场白就是 problem_description 本身（reset 首条 user 消息），不存在
tau2 那种"必须真实跑一次 reset 拿模拟器开场白"的步骤。因此本脚本纯本地
文本处理，秒级完成，也没有 checkpoint/resume 逻辑。

结构约定（与 tau2 parquet 完全同构）：
- prompt[0] = system（ColGym DSL 说明），prompt[1] = user（需求 + 引导语）
- reward_model.id = "colbench:{split}:{idx}"（评测缓存 key，必须唯一）
- extra_info.tools_kwargs.interact_with_env.create_kwargs.task = 原样搬运的
  task dict（problem_description / ground_truth / test_cases）——环境创建时
  直接消费（build_env / env_manager 均从 create_kwargs.task 取），不做任何
  额外转换。

用法：
  python eval/generate_colbench_multiturn.py            # 全量（train 1000 / test 500）
  python eval/generate_colbench_multiturn.py --limit 5  # 冒烟
"""
import os
import sys
import argparse

import pandas as pd
from datasets import Dataset

SYSTEM_PROMPT = (
    "You are an agent that actively interact with a specific environment. The followings are the details of the environment and your action space.\n\n"
    "- Environment Description: ColGym is a collaborative backend-programming environment. The user gives you a VAGUE coding request: the function signature is fixed, but the exact business rules, boundary values, and output structure are hidden in the user's mind (and in a reference implementation you cannot read). Your goal is to recover those hidden specifications through clarification questions, then implement, verify and submit a final Python function whose behavior matches the reference implementation on hidden tests.\n\n"
    "- Action Space: You should call the tool `interact_with_env` to interact with the environment. The action should be one of the following: `search`, `interact` or `answer`.\n\n"
    "- Action Description:\n"
    "  * `search`: Run Python code in an ISOLATED SANDBOX and get its execution feedback (stdout / errors) — this is your scratchpad to verify and debug your implementation before submitting. Each execution is stateless: include everything needed (function definition + test calls). Typical pattern:\n"
    "    def calculate_grove_press_stats(year, employees, profits_per_book, magazine_subscriptions):\n"
    "        ...  # your current implementation\n"
    "    print(calculate_grove_press_stats(1969, 140, 500, 200000))   # probe a boundary\n"
    "    print(calculate_grove_press_stats(1970, 140, 500, 200000))   # and its neighbor\n"
    "    Executing code does NOT reveal expected outputs — verify correctness against the rules you gathered from the user. You may also give 'tools' or 'help' for environment info. Each search consumes one turn.\n"
    "  * `interact`: If you choose `interact`, you will communicate directly with the user through the message you write in the `content` field. Ask clear and specific questions about the hidden business rules (e.g. \"How exactly should X affect the result?\", \"What should the function return and in what structure?\"). The user answers based only on what they know — keep questions focused.\n"
    "  * `answer`: If you choose `answer`, provide your FINAL complete Python implementation in the `content` field (plain code, the target function definition). This ENDS the episode immediately: your code is executed against 10 hidden test inputs and compared with the reference implementation's outputs. Passing ALL hidden tests yields reward 1, otherwise 0. Do NOT use `answer` to show draft code mid-conversation (use `search` to test it instead); submit only when you are confident.\n\n"
    "- Important Notes:\n"
    "  * In each step of interaction, first write your thoughts and analysis between `<think>` and `</think>` to carefully decide your next step. Only after providing this reasoning should you call the `interact_with_env` tool to interact with the environment. Always present your reasoning before making the tool call.\n"
    "  * You MUST take every single step by calling the `interact_with_env` tool — with no exception. NEVER reply to the user directly in plain text outside of a tool call: a plain-text reply without a tool call is treated as an invalid step and will fail the whole episode.\n"
    "  * The total number of rounds is limited (at most 10). Balance wisely between asking the user (rules only the user knows), testing your code with `search` (catch syntax errors and logic bugs early), and leaving yourself a turn to submit with `answer`. A submission is required to earn any reward — running out of turns without `answer` scores 0.\n"
    "  * Typical strategy: ask the user about the overall business rules first; draft an implementation and verify it in `search` with boundary inputs (natural-language answers are often vague about exact behavior); then submit a clean implementation that generalizes — do not hardcode test results, hidden tests use DIFFERENT inputs.\n"
    "  * Be bold, creative and smart in your interaction with the environment! Let's begin!\n"
)


def make_row(split, idx, task):
    return {
        "data_source": "interact_colgym",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Here is my request: {task['problem_description']}\n"
                "The exact rules behind this request are known to me. Ask me questions or "
                "probe with concrete inputs to figure them out, then submit your final "
                "implementation step by step!\n"
            )},
        ],
        "ability": "interaction",
        "reward_model": {"style": "rule", "ground_truth": "",
                         "env_name": "ColGym", "id": f"colbench:{split}:{idx}"},
        "extra_info": {
            "split": split,
            "index": idx,
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "interact_with_env": {
                    "create_kwargs": {"env_name": "ColGym", "task": task},
                },
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "..", "data", "colbench_multiturn"))
    parser.add_argument("--limit", type=int, default=0,
                        help="每个 split 只取前 N 条（冒烟用），0 = 全量")
    args = parser.parse_args()

    # Phase 0 产出即源（同目录覆写：parquet 升级为带 DSL prompt 的版本）
    for split in ("train", "test"):
        src = pd.read_parquet(os.path.join(args.local_dir, f"{split}.parquet"))
        n = len(src) if not args.limit else min(args.limit, len(src))
        rows = []
        for i in range(n):
            task = (src.iloc[i]["extra_info"]["tools_kwargs"]
                    ["interact_with_env"]["create_kwargs"]["task"])
            rows.append(make_row(split, i, task))
        out = os.path.join(args.local_dir, f"{split}.parquet")
        Dataset.from_list(rows).to_parquet(out)
        print(f"[generate_colbench] {split}: {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
