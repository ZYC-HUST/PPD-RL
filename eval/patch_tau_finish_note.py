#!/usr/bin/env python3
"""
IRA-RL 修复 / 改名脚本（v3）：TauGym parquet 数据里的 system prompt 补丁。

历史：
  v1（已废弃）：曾把 `finish` 写进 Action Space/Description，试图给模型一个"退出兜底"，
      但不符合期望（SFT 理想轨迹里 finish 从未被使用），已在 v2 撤销。
  v2：只在 Important Notes 里加一条"任何时候都必须通过 interact_with_env 工具调用"的
      约束，解决 Agent 在收尾时直接裸文本回复导致 rollout 失败的问题，完全不提 finish。
  v3（本版本，新增）：Phase 2 需求——把动作名 `action` 统一改名为 `interact`
      （与 TravelGym 术语保持一致；纯改名，不改变任何行为语义，`[interact]` 在
      TauGym 里依然是"直接对用户说话"）。涉及 system prompt 里 3 处文本：
        1. Action Space 列表：`search`, `action` or `answer` -> `search`, `interact` or `answer`
        2. Action Description：Action Description 段落里的 action 动作说明整段改名为 interact
        3. Important Notes（v2 新增那句）：conclude 用词从 action 改为 interact
      同步动作：`eval/eval.py` / `verl/tools/interact_tool.py` 的 choice 分支、
      `eval/schema/interact_tool_tau.yaml` / `.../interact_tool_config_tau.yaml` 的
      枚举、`gyms/TauGym/taugym/env/tau_env.py` 的动作解析全部已同步改名（另行改动，
      不在本脚本范围内）。

本脚本按 v1→v2→v3 顺序依次检测/撤销/打补丁，全程幂等、只影响
data/tau_multiturn/*.parquet，不涉及 TravelGym 等其他数据。

用法：
    conda activate userrl
    python eval/patch_tau_finish_note.py            # 就地改写（自动撤销v1、打上v2+v3）
    python eval/patch_tau_finish_note.py --dry-run  # 只检查，不写
"""
import argparse
import glob
import os
import sys

import pandas as pd

# ============================================================================
# v1 补丁的文本（若检测到，先原样撤销，回到 UserRL 原始文案）
# ============================================================================
V1_ACTION_SPACE = (
    "The action should be one of the following: `search`, `action`, `answer` or `finish`."
)
ORIG_ACTION_SPACE = (
    "The action should be one of the following: `search`, `action` or `answer`."
)

ORIG_ANSWER_DESC = (
    '  * `answer`: If you choose `answer`, you must provide an internal tool call '
    'in the `content` field, with the tool name and its arguments in JSON format '
    '(e.g. {"name": tool_name, "arguments": {"arg_1": "value_1", "arg_2": "value_2"}})'
)
V1_ANSWER_DESC = (
    ORIG_ANSWER_DESC + "\n"
    '  * `finish`: If you choose `finish`, you are ending the interaction immediately; '
    'the `content` field can be left empty. This is only a fallback for exceptional '
    'cases (e.g. you believe the request truly cannot be fulfilled). Normally you do '
    'NOT need to call `finish` at all \u2014 the interaction ends naturally once you '
    'communicate your conclusion to the user through `action` and the user confirms '
    'their request has been fulfilled.'
)

ORIG_THINK_NOTE = (
    "  * In each step of interaction, first write your thoughts and analysis between "
    "`<think>` and `</think>` to carefully decide your next step. Only after providing "
    "this reasoning should you call the `interact_with_env` tool to interact with the "
    "environment. Always present your reasoning before making the tool call."
)
V1_THINK_NOTE = (
    ORIG_THINK_NOTE + "\n"
    "  * You MUST call the `interact_with_env` tool at every single step, with no "
    "exception \u2014 this includes the moment you want to conclude the conversation, "
    "say goodbye, or summarize what you have done for the user. NEVER reply to the "
    "user directly in plain text outside of a tool call, even if you believe the task "
    "is already complete: a plain-text reply without a tool call is treated as an "
    "invalid step and will fail the whole episode. To properly conclude, send your "
    "final message via `action` (the interaction ends once the user confirms "
    "satisfaction), or call `finish` if you truly must stop early."
)

V1_MARKER = "You MUST call the `interact_with_env` tool at every single step"


def revert_v1(content: str) -> str:
    """把 v1 打过的补丁原样撤销，回到 UserRL 原始文案。"""
    if V1_ACTION_SPACE in content:
        content = content.replace(V1_ACTION_SPACE, ORIG_ACTION_SPACE)
    if V1_ANSWER_DESC in content:
        content = content.replace(V1_ANSWER_DESC, ORIG_ANSWER_DESC)
    if V1_THINK_NOTE in content:
        content = content.replace(V1_THINK_NOTE, ORIG_THINK_NOTE)
    return content


# ============================================================================
# v2 补丁：只在 Important Notes 里加一条"必须走工具调用"，完全不提 finish
# （此时文案里仍用 `action` 这个动作名，v3 再统一改名）
# ============================================================================
V2_THINK_NOTE = (
    ORIG_THINK_NOTE + "\n"
    "  * You MUST take every single step by calling the `interact_with_env` tool "
    "\u2014 with no exception, including the moment you want to conclude the "
    "conversation, say goodbye, or summarize what you have done for the user. "
    "NEVER reply to the user directly in plain text outside of a tool call, even "
    "if you believe the task is already complete: a plain-text reply without a "
    "tool call is treated as an invalid step and will fail the whole episode. "
    "To conclude, simply send your final message through the `action` choice as "
    "usual \u2014 the conversation ends naturally once the user confirms that "
    "their request has been fulfilled."
)

V2_MARKER = "You MUST take every single step by calling the `interact_with_env` tool"


def apply_v2(content: str) -> tuple[str, bool]:
    if V2_MARKER in content:
        return content, False
    if ORIG_THINK_NOTE in content:
        return content.replace(ORIG_THINK_NOTE, V2_THINK_NOTE), True
    return content, False


# ============================================================================
# v3 补丁：动作名 `action` -> `interact`（纯改名，不改行为语义）
# ============================================================================
V3_ACTION_SPACE = (
    "The action should be one of the following: `search`, `interact` or `answer`."
)

ORIG_ACTION_DESC = (
    "  * `action`: If you choose `action`, you will communicate directly with the "
    "user through the message you write in the `content` field. Ask clear and "
    "specific questions to gather the information needed to fulfill the user's "
    "request. Keep in mind that the user may not have all the necessary details, "
    "so you might need to both request additional user input and call internal "
    "tools step by step to reach the goal."
)
V3_INTERACT_DESC = (
    "  * `interact`: If you choose `interact`, you will communicate directly with "
    "the user through the message you write in the `content` field. Ask clear and "
    "specific questions to gather the information needed to fulfill the user's "
    "request. Keep in mind that the user may not have all the necessary details, "
    "so you might need to both request additional user input and call internal "
    "tools step by step to reach the goal."
)

V3_OLD_CONCLUDE_PHRASE = "through the `action` choice as usual"
V3_NEW_CONCLUDE_PHRASE = "through the `interact` choice as usual"

V3_MARKER = "`interact`: If you choose `interact`, you will communicate directly"


def apply_v3(content: str) -> tuple[str, bool]:
    if V3_MARKER in content:
        return content, False
    changed = False
    if ORIG_ACTION_SPACE in content:
        content = content.replace(ORIG_ACTION_SPACE, V3_ACTION_SPACE)
        changed = True
    if ORIG_ACTION_DESC in content:
        content = content.replace(ORIG_ACTION_DESC, V3_INTERACT_DESC)
        changed = True
    if V3_OLD_CONCLUDE_PHRASE in content:
        content = content.replace(V3_OLD_CONCLUDE_PHRASE, V3_NEW_CONCLUDE_PHRASE)
        changed = True
    return content, changed


def patch_system_text(content: str) -> tuple[str, bool]:
    changed = False
    # 1) 先撤销 v1（如果存在）
    reverted = revert_v1(content)
    if reverted != content:
        content = reverted
        changed = True
    # 2) 打 v2（幂等）
    content, c2 = apply_v2(content)
    changed = changed or c2
    # 3) 打 v3（幂等，改名）
    content, c3 = apply_v3(content)
    changed = changed or c3
    return content, changed


def patch_prompt_array(prompt_arr):
    changed = False
    new_list = []
    for msg in prompt_arr:
        m = dict(msg)
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            new_content, c = patch_system_text(m["content"])
            if c:
                m["content"] = new_content
                changed = True
        new_list.append(m)
    return new_list, changed


def process_file(path, dry_run=False):
    df = pd.read_parquet(path)
    if "prompt" not in df.columns:
        return f"[skip] {path}: no prompt column"
    n_changed = 0
    new_prompts = []
    for i in range(len(df)):
        arr = df.iloc[i]["prompt"]
        new_arr, changed = patch_prompt_array(list(arr))
        if changed:
            n_changed += 1
        new_prompts.append(new_arr)
    if n_changed == 0:
        return f"[ok/nochange] {path}: {len(df)} rows already up-to-date"
    if not dry_run:
        df["prompt"] = new_prompts
        df.to_parquet(path, index=False)
    verb = "would patch" if dry_run else "patched"
    return f"[{verb}] {path}: {n_changed}/{len(df)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    args = ap.parse_args()

    pattern = os.path.join(args.root, "data", "tau_multiturn", "*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        print("No parquet files found.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(files)} parquet files. dry_run={args.dry_run}")
    for f in files:
        print(process_file(f, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
