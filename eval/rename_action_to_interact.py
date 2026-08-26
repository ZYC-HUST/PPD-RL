#!/usr/bin/env python3
"""一次性脚本：把 Agent system prompt 中作为【动作名】的 `action` 重命名为 `interact`。
只改动作名，不改行为，也不改 "Action Space"/"Action Description"/"take action" 等通用词义处
（这些会单独用通顺的措辞处理）。幂等。

处理的精确替换（作为动作名的 action）：
- action space 列表句： `search`, `action`, `answer` ...->  `search`, `interact`, `answer` ...
- action 动作定义：     * `action`: If you choose `action`, ...  ->  * `interact`: If you choose `interact`, ...
- 措辞 "take action"（指该动作）-> "interact with the user"
用法：
    conda activate userrl
    python eval/rename_action_to_interact.py [--dry-run] [--all-tiers]
"""
import argparse
import glob
import os
import sys

import pandas as pd

# 精确替换对（顺序敏感：先长后短，避免部分替换）
REPLACEMENTS = [
    # action space 列表句（含 memory 版/ 原始版）
    ("The action should be one of the following: `search`, `action`, `answer` or `memory`.",
     "The action should be one of the following: `search`, `interact`, `answer` or `memory`."),
    ("The action should be one of the following: `search`, `action` or `answer`.",
     "The action should be one of the following: `search`, `interact` or `answer`."),
    # action 动作定义句
    ("* `action`: If you choose `action`, you will communicate directly with the user",
     "* `interact`: If you choose `interact`, you will communicate directly with the user"),
    # "take action" 指代该动作的措辞（通顺化）
    ("the number of rounds that you search, take action, or provide answer",
     "the number of rounds that you search, interact, or provide answer"),
    ("then take action to actively uncover the user's preferences",
     "then interact to actively uncover the user's preferences"),
]

MARKER_DONE = "* `interact`: If you choose `interact`"


def patch_content(content):
    if MARKER_DONE in content:
        return content, False
    orig = content
    for a, b in REPLACEMENTS:
        content = content.replace(a, b)
    return content, (content != orig)


def process_file(path, dry_run=False):
    df = pd.read_parquet(path)
    n = 0
    new_prompts = []
    for i in range(len(df)):
        prompt = list(df.iloc[i]["prompt"])
        changed_any = False
        np_ = []
        for msg in prompt:
            m = dict(msg)
            if m.get("role") == "system" and isinstance(m.get("content"), str):
                m["content"], ch = patch_content(m["content"])
                changed_any = changed_any or ch
            np_.append(m)
        if changed_any:
            n += 1
        new_prompts.append(np_)
    if not dry_run and n > 0:
        df["prompt"] = new_prompts
        df.to_parquet(path, index=False)
    return f"[{'would patch' if dry_run else 'patched'}] {path}: {n}/{len(df)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all-tiers", action="store_true", help="同时处理各难度 tier")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    args = ap.parse_args()
    patterns = [os.path.join(args.root, "data", "travelgym_full", "*.parquet")]
    if args.all_tiers:
        patterns.append(os.path.join(args.root, "data", "travel*_multiturn_onechoice", "*.parquet"))
    files = []
    for p in patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        print("No parquet files found.", file=sys.stderr); sys.exit(1)
    print(f"Found {len(files)} parquet files. dry_run={args.dry_run}")
    for f in files:
        print(process_file(f, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
