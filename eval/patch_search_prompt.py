#!/usr/bin/env python3
"""
IRA-RL 改进：把所有 TravelGym parquet 数据里的 system prompt 中
`search` 动作的说明，从"自然语言 query"改写为"结构化 JSON query"，
以配合规则化（无 LLM）Search 工具奖励（见 markdown/奖励和工具.md）。

-幂等：重复运行不会重复替换（检测到已是新版则跳过）。
- 覆盖：data/travel*_multiturn_onechoice/*.parquet 与 data/travelgym_full/*.parquet
用法：
    conda activate userrl
    python eval/patch_search_prompt.py            # 就地改写
    python eval/patch_search_prompt.py --dry-run  # 只检查，不写
"""
import argparse
import glob
import os
import sys

import pandas as pd

# 旧的 search 说明（自然语言 query）——用于定位替换
OLD_SEARCH_LINE = (
    "  * `search`: If you choose `search`, you must issue a clear and detailed query "
    "to the database in the `content` field. Specify the travel aspect you are searching "
    "for (e.g., hotel, flight, etc.) and provide well-supported arguments for your query. "
    "Only make one focused search attempt at a time."
)

# 新的 search 说明（结构化 JSON query）
NEW_SEARCH_LINE = (
    "  * `search`: If you choose `search`, you MUST provide the `content` as a single "
    "structured JSON object (a query to the database). The JSON MUST include an `aspect` "
    "field (one of: flight, hotel, restaurant, apartment, rental_car) plus the exact "
    "argument fields required by that aspect. Required fields per aspect: "
    "flight => {\"aspect\":\"flight\",\"origin\":..,\"destination\":..,\"date\":..}; "
    "restaurant => {\"aspect\":\"restaurant\",\"city\":..,\"date\":..}; "
    "hotel/rental_car/apartment => {\"aspect\":..,\"city\":..,\"date_start\":..,\"date_end\":..}. "
    "Fill the values based on the user's need. Make only one focused search attempt at a time. "
    "Example: {\"aspect\": \"flight\", \"origin\": \"Los Angeles\", "
    "\"destination\": \"New York City\", \"date\": \"December 10th\"}"
)

# 用于判断是否已是新版（幂等）
NEW_MARKER = "structured JSON object"


def patch_prompt_array(prompt_arr):
    """就地把 prompt 数组里system 消息的 search 说明替换为新版。
    返回 (new_arr, changed: bool)。"""
    changed = False
    new_list = []
    for msg in prompt_arr:
        m = dict(msg)  # 拷贝，避免改到只读视图
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            content = m["content"]
            if NEW_MARKER in content:
                pass  # 已是新版，幂等跳过
            elif OLD_SEARCH_LINE in content:
                m["content"] = content.replace(OLD_SEARCH_LINE, NEW_SEARCH_LINE)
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

    patterns = [
        os.path.join(args.root, "data", "travel*_multiturn_onechoice", "*.parquet"),
        os.path.join(args.root, "data", "travelgym_full", "*.parquet"),
    ]
    files = []
    for p in patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        print("No parquet files found.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(files)} parquet files. dry_run={args.dry_run}")
    for f in files:
        print(process_file(f, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
