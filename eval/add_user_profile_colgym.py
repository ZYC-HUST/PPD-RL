#!/usr/bin/env python3
"""
ColGym Phase 5：用户画像与记忆数据注入（幂等，详见 markdown/ColGym用户画像
与记忆.md §4-#6）。

对 data/colbench_multiturn/{train,test}.parquet 逐行注入画像三元组：
- 4:3:3 生成 complete/missing/drift（affected_attribute 均匀分布，最多 1 项）
- ColGym 无用户实体：real_first_name=None（随机虚构名，方案 §3.1）
- system prompt 追加画像/记忆段落 + [memory] 动作说明
- first 披露拼进首条 user 消息（开场白尾部）
- seed 固定（默认 2026）保证可复现

结构对齐 add_user_profile_tau2.py，但比 tau2 版更简：无 registry 反查
（直接逐行处理 create_kwargs.task）。

用法：
    python eval/add_user_profile_colgym.py [--seed 2026]
        [--data-dir data/colbench_multiturn]
"""
import argparse
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "gyms", "ColGym"))
from colgym.env.user_profile import (  # noqa: E402
    PROFILE_ATTRIBUTES,
    generate_profile_and_memory,
)

PROFILE_BLOCK = """

## About the user you are serving

You have a stored MEMORY of this user's communication preferences (4 attributes:
tone / verbosity / address / jargon). The memory MAY be incomplete or wrong for at
most one attribute — pay attention to how the user talks to you: if they implicitly
reveal a preference (e.g. "just give me the bottom line", "you can call me {{name}}",
"could you use plain language?"), you should adjust your communication style
immediately and consistently for the rest of the conversation.

Your current memory of the user:
{memory_json}

You may update your memory at any time with the `memory` action:
  [memory] {{"attribute": "tone", "label": "warm"}}
  [memory] {{"attribute": "address", "label": "name", "value": "John"}}
(address needs a "value" when label is "name"; use the exact first name.)
IMPORTANT: Never ask the user directly about their communication preferences —
infer them from what they say."""

FIRST_DISCLOSURE_NOTE = ("{disclosure}")


def inject_row(row: dict, rng: random.Random) -> dict:
    extra = row["extra_info"]
    ck = extra["tools_kwargs"]["interact_with_env"]["create_kwargs"]
    # 幂等：已注入过则跳过（重新运行安全）
    if "user_profile" in ck:
        return row

    profile_case = rng.choices(
        ["complete", "missing", "drift"], weights=[4, 3, 3], k=1)[0]
    affected = rng.choice(PROFILE_ATTRIBUTES) if profile_case != "complete" else None
    bundle = generate_profile_and_memory(rng, profile_case, affected,
                                         real_first_name=None)
    profile, memory, meta = (bundle["user_profile"], bundle["init_memory"],
                             bundle["profile_meta"])

    ck["user_profile"] = profile
    ck["init_memory"] = memory
    ck["profile_meta"] = meta

    # system prompt 追加画像/记忆段落
    prompt = list(row["prompt"])
    for i, m in enumerate(prompt):
        if m.get("role") == "system":
            prompt[i] = {
                "role": "system",
                "content": m["content"] + PROFILE_BLOCK.format(
                    memory_json=json.dumps(memory, ensure_ascii=False)),
            }
            break

    # first 披露：拼进首条 user 消息（开场白尾部）
    if meta.get("disclosure_turn_hint") == "first" and meta.get("disclosure_text"):
        for i, m in enumerate(prompt):
            if m.get("role") == "user":
                prompt[i] = {
                    "role": "user",
                    "content": m["content"].rstrip() + " " +
                               FIRST_DISCLOSURE_NOTE.format(
                                   disclosure=meta["disclosure_text"]),
                }
                break

    row["prompt"] = prompt
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "data", "colbench_multiturn"))
    args = ap.parse_args()

    for split in ("train", "test"):
        path = os.path.join(args.data_dir, f"{split}.parquet")
        df = pd.read_parquet(path)
        rng = random.Random(args.seed)
        rows = [inject_row(df.iloc[i].to_dict(), rng) for i in range(len(df))]
        from collections import Counter
        cases = Counter(r["extra_info"]["tools_kwargs"]["interact_with_env"]
                        ["create_kwargs"]["profile_meta"]["profile_case"]
                        for r in rows)
        affected = Counter(
            (r["extra_info"]["tools_kwargs"]["interact_with_env"]
             ["create_kwargs"]["profile_meta"]["affected_attribute"] or "-")
            for r in rows)
        hints = Counter(
            str(r["extra_info"]["tools_kwargs"]["interact_with_env"]
                ["create_kwargs"]["profile_meta"]["disclosure_turn_hint"])
            for r in rows)
        pd.DataFrame(rows).to_parquet(path)
        print(f"[{split}] {len(rows)} rows -> {path}")
        print(f"  profile_case: {dict(cases)}")
        print(f"  affected: {dict(affected)}")
        print(f"  disclosure_hint: {dict(hints)}")


if __name__ == "__main__":
    main()
