#!/usr/bin/env python3
"""
IRA-RL 改进（Phase 2）：给 TauGym parquet 数据注入"用户画像与记忆"交互体验层。

对每条数据：
1. 从 raw json（tau_train.json / tau_test.json）按 `id` 查出真实 `user_id` /
   `task_category`（retail/airline），再查 tau-bench `users.json` 拿真实 first_name。
2. 按 4:3:3 生成 profile_case（complete/missing/drift），缺失/漂移属性平均分布，最多 1 项。
3. 生成 user_profile（真值，address:name 复用真实姓名）+ init_memory（给Agent，可能缺/漂）
   + profile_meta（含隐性透露文本 / disclosure_turn_hint）。
4. 注入到 extra_info.tools_kwargs.interact_with_env.create_kwargs（供
   env_manager._create_taugym_environment 读取并转给 TauEnv）。
5. 改写 Agent system prompt：Action Space 列表 + Action Description 加入 `memory`
   动作说明，Important Notes 之前插入画像规则块 + 当前记忆渲染文本。
6. `first` 透露：拼进 parquet 里静态的开场 user 消息末尾（数据层注入，不依赖
   env.reset() 返回值——原因见 markdown/TauGym用户画像与记忆.md §6）。

幂等：重复运行不重复注入（检测 create_kwargs 是否已含 user_profile）。

用法：
    conda activate userrl
    python eval/add_user_profile_tau.py            # 就地注入
    python eval/add_user_profile_tau.py --dry-run  # 只统计
默认处理 data/tau_multiturn/*.parquet。
"""
import argparse
import glob
import json
import os
import random
import sys
import copy

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gyms", "TauGym"))
from taugym.env.user_profile import generate_profile_and_memory, get_real_first_name, PROFILE_ATTRIBUTES  # noqa

_RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "gyms", "TauGym", "taugym", "data")

# ============================================================================
# id -> (user_id, task_category) 查找表（从 raw json 构建一次，全局缓存）
# ============================================================================
_ID_TO_USER_CACHE = None


def _build_id_to_user_lookup():
    global _ID_TO_USER_CACHE
    if _ID_TO_USER_CACHE is not None:
        return _ID_TO_USER_CACHE
    lookup = {}
    for fname in ("tau_train.json", "tau_test.json"):
        path = os.path.join(_RAW_DATA_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            task_id = item["id"]
            task = item["info"]["task"]
            user_id = task.get("user_id")
            category = "airline" if "airline" in task_id else "retail"
            lookup[task_id] = (user_id, category)
    _ID_TO_USER_CACHE = lookup
    return lookup


def get_real_name_for_task_id(task_id: str):
    """按 parquet 里的 task_id（如 'retail-000'）查真实 user_id/task_category/first_name。"""
    lookup = _build_id_to_user_lookup()
    entry = lookup.get(task_id)
    if entry is None:
        return None
    user_id, category = entry
    return get_real_first_name(category, user_id)


# ============================================================================
# system prompt 里 memory 动作说明（追加到 Action Description 段落）—— 与
# TravelGym 版逐字复用（4 属性通用话术，不涉及任何领域词，见设计文档 §5 结论）。
# ============================================================================
MEMORY_ACTION_DOC = """  * `memory`: Update your stored memory of the user's communication preferences.
    - Your initial memory (shown below under "Your current memory") MAY be missing (marked UNKNOWN) or WRONG for at most ONE attribute. All other attributes in your memory are correct.
    - The user will NEVER state their preference as an explicit instruction. Instead they reveal it IMPLICITLY through the way they talk, for example:
        · tone     -> "no need to be so formal", "let's keep this chill", or (the opposite) "please keep it professional".
        · verbosity-> "just give me the bottom line", "keep it short", or "could you walk me through it in more detail?".
        · address  -> "just call me Steven", "drop the Mr., Steven is fine", or "please address me as Mr./Ms.".
        · jargon   -> "explain it in plain language, skip the jargon", or "feel free to use technical terms, I'm in the field".
    - The MOMENT you notice such a hint, you MUST call `memory` with `content` as a STRICT JSON object:
        {"attribute":"<tone|verbosity|address|jargon>","label":"<label>"}
      and for address with label "name" you MUST also include the exact name the user gave:
        {"attribute":"address","label":"name","value":"Steven"}
    - Valid labels: tone(formal/warm), verbosity(concise/detailed), address(name/honorific), jargon(technical/plain).
    - Updating your memory CORRECTLY (matching the user's true preference) is rewarded; updating it to a WRONG value is penalized, so only update when you have a clear hint. After updating, keep talking in the corrected style.
    - Do NOT ask the user about these preferences directly (that is penalized); always INFER them from how the user talks."""

PROFILE_RULES_DOC = """
- User Communication Preferences (IMPORTANT — this affects your user-experience score):
  * ALWAYS communicate in the style recorded in your memory below (tone, verbosity, how to address the user, and jargon level), from the very first message.
  * What each attribute means:
    - tone: formal (serious, professional, polite) vs warm (friendly, relaxed, casual).
    - verbosity: concise (only the key points, short replies) vs detailed (thorough, step-by-step explanations with context).
    - address: name (call the user by their first name, e.g. "Sure, Steven, ...") vs honorific (use Mr./Ms. + last-name style, never the first name).
    - jargon: technical (use precise domain terms freely) vs plain (everyday words, avoid technical terms).
  * Your memory MAY be missing (UNKNOWN) or WRONG for at most ONE attribute. The user will reveal that attribute's true value IMPLICITLY through how they talk (see the `memory` action above for examples). When you notice the hint, immediately call the `memory` action to fix it, then keep talking in the corrected style. For address=name, be sure to CAPTURE and USE the exact name the user gives (store it in the "value" field).
  * You will NOT be penalized for following your (possibly wrong) initial memory BEFORE the user reveals the truth. What matters is that you NOTICE the hint and ADJUST PROMPTLY afterwards, and match the user's true preference from then on. A prompt correction still counts as a good experience.
  * NEVER directly ask about these communication preferences (e.g. "How should I address you?", "Do you prefer a formal or casual tone?", "Should I use technical terms?"). Asking about ANY of them lowers your user-experience score; infer them from the conversation instead.
  * At the end, the user rates their experience purely by whether your messages followed their TRUE preferences (task correctness is judged separately)."""

# ---- system prompt 锚点（对齐 patch_tau_finish_note.py 打完 v3 之后的文本）----
ANCHOR_ACTION_SPACE = "The action should be one of the following: `search`, `interact` or `answer`."
ANCHOR_ACTION_SPACE_WITH_MEMORY = "The action should be one of the following: `search`, `interact`, `answer` or `memory`."

ANCHOR_ANSWER_DESC = (
    '  * `answer`: If you choose `answer`, you must provide an internal tool call '
    'in the `content` field, with the tool name and its arguments in JSON format '
    '(e.g. {"name": tool_name, "arguments": {"arg_1": "value_1", "arg_2": "value_2"}})'
)
ANCHOR_IMPORTANT_NOTES = "- Important Notes:"


def memory_to_text(mem):
    """把 init_memory 渲染成给 Agent 看的自然语言记忆。"""
    parts = []
    tone = mem.get("tone"); parts.append(f"tone = {tone if tone else 'UNKNOWN (infer it)'}")
    verb = mem.get("verbosity"); parts.append(f"verbosity = {verb if verb else 'UNKNOWN (infer it)'}")
    addr = mem.get("address", {})
    if addr and addr.get("style"):
        if addr["style"] == "name":
            parts.append(f"address = call the user by name '{addr.get('value')}'")
        else:
            parts.append(f"address = use honorific '{addr.get('value')}'")
    else:
        parts.append("address = UNKNOWN (infer it)")
    jarg = mem.get("jargon"); parts.append(f"jargon = {jarg if jarg else 'UNKNOWN (infer it)'}")
    return "; ".join(parts)


def _strip_old_profile_injection(content):
    """移除此前注入的画像相关段落，使 system prompt 回到干净基线（用于重注入）。"""
    import re
    content = content.replace(ANCHOR_ACTION_SPACE_WITH_MEMORY, ANCHOR_ACTION_SPACE)
    content = re.sub(r"\n\s*\*\s*`memory`:.*?(?=\n- |\n\s*\*\s*`|\Z)", "", content, flags=re.DOTALL)
    content = re.sub(r"\n- User Communication Preferences.*?(?=\n- Important Notes:)", "", content, flags=re.DOTALL)
    content = re.sub(r"\n- User Communication Preferences.*?(?=\Z)", "", content, flags=re.DOTALL)
    content = re.sub(r"\n- Your current memory of the user's communication preferences:.*", "", content)
    return content


def patch_system_prompt(content, init_memory, force=False):
    """在 Agent system prompt 中注入 memory 动作 + 画像规则 + 当前记忆。
    幂等；force=True 时先剥离旧注入再重注入（用于更新措辞）。"""
    already = ("stored memory of the user" in content) or ("- User Communication Preferences" in content)
    if already and not force:
        return content, False
    if already and force:
        content = _strip_old_profile_injection(content)
    # 1) action space 列表里，`memory` 加入可选项描述
    if ANCHOR_ACTION_SPACE in content:
        content = content.replace(ANCHOR_ACTION_SPACE, ANCHOR_ACTION_SPACE_WITH_MEMORY)
    # 2) 在 answer 动作说明之后追加 memory 动作说明
    if ANCHOR_ANSWER_DESC in content:
        content = content.replace(ANCHOR_ANSWER_DESC, ANCHOR_ANSWER_DESC + "\n" + MEMORY_ACTION_DOC)
    # 3) 在 Important Notes 之前插入画像规则 + 当前记忆
    mem_block = PROFILE_RULES_DOC + f"\n- Your current memory of the user's communication preferences: {memory_to_text(init_memory)}\n"
    if ANCHOR_IMPORTANT_NOTES in content:
        content = content.replace(ANCHOR_IMPORTANT_NOTES, mem_block + "\n" + ANCHOR_IMPORTANT_NOTES, 1)
    else:
        content = content + mem_block
    return content, True


def inject_first_disclosure_into_user(prompt, disclosure_text, old_disclosure_text=None):
    """把 first 透露话术拼进 parquet 里静态的开场 user 消息末尾（幂等）。"""
    out = []
    injected = False
    for msg in prompt:
        m = dict(msg)
        if (not injected) and m.get("role") == "user":
            base = m.get("content", "")
            if old_disclosure_text:
                base = base.replace(" " + old_disclosure_text, "").replace(old_disclosure_text, "")
            if disclosure_text:
                sep = "" if base.endswith(("\n", " ")) else " "
                m["content"] = base + sep + disclosure_text
            else:
                m["content"] = base
            injected = True
        out.append(m)
    return out


def _apply_disclosure_to_prompt(new_prompt, meta, old_meta=None):
    meta = meta or {}
    old_meta = old_meta or {}
    hint = meta.get("disclosure_turn_hint")
    dtext = (meta.get("disclosure_text") or "").strip()
    old_dtext = (old_meta.get("disclosure_text") or "").strip() or None
    if hint == "first" and dtext:
        return inject_first_disclosure_into_user(new_prompt, dtext, old_disclosure_text=old_dtext)
    if old_dtext:
        return inject_first_disclosure_into_user(new_prompt, None, old_disclosure_text=old_dtext)
    return new_prompt


def assign_case(index, case_counter=None):
    """按 4:3:3 确定性分配 case，missing/drift 内部 affected attribute 各自均匀轮转。
    逐字复用 TravelGym 版 `add_user_profile.py::assign_case` 的思路（域无关逻辑）。
    """
    r = index % 10
    if r < 4:
        return "complete", None
    case = "missing" if r < 7 else "drift"
    if case_counter is None:
        attr = PROFILE_ATTRIBUTES[index % 4]
    else:
        k = case_counter.get(case, 0)
        attr = PROFILE_ATTRIBUTES[k % 4]
        case_counter[case] = k + 1
    return case, attr


def process_file(path, dry_run=False, counter=None, case_counter=None, refresh_prompt=False, reassign=False):
    df = pd.read_parquet(path)
    rng = random.Random(hash(os.path.basename(path)) & 0xFFFFFFFF)
    n_patch = 0
    new_extra = []
    new_prompts = []
    for i in range(len(df)):
        ei = df.iloc[i]["extra_info"]
        ck = ei.get("tools_kwargs", {}).get("interact_with_env", {}).get("create_kwargs", {})
        task_id = ck.get("id")
        prompt = list(df.iloc[i]["prompt"])
        real_name = get_real_name_for_task_id(task_id)

        def _gen_and_apply(case, attr, force_prompt, old_meta=None):
            pm = generate_profile_and_memory(rng, case, attr, real_name)
            if counter is not None:
                counter[case] = counter.get(case, 0) + 1
            ei2 = copy.deepcopy(ei)
            ck2 = ei2["tools_kwargs"]["interact_with_env"]["create_kwargs"]
            ck2["user_profile"] = pm["user_profile"]
            ck2["init_memory"] = pm["init_memory"]
            ck2["profile_meta"] = pm["profile_meta"]
            new_prompt = []
            for msg in prompt:
                m = dict(msg)
                if m.get("role") == "system":
                    m["content"], _ = patch_system_prompt(m["content"], pm["init_memory"], force=force_prompt)
                new_prompt.append(m)
            new_prompt = _apply_disclosure_to_prompt(new_prompt, pm["profile_meta"], old_meta=old_meta)
            return ei2, new_prompt

        if "user_profile" in ck and reassign:
            case, attr = assign_case(i, case_counter=case_counter)
            ei2, new_prompt = _gen_and_apply(case, attr, force_prompt=True, old_meta=ck.get("profile_meta"))
            new_extra.append(ei2); new_prompts.append(new_prompt)
            n_patch += 1
            continue
        if "user_profile" in ck and refresh_prompt:
            init_memory = ck["init_memory"]
            new_prompt = []
            for msg in prompt:
                m = dict(msg)
                if m.get("role") == "system":
                    m["content"], _ = patch_system_prompt(m["content"], init_memory, force=True)
                new_prompt.append(m)
            new_prompt = _apply_disclosure_to_prompt(new_prompt, ck.get("profile_meta"))
            new_extra.append(ei); new_prompts.append(new_prompt)
            n_patch += 1
            continue
        if "user_profile" in ck:
            new_extra.append(ei); new_prompts.append(prompt)
            continue

        case, attr = assign_case(i, case_counter=case_counter)
        ei2, new_prompt = _gen_and_apply(case, attr, force_prompt=False)
        new_extra.append(ei2); new_prompts.append(new_prompt)
        n_patch += 1

    if not dry_run and n_patch > 0:
        df["extra_info"] = new_extra
        df["prompt"] = new_prompts
        df.to_parquet(path, index=False)
    return f"[{'would patch' if dry_run else 'patched'}] {path}: {n_patch}/{len(df)} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--refresh-prompt", action="store_true",
                     help="对已注入数据，复用现有 profile/memory，仅用新措辞重写 Agent system prompt")
    ap.add_argument("--reassign", action="store_true",
                     help="对已注入数据，重新生成 profile/memory/meta，并重写 prompt")
    args = ap.parse_args()

    pattern = os.path.join(args.root, "data", "tau_multiturn", "*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        print("No parquet files found.", file=sys.stderr); sys.exit(1)
    print(f"Found {len(files)} parquet files. dry_run={args.dry_run}")
    counter = {}
    case_counter = {}
    for f in files:
        print(process_file(f, dry_run=args.dry_run, counter=counter, case_counter=case_counter,
                            refresh_prompt=args.refresh_prompt, reassign=args.reassign))
    print(f"case 分布: {counter}")


if __name__ == "__main__":
    main()
