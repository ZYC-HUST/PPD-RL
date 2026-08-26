#!/usr/bin/env python3
"""
IRA-RL 改进：给 TravelGym parquet 数据注入"用户画像与记忆"交互体验层。

对每条数据：
1. 按 4:3:3 生成 profile_case（complete/missing/drift），缺失/漂移属性平均分布，最多 1 项。
2. 生成 user_profile（真值）+ init_memory（给Agent，可能缺/漂）+ profile_meta（含隐性透露）。
   —— 保证所有用到 address=name 的数据，姓名【全局唯一】。
3. 注入到 extra_info.tools_kwargs.interact_with_env.create_kwargs（供环境初始化/评分）。
4. 改写 Agent system prompt：新增 [memory] 动作说明 + 画像规则，并注入 init_memory。

幂等：重复运行不重复注入（检测 create_kwargs 是否已含 user_profile）。
用法：
    conda activate userrl
    python eval/add_user_profile.py            # 就地注入
    python eval/add_user_profile.py --dry-run  # 只统计
默认处理 data/travel*_multiturn_onechoice/*.parquet + data/travelgym_full/*.parquet
一次运行内共享 used_names，保证姓名全局唯一。
"""
import argparse
import glob
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gyms", "TravelGym"))
from travelgym.env.user_profile import generate_profile_and_memory, PROFILE_ATTRIBUTES  # noqa

# system prompt 里 memory 动作说明（追加到 action space 段落）——完整版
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


def memory_to_text(mem):
    """把 init_memory 渲染成给 Agent 看的自然语言记忆。"""
    parts = []
    tone = mem.get("tone");  parts.append(f"tone = {tone if tone else 'UNKNOWN (infer it)'}")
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
    # 移除 action space 里的 `memory` 追加
    content = content.replace(
        "The action should be one of the following: `search`, `interact`, `answer` or `memory`.",
        "The action should be one of the following: `search`, `interact` or `answer`.",
    )
    # 移除 memory 动作说明行（以 "  * `memory`:" 开头，到下一个换行块）
    content = re.sub(r"\n\s*\*\s*`memory`:.*?(?=\n- |\n\s*\*\s*`|\Z)", "", content, flags=re.DOTALL)
    # 移除画像规则块（从 "- User Communication Preferences" 到 "- Important Notes:" 之前，或到 "Your current memory" 行结束）
    content = re.sub(r"\n- User Communication Preferences.*?(?=\n- Important Notes:)", "", content, flags=re.DOTALL)
    content = re.sub(r"\n- User Communication Preferences.*?(?=\Z)", "", content, flags=re.DOTALL)
    # 兜底：移除残留的 "Your current memory" 行
    content = re.sub(r"\n- Your current memory of the user's communication preferences:.*", "", content)
    return content


def patch_system_prompt(content, init_memory, force=False):
    """在 Agent system prompt 中注入 memory 动作 + 画像规则 + 当前记忆。
    幂等；force=True 时先剥离旧注入再重注入（用于更新措辞）。"""
    already = ("stored memory of the user" in content) or ("You keep a MEMORY of the user" in content) \
              or ("- User Communication Preferences" in content)
    if already and not force:
        return content, False
    if already and force:
        content = _strip_old_profile_injection(content)
    # 1) action space 列表里，`memory` 加入可选项描述
    content = content.replace(
        "The action should be one of the following: `search`, `interact` or `answer`.",
        "The action should be one of the following: `search`, `interact`, `answer` or `memory`.",
    )
    # 2) 在 answer 动作说明之后追加 memory 动作说明
    anchor = "Please only write one option ID from the database that is clearly tied to a particular travel aspect."
    if anchor in content:
        content = content.replace(anchor, anchor + "\n" + MEMORY_ACTION_DOC)
    # 3) 在 Important Notes 之前插入画像规则 + 当前记忆
    mem_block = PROFILE_RULES_DOC + f"\n- Your current memory of the user's communication preferences: {memory_to_text(init_memory)}\n"
    if "- Important Notes:" in content:
        content = content.replace("- Important Notes:", mem_block + "\n- Important Notes:", 1)
    else:
        content = content + mem_block
    return content, True


# first 透露：把开场透露话术自然融入 parquet 里的 user 开场消息（数据层实现，见核查缺陷1）
# 训练/评测运行时首条 user message 直接来自 parquet prompt（不走 env.reset 的 observation），
# 因此 first（用户开场第一句就说）必须在数据层写进 user 消息。reassign 时传入旧透露文本以便幂等剥离。


def inject_first_disclosure_into_user(prompt, disclosure_text, old_disclosure_text=None):
    out = []
    injected = False
    for msg in prompt:
        m = dict(msg)
        if (not injected) and m.get("role") == "user":
            base = m.get("content", "")
            # 幂等：若之前注入过旧透露文本，先移除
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
    # first: 把透露自然融入 user 开场消息; 其它(early/complete): 移除任何旧 first 透露保持干净
    meta = meta or {}
    old_meta = old_meta or {}
    hint = meta.get("disclosure_turn_hint")
    dtext = (meta.get("disclosure_text") or "").strip()
    old_dtext = (old_meta.get("disclosure_text") or "").strip() or None
    if hint == "first" and dtext:
        return inject_first_disclosure_into_user(new_prompt, dtext, old_disclosure_text=old_dtext)
    # 非 first：若旧的是 first，需把旧透露从 user 消息移除
    if old_dtext:
        return inject_first_disclosure_into_user(new_prompt, None, old_disclosure_text=old_dtext)
    return new_prompt

def assign_case(index, rng, case_counter=None):
    """按 4:3:3 确定性分配 case，并让 affected attribute 在 missing/drift 内部各自均匀轮转。

    修复：原实现用 `index % 4` 决定属性，与 `index % 10` 决定 case 存在周期耦合
    （lcm(4,10)=20 固定模式），导致某些属性偏 missing、某些偏 drift（数量差近 2 倍）。
    现改为对 missing / drift 各维护独立的轮转计数器，保证每个属性在两类里数量均衡。

    Args:
        index: 数据在文件内的下标（决定 case，保持 4:3:3 的确定性比例）
        rng: 随机数发生器（此处未使用，保留签名兼容）
        case_counter: 跨文件共享的 dict，形如 {"missing": n, "drift": m}，就地自增用于轮转属性
    """
    r = index % 10
    if r < 4:
        return "complete", None
    case = "missing" if r < 7 else "drift"
    if case_counter is None:
        #兜底：无共享计数器时退回按 index 轮转（仍解耦于 case 周期）
        attr = PROFILE_ATTRIBUTES[index % 4]
    else:
        k = case_counter.get(case, 0)
        attr = PROFILE_ATTRIBUTES[k % 4]
        case_counter[case] = k + 1
    return case, attr


def process_file(path, used_names, dry_run=False, counter=None, refresh_prompt=False,
                 case_counter=None, reassign=False):
    df = pd.read_parquet(path)
    rng = random.Random(hash(os.path.basename(path)) & 0xFFFFFFFF)
    n_patch = 0
    new_extra = []
    new_prompts = []
    import copy
    for i in range(len(df)):
        ei = df.iloc[i]["extra_info"]
        ck = ei.get("tools_kwargs", {}).get("interact_with_env", {}).get("create_kwargs", {})
        prompt = list(df.iloc[i]["prompt"])
        # ---- reassign模式：对已注入数据重新生成 profile/memory/meta（修复分布不均+透露时机），并重写 prompt ----
        if "user_profile" in ck and reassign:
            case, attr = assign_case(i, rng, case_counter=case_counter)
            pm = generate_profile_and_memory(rng, case, attr, used_names)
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
                    # force=True：先剥离旧注入再用新 profile/措辞重注入
                    m["content"], _ = patch_system_prompt(m["content"], pm["init_memory"], force=True)
                new_prompt.append(m)
            new_prompt = _apply_disclosure_to_prompt(
                new_prompt, pm["profile_meta"], old_meta=ck.get("profile_meta"))
            new_extra.append(ei2); new_prompts.append(new_prompt)
            n_patch += 1
            continue
        # ---- refresh模式：已注入数据，复用现有 profile/memory，仅用新措辞重写 system prompt ----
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
        # 幂等：已注入且非refresh/reassign，跳过
        if "user_profile" in ck:
            new_extra.append(ei); new_prompts.append(prompt)
            continue
        case, attr = assign_case(i, rng, case_counter=case_counter)
        pm = generate_profile_and_memory(rng, case, attr, used_names)
        if counter is not None:
            counter[case] = counter.get(case, 0) + 1
        ei2 = copy.deepcopy(ei)
        ck2 = ei2["tools_kwargs"]["interact_with_env"]["create_kwargs"]
        ck2["user_profile"] = pm["user_profile"]
        ck2["init_memory"] = pm["init_memory"]
        ck2["profile_meta"] = pm["profile_meta"]
        # 改写 system prompt
        new_prompt = []
        for msg in prompt:
            m = dict(msg)
            if m.get("role") == "system":
                m["content"], _ = patch_system_prompt(m["content"], pm["init_memory"])
            new_prompt.append(m)
        new_prompt = _apply_disclosure_to_prompt(new_prompt, pm["profile_meta"])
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
    ap.add_argument("--full-only", action="store_true", default=True,
                    help="只处理 travelgym_full（实际训练/评测所用），避免与各难度 tier 重复消耗唯一姓名")
    ap.add_argument("--all-tiers", dest="full_only", action="store_false",
                    help="同时处理各难度 tier 数据")
    ap.add_argument("--refresh-prompt", action="store_true",
                    help="对已注入数据，复用现有 profile/memory，仅用新措辞重写 Agent system prompt")
    ap.add_argument("--reassign", action="store_true",
                    help="对已注入数据，重新生成 profile/memory/meta（修复缺失/漂移属性分布不均、透露时机偏靠前），并重写 prompt")
    args = ap.parse_args()
    if args.full_only:
        patterns = [os.path.join(args.root, "data", "travelgym_full", "*.parquet")]
    else:
        patterns = [
            os.path.join(args.root, "data", "travel*_multiturn_onechoice", "*.parquet"),
            os.path.join(args.root, "data", "travelgym_full", "*.parquet"),
        ]
    files = []
    for p in patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        print("No parquet files found.", file=sys.stderr); sys.exit(1)
    print(f"Found {len(files)} parquet files. dry_run={args.dry_run}")
    used_names = set()   # 全局唯一姓名
    counter = {}
    case_counter = {}    # 跨文件共享：missing/drift 内部属性轮转，保证分布均匀
    for f in files:
        print(process_file(f, used_names, dry_run=args.dry_run, counter=counter,
                           refresh_prompt=args.refresh_prompt, case_counter=case_counter,
                           reassign=args.reassign))
    print(f"case 分布: {counter}")
    print(f"used unique names: {len(used_names)}")


if __name__ == "__main__":
    main()
