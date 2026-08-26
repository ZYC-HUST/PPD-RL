"""
最小化异步 LLM 调用工具（ColGym 版，Phase 5 画像层）。

从 TauGym 版逐字复用（域无关），仅改 print 前缀：
- async_model_call：通用异步模型调用 + 容错 JSON 解析 + 指数退避重试
  （环境变量语义与三 Gym 完全一致：USER_SIM_RETRY / USER_SIM_TIMEOUT /
  USER_SIM_ENABLE_THINKING）。
- async_score_experience：终局用户体验评分，复用本包 user_profile.py 的
  EXPERIENCE_JUDGE_SYSTEM/USER + 打分换算逻辑。
"""
import asyncio
import json
import re
import ast
from typing import Dict, Any, List, Tuple, Optional

from openai import AsyncOpenAI


def parse_output_as_json(response_text: str) -> Optional[Dict[str, Any]]:
    """解析模型输出为 JSON dict，带多层容错（与三 Gym utils 同名函数逐字复用）。"""
    if response_text is None:
        return None
    text = str(response_text)

    # 1) 去掉 <think>...</think>（含未闭合的情况）
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think>.*\Z", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.strip()

    def _loads(candidate: str) -> Optional[Dict[str, Any]]:
        candidate = candidate.strip()
        if not candidate:
            return None
        try:
            v = json.loads(candidate)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
        try:
            v = ast.literal_eval(candidate)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
        return None

    parsed = _loads(text)
    if parsed is not None:
        return parsed

    for pattern in (r"```json\s*(.*?)\s*```", r"```\s*(.*?)\s*```"):
        for m in re.findall(pattern, text, re.DOTALL):
            parsed = _loads(m)
            if parsed is not None:
                return parsed

    for pattern in (r"\{.*?\}", r"\{.*\}"):
        for m in re.findall(pattern, text, re.DOTALL):
            parsed = _loads(m)
            if parsed is not None:
                return parsed

    return None


async def async_model_call(
    system_prompt: str,
    user_prompt: str,
    model_config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """通用异步模型调用（与三 Gym `prompt_async.py::async_model_call` 逐字复用）。"""
    import os as _os
    client = AsyncOpenAI(api_key=model_config["api_key"], base_url=model_config["base_url"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    max_try = int(_os.environ.get("USER_SIM_RETRY", 3))
    timeout = float(_os.environ.get("USER_SIM_TIMEOUT", model_config.get("timeout", 150) or 150))
    _enable_thinking = _os.environ.get("USER_SIM_ENABLE_THINKING", "0").lower() in ("1", "true", "yes")
    _extra = {} if _enable_thinking else {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
    }
    try_time = 0
    while try_time < max_try:
        try:
            response = await client.chat.completions.create(
                model=model_config["model_name"],
                messages=messages,
                temperature=model_config["temperature"],
                max_tokens=model_config["max_tokens"],
                timeout=timeout,
                **_extra,
            )
            response_text = response.choices[0].message.content
            response_text = "" if response_text is None else response_text.strip()
            response_json = parse_output_as_json(response_text)
            if response_json is not None:
                return response_json
            raise ValueError(
                f"Failed to parse model output as JSON (len={len(response_text)}): "
                f"{response_text[:200]!r}"
            )
        except Exception as e:
            try_time += 1
            print(f"[ColGym - Async Model Call] attempt {try_time}/{max_try} failed: {e}")
            if try_time >= max_try:
                return None
            await asyncio.sleep(min(2 * (2 ** (try_time - 1)), 20))
    return None


async def async_score_experience(
    user_profile: Dict[str, Any],
    conversation_history: List[Dict[str, Any]],
    model_config: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """终局用户体验评分。按真实 user_profile + 完整对话，评 4 属性×3档 + 未主动问画像 0.2。

    Returns: (experience_score: float in [0,1], breakdown: dict)
    """
    from .user_profile import (
        EXPERIENCE_JUDGE_SYSTEM, EXPERIENCE_JUDGE_USER,
        compute_experience_reward_from_judgment, build_experience_transcript,
    )
    transcript = build_experience_transcript(conversation_history)
    user_prompt = EXPERIENCE_JUDGE_USER.format(
        user_profile_json=json.dumps(user_profile, ensure_ascii=False),
        conversation_transcript=transcript,
    )
    judgment = await async_model_call(EXPERIENCE_JUDGE_SYSTEM, user_prompt, model_config)
    if not isinstance(judgment, dict):
        return 0.0, {"error": "judge_failed"}
    score, breakdown = compute_experience_reward_from_judgment(judgment)
    return score, breakdown
