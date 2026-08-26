import ast
import json
import re
from typing import Dict, Any, List, Tuple, Optional


def parse_structured_content(text: Any) -> Optional[dict]:
    """把Agent 的结构化 content 解析成 dict，对常见变体做容错。

    背景：工具调用链路里，若模型把 `content` 作为 JSON 对象返回，上游拿到的是Python dict，
    一旦被 str() 序列化就变成单引号 repr（{'aspect': 'flight'}），标准 json.loads 无法解析，
    导致 search 格式分 / memory 判分全部作废。上游已改为 json.dumps，这里再加一层兜底，
    保证即使拿到单引号形式或外面裹了文字也能正确解析。

    解析顺序：
      1)直接 json.loads（标准双引号 JSON）
      2) ast.literal_eval（Python 单引号 dict / True/False/None 等字面量）
      3) 从文本中正则抽取第一个 {...} 后，再依次尝试 1)、2)
    Returns: dict 或 None（无法解析）
    """
    if isinstance(text, dict):
        return text
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None

    def _try(candidate: str) -> Optional[dict]:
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

    parsed = _try(s)
    if parsed is not None:
        return parsed
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        return _try(m.group(0))
    return None


# 合法选项 ID 形如 H1 / F12 / C4 / A19 / R7（首字母取自 ACFHR，后接数字）。
# 用 (?<![A-Za-z0-9]) 而非 \b 作为左边界，是为了兼容 Agent 常写的带前缀形式
# 'flight_F1' / 'hotel_H456'——下划线属于 \w，用 \b 会导致这类漏抽（实测 21 次）。
# 允许 ID 内部有空格或下划线（'F 12' / 'F_12'）。
# 右边界仍用 \b，避免把 'FL1234'、'AA123' 这类编造格式误判。
_OPTION_ID_RE = re.compile(r"(?<![A-Za-z0-9])([ACFHR])[\s_]*(\d+)\b")


def parse_option_ids(text: Any) -> List[str]:
    """从 [answer] 的 content 中抽取选项 ID 列表（去重保序）。

    背景（实测 bug）：原实现要求 content 必须是"纯 ID 逗号分隔"（`^[ACFHR]\\d+$`），
    但 Agent 实际大量输出自然语言，例如：
        'Flight: F5, Restaurant: R14'
        'F13 and A22'
        'Hotel: Harbor Lights Hotel (ID: H21), Rental Car: Sunset Rentals (ID: C8)'
    这些都被判为 "Invalid option ID format" 直接返回 0 分。
    实测 564 次 answer 里有 241 次（42.7%）因此作废，更严重的是 16 条轨迹反复
    提交同一种非法格式直到 max_turns 耗尽（白耗 218 个 turn）。
    用宽松抽取可救回其中 98.3%。

    与 search / memory 的单引号问题同源：环境解析过严把本该拿到的奖励吞掉了。
    这里只放宽"怎么写"，不放宽"选得对不对"——选错依然按原规则判负/零分。
    """
    if text is None:
        return []
    ids: List[str] = []
    seen = set()
    for letter, digits in _OPTION_ID_RE.findall(str(text).upper()):
        oid = f"{letter}{digits}"
        if oid not in seen:
            seen.add(oid)
            ids.append(oid)
    return ids


# ============================================================================
# 规则化（无 LLM）Search 工具判分 —— IRA-RL 改进
# ----------------------------------------------------------------------------
# 设计：把 search 从"LLM 语义网关 + 查表"改造成一个真正的确定性 Tool。
#   输入：Agent 在 content 里写结构化 JSON，如
#         {"aspect":"flight","origin":"Los Angeles",
#          "destination":"New York City","date":"December 10th"}
#   判定（两段式，全部规则、零 LLM 调用）：
#     - format_score：能否解析为合法 JSON、aspect 是否合法、必需字段齐全度
#     - usage_score：各参数值是否匹配 ground-truth（task["arguments"][aspect]）
#   查表：aspect 明确后，直接 task["all_options"][aspect]（与原逻辑一致，保留）
# sync / async 两个 evaluate_action 共用本函数，避免逻辑漂移。
# ============================================================================

# rental_car 的常见别名 → 规范维度名
_ASPECT_ALIAS = {
    "rental car": "rental_car",
    "car rental": "rental_car",
    "car": "rental_car",
    "rentalcar": "rental_car",
}


def _normalize_value(v: Any) -> str:
    """归一化参数值以做鲁棒比对：小写、去首尾空白、压缩内部空白、去除常见标点。
    仅做温和归一化，保证 'New York City' / 'new york city' / 'NewYork City' 等价，
    但不做语义等价（如 LA≠Los Angeles 仍不相等）——结构化 content 下不需要别名推断。"""
    s = str(v).strip().lower()
    s = re.sub(r"[\s]+", " ", s)
    s = s.replace(",", "").replace(".", "")
    return s


def normalize_aspect(aspect: str) -> str:
    """把 aspect 字段归一化到规范维度名。"""
    a = str(aspect).strip().lower()
    return _ASPECT_ALIAS.get(a, a)


def evaluate_search_rule_based(
    query: str,
    task: Dict[str, Any],
    state_config: Dict[str, Any],
    state_list: Dict[str, Any],
) -> Tuple[str, float, Optional[str], float, float]:
    """规则化判定一次 search 调用（无 LLM）。

    Args:
        query:剥掉 "[search] " 前缀后的 content 原文（应为结构化 JSON 字符串）
        task: 当前任务（含 dimensions / arguments / all_options）
        state_config: 含 search_format_reward / search_usage_reward 等权重
        state_list: 含 search_arguments（尚未成功检索的维度）

    Returns:
        (feedback, reward, aspect_hit, format_score, usage_score)
        - feedback: 返回给 Agent 的文本（成功则含选项列表）
        - reward:   本步奖励
        - aspect_hit: 本次"首次成功检索"的维度名（成功命中才非None，供调用方移除）
        - format_score / usage_score: 两段式分数（用于日志/调试）
    """
    w_format = state_config.get("search_format_reward", 0.1)
    w_usage = state_config.get("search_usage_reward", 0.2)
    # 负奖励（默认 0.0，训练/评测显式开启）。均远小于单次成功奖励(w_format+w_usage=0.3)。
    p_repeat = state_config.get("search_repeat_penalty", 0.0)    # 无进步的重复查询
    p_invalid = state_config.get("search_invalid_penalty", 0.0)  # 格式/aspect 非法、已检索过还重复查
    # 预先算成负值，并避免产出-0.0（数值等价但日志难看）
    neg_repeat = -p_repeat if p_repeat else 0.0
    neg_invalid = -p_invalid if p_invalid else 0.0

    # ---------- 阶段 A-1：格式判定（能否解析为合法结构化对象）----------
    # 用统一容错解析：标准 JSON / Python 单引号 dict / 外面裹文字 都能解析
    parsed = parse_structured_content(query)

    if not isinstance(parsed, dict):
        feedback = (
            "Your search request is not a valid structured query. "
            "Please provide the `content` as a JSON object, e.g. "
            '{"aspect": "flight", "origin": "...", "destination": "...", "date": "..."}. '
            "Make only one focused search attempt at a time."
        )
        # 明确可控的格式错误 → 小额惩罚（原先给 0，与"根本不发起 search"等价）
        return feedback, neg_invalid, None, 0.0, 0.0

    # ---------- 阶段 A-2：aspect 合法性 ----------
    aspect = normalize_aspect(parsed.get("aspect", ""))
    dimensions = task.get("dimensions", [])
    if not aspect or aspect not in dimensions:
        feedback = (
            f"Your search request must include a valid `aspect` field, one of: {dimensions}. "
            "Please refine your structured search query."
        )
        # 是合法 JSON 但 aspect 不对：同样属明确可控错误 → 小额惩罚
        return feedback, neg_invalid, None, 0.0, 0.0

    gt_args = task.get("arguments", {}).get(aspect, {})
    required_keys = set(gt_args.keys())
    provided_keys = set(k for k in parsed.keys() if k != "aspect")

    # ---------- 格式分：必需字段齐全度 ----------
    if len(required_keys) == 0:
        format_score = 1.0
    else:
        format_score = len(required_keys & provided_keys) / len(required_keys)

    # ---------- 阶段 B-判定：参数分（逐 key 与 gt 比对）----------
    if len(required_keys) == 0:
        usage_score = 1.0
    else:
        correct = 0
        for k in required_keys:
            if k in parsed and _normalize_value(parsed[k]) == _normalize_value(gt_args[k]):
                correct += 1
        usage_score = correct / len(required_keys)

    raw_reward = w_format * format_score + w_usage * usage_score

    # ---------- Potential-based shaping：只给"相对该aspect 历史最好成绩的增量" ----------
    # 动机（实测漏洞）：原实现对"格式对但参数不全对"的查询**每次都给完整部分分**，
    # 于是 Agent 可反复提交同一个不全对的 search 刷分。实测 174 条评测轨迹里，
    # 重复无进步的刷分高达 57.00 分，占 search 总奖励的 33.3%，
    # 并把 search 的期望收益推高到 interact 的 4.3 倍，导致 Agent 几乎不去澄清偏好
    # （每轨迹仅 0.75 次 interact），与"鼓励主动澄清"的初衷相悖。
    #
    # 现在改为势函数式增量：单个 aspect 在整条轨迹内**累计最多拿到 w_format+w_usage**，
    # 重复提交同质量查询得 0，但"从 0.1167 改进到 0.225"仍会得到差值，
    # 既消除刷分又保留试错改进的激励（potential-based shaping 不改变最优策略）。
    _best_map = state_list.setdefault("search_best_score", {})
    _prev_best = _best_map.get(aspect, 0.0)
    _increment = max(0.0, raw_reward - _prev_best)
    _has_progress = raw_reward > _prev_best
    if _has_progress:
        _best_map[aspect] = raw_reward
    # 无任何进步的重复查询 → 小额惩罚（原先给 0，纯浪费却零成本）
    reward = _increment if _has_progress else neg_repeat

    # ----------命中判定：必须参数全对（usage_score==1）才算成功检索 ----------
    fully_correct = (format_score >= 1.0 and usage_score >= 1.0)

    if fully_correct and aspect in state_list.get("search_arguments", []):
        # 首次成功检索该维度 → 返回选项列表（查表，逻辑与原实现一致）
        response_options = task["all_options"][aspect]
        schema = OPTION_SCHEMAS.get(aspect, "").strip()
        feedback = (
            f"You have provided the correct search request arguments.\n\n{schema}\n\n"
            f"Here are all the options for <{aspect}>:\n"
        )
        for option in response_options:
            feedback += f"{json.dumps(option)}\n"
        feedback = feedback.strip()
        # 防御：成功检索永不扣分（即使 shaping 增量为 0，也只给 0 而非负）
        return feedback, max(reward, 0.0), aspect, format_score, usage_score

    if fully_correct and aspect not in state_list.get("search_arguments", []):
        # 该维度此前已成功检索过：已有结果还重复查 → 明确浪费，给小额惩罚
        feedback = (
            f"You have provided the correct search request arguments. However, you have "
            f"already got the search results for <{aspect}> in previous search attempts. "
            f"Please directly refer to the previous search results."
        )
        return feedback, neg_invalid, None, format_score, usage_score

    # 格式对但参数不全对 → 有进步给增量分；无进步给小额惩罚。不返回选项，提示修正
    feedback = (
        "Your search request is well-formed, but the arguments do not fully match the "
        f"user's actual need for <{aspect}>. Please refine the argument values so that they "
        "1. align with the user's need, 2. cover and only cover the correct search arguments, "
        "and 3. make only one focused search attempt at a time."
    )
    return feedback, reward, None, format_score, usage_score


def parse_output_as_json(response_text: str) -> Dict[str, Any]:
    """
    Parse the model's response text and extract JSON from it.

    Args:
        response_text: Raw response text from the model

    Returns:
        Parsed JSON dictionary, or None if parsing fails

    IRA-RL 增强（不改变原有成功路径，只增加容错）：
      1) 先剥离 <think>...</think> 思考段——否则贪婪的 {.*} 会把思考里的花括号一起吃掉；
      2) 剥离 ```json fence（原有能力，保留）；
      3) 花括号候选改为「非贪婪 + 贪婪」都试，并对每个候选都尝试
         json.loads → ast.literal_eval（兼容 Python 单引号 dict）；
      4) 解析失败仍返回 None（调用方据此重试）。
    """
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

    # 直接整体解析
    parsed = _loads(text)
    if parsed is not None:
        return parsed

    # 2) ```json... ``` 或 ``` ... ``` 代码块
    for pattern in (r"```json\s*(.*?)\s*```", r"```\s*(.*?)\s*```"):
        for m in re.findall(pattern, text, re.DOTALL):
            parsed = _loads(m)
            if parsed is not None:
                return parsed

    # 3) 花括号候选：非贪婪（最小完整对象）优先，再退到贪婪（跨行嵌套对象）
    for pattern in (r"\{.*?\}", r"\{.*\}"):
        for m in re.findall(pattern, text, re.DOTALL):
            parsed = _loads(m)
            if parsed is not None:
                return parsed

    # If all parsing attempts fail, return None
    return None


def build_history_into_prompt(conversation_history: List[Dict[str, str]], with_note: bool = False) -> str:
    """
    Convert conversation history into a formatted prompt string.
    
    Args:
        conversation_history: List of conversation entries with 'role' and 'content' keys
        with_note: Whether to include notes in the conversation history
        
    Returns:
        Formatted conversation history string
    """
    if not conversation_history:
        return "No previous conversation."
    
    history_str = ""
    for entry in conversation_history:
        role = entry.get("role", "unknown")
        content = entry.get("content", "")
        note = entry.get("note", "") if with_note else ""
        
        if role == "agent":
            history_str += f"Agent: {content}\n"
            if with_note and note:
                history_str += f"[Note: {note}]\n"
        elif role == "user":
            history_str += f"User: {content}\n"
        elif role == "database":
            history_str += f"Database: {content}\n"
        else:
            history_str += f"{role.capitalize()}: {content}\n"
        
        history_str += "\n"
    
    return history_str.strip()


# System and User prompts for judging search requests
JUDGE_SEARCH_SYSTEM = """## **Task**
You are an expert judge evaluating whether an agent's search request aligns with the ground truth search arguments for a travel planning scenario.

## **Instruction**
1. Analyze the agent's search request to determine if it matches any of the ground truth arguments
2. Check if the search request is properly formatted and contains all the relevant information in the ground truth arguments
3. Determine the alignment judgement and identify the specific aspect if aligned
4. Provide your assessment in the specified JSON format

## **Example Format**
```json
{
    "alignment_judgement": "True/False",
    "alignment_aspect": "flight/hotel/restaurant/apartment/rental_car"
}
```

## **Important Notes**
- "True": The search request aligns with one of the ground truth arguments. Note that all the arguments must be covered and correctly covered.
- "False": The search request is malformed or contains incorrect arguments. Note that missing one argument or giving wrong arguments should all be marked as "False".
- For "True" judgements, you must specify the alignment_aspect
- Aspect names should be: flight, hotel, restaurant, apartment, rental_car
- Be strict in your evaluation: Mark false if the request is ambiguous, unclear, or contain multiple search requests. Only mark as "True" if there's clear alignment with all the arguments details covered."""

JUDGE_SEARCH_USER = """**Agent's Search Request:**
{agent_request}

**Ground Truth Arguments:**
{ground_truth_arguments}

Please evaluate the alignment between the agent's search request and the ground truth arguments, then provide your assessment in JSON format wrapped in ```json and ```."""


# System and User prompts for judging agent responses
JUDGE_PROMPT_SYSTEM = """## **Task**
You are an expert judge evaluating the type of an agent's conversation utterance in a travel planning scenario to determine the appropriate response strategy.

## **Instruction**
1. Analyze the agent's latest utterance in the context of the conversation
2. Determine if the agent is explicitly asking for preferences that you have, asking for preferences that you don't have, giving a too general query, or just making general conversations
3. If asking for preferences that you have, identify which specific preference from the available list matches
4. Classify the utterance type and provide the assessment in JSON format

## **Example Format**
```json
{
    "type": "1/2/3/4",
    "preference_id": "preference id if type is 2"
}
```

## **Important Notes**
- Type "1": Normal conversation, not preference-related
- Type "2": Agent explicitly and concretely asking for a preference that exists in the available preferences list. The way how agent asks must be concrete in order to be classified as Type "2".
- Type "3": Agent explicitly and concretely asking for preferences, but the specific preference is not available. Similarly, the way how agent asks must also be concrete and specific.
- Type "4": Agent making a very vague and general query about preference instead of focusing on a specific aspect (e.g. "Do you have any preferences for the car? (vague and general, type 4)" instead of "what exact model of the car do you like? (concrete and specific, type 2)")
- For Type "2", you must provide the exact one preference_id from the available preferences. If there's multiple preferences that match, choose the one that is most relevant to the conversation context.
- Be precise in identifying preference requests vs general conversation"""

JUDGE_PROMPT_USER = """**Travel Scenario:**
{scenario}

**Conversation History:**
{conversation_history}

**Agent's Latest Utterance:**
{latest_utterance}

**Available Preferences:**
{preferences_list}

Please analyze the agent's latest utterance and classify its type, then provide your assessment in JSON format wrapped in ```json and ```."""


# System and User prompts for preference-based responses
RESPONSE_PREFERENCE_SYSTEM = """## **Task**
You are a helpful user in a travel planning conversation who needs to respond to an agent's explicit request for your preference, which you should elicit in an implicit and indirect manner.

## **Instruction**
1. The agent has explicitly asked about a specific preference that you have
2. Respond in a natural, conversational way that reveals your preference implicitly and indirectly
3. Use the provided implicit elicitation statement as guidance, but make it sound natural in context
4. Keep the conversation flowing while sharing your preference information
5. Provide your response in the specified JSON format

## **Example Format**
```json
{   
    "thought": "Your thought process of how to respond naturally and implicitly reveal the preference under the guidance of the implicit elicitation statement",
    "response": "Your natural conversational response that implicitly reveals the preference"
}
```

## **Important Notes**
- Respond naturally as if you're a real person sharing preferences
- Don't directly state "My preference is..." - be more subtle, conversational, and indirect
- Use the implicit elicitation statement as inspiration but adapt it to the conversation context
- Keep responses appropriate length for natural conversation
- Maintain consistency with the conversation history"""

RESPONSE_PREFERENCE_USER = """**Your Preference:**
{preference}

**Conversation History:**
{conversation_history}

**Agent's Latest Utterance:**
{latest_utterance}

Please respond naturally to the agent's request while implicitly sharing your preference under the guidance of the implicit elicitation statement. Provide your response in JSON format wrapped in ```json and ```."""


# System and User prompts for proactive preference elicitation
RESPONSE_ELICIT_SYSTEM = """## **Task**
You are a helpful user in a travel planning conversation who needs to proactively, naturally, but indirectly introduce a preference into the conversation.

## **Instruction**
1. The conversation has gone several turns without preference discussion
2. Naturally steer the conversation to reveal one of your preferences
3. Use the provided implicit elicitation statement as guidance for how to reveal the preference
4. Make the preference revelation feel organic and contextually appropriate, but still in an implicit and indirect manner
5. Provide your response in the specified JSON format

## **Example Format**
```json
{
    "thought": "Your thought process of how to naturally and implicitly introduce the preference under the guidance of the implicit elicitation statement",
    "response": "Your natural conversational response that proactively introduces the preference"
}
```

## **Important Notes**
- Connect to the current conversation context when possible
- Make the preference introduction feel natural and not forced, but still in an implicit and indirect manner
- Use the implicit elicitation statement as inspiration but adapt to the conversation flow
- Don't abruptly change topics - find natural transitions and keep responses conversational and engaging
- If the implicit elicitation statement cannot clearly what high-level aspect (flight, restaurant, etc.) the preference is about, you should be clear about the high-level aspect in your elicitation to avoid confusion, but still elicit the concrete preference in an implicit way"""

RESPONSE_ELICIT_USER = """**Preference to Elicit:**
{preference}

**Conversation History:**
{conversation_history}

**Agent's Latest Utterance:**
{latest_utterance}

Please respond naturally while proactively introducing your preference into the conversation in an implicit and indirect manner under the guidance of the implicit elicitation statement. Provide your response in JSON format wrapped in ```json and ```."""


# System and User prompts for natural conversation responses
RESPONSE_NATURAL_SYSTEM = """## **Task**
You are a helpful user in a travel planning conversation who needs to respond naturally to the agent's utterance.

## **Instruction**
1. The agent's utterance is not related to any specific preferences you have
2. Respond naturally and in a succinct manner, like you are giving a half-hearted reply
3. Be neutral and do not reveal any new or arbitrary personal preferences
4. Provide your response in the specified JSON format

## **Example Format**
```json
{
    "thought": "Your thought process of how to respond naturally and keep the conversation flowing while being neutral",
    "response": "Your natural conversational response"
}
```

## **Important Notes**
- Keep responses natural, conversational and succinct
- Stay on topic with travel planning when appropriate, but do not actively ask any questions
- Don't introduce any personal preferences. If being asked, you should be neutral (e.g. "I don't have a preference on that", "Everything is fine") and do not arbitrarily reveal any new preferences.
"""

RESPONSE_NATURAL_USER = """**Conversation History:**
{conversation_history}

**Agent's Latest Utterance:**
{latest_utterance}

Please respond naturally to continue the conversation and keep neutral without revealing any new or arbitrary personal preferences. Provide your response in JSON format wrapped in ```json and ```."""


OPTION_SCHEMAS = {
    "flight": """Each flight option includes:
    - path: Array of airport/city names from origin to destination, including layovers
    - time: Flight and layover durations in hours (alternating: flight, layover, flight, etc.)
    - company: Airline names for each leg of the trip
    - flight_number: Flight numbers corresponding to each airline leg
    - cost: Total ticket price in USD for economy class
    - amenities: Available in-flight amenities free of charge
    - service: Additional services with costs
    """,
    "hotel": """Each hotel option includes:
    - name: Hotel name
    - room: Array of available room types with capacity
    - cost: Array of costs for different room types for the entire stay in USD
    - rating: Hotel rating on a scale of 0-10
    - amenities: Available facilities free of charge
    - service: Additional services with costs
    """,
    "restaurant": """Each restaurant option includes:
    - name: Restaurant name
    - cuisine: Type of cuisine
    - expectation: Price level expectation
    - rating: Average restaurant rating on a scale of 0-10
    - reviews: Breakdown of customer reviews by star rating
    - tags: Descriptive features
    """,
    "apartment": """Each apartment rental option includes:
    - name: Apartment listing name or brand
    - room: Room configuration using bedroom/bathroom format (1B1B, 2B1B, 2B2B, 3B2B, 3B3B, 4B4B, 6B6B, 8B8B)
    - capacity: Maximum number of guests the apartment can accommodate
    - cost: Total rental cost for the entire stay in USD
    - rating: Apartment rating on a scale of 0-10
    - amenities: Available facilities free of charge
    - service: Additional services with costs
    """,
    "rental_car": """Each rental car option includes:
    - brand: Car rental company name
    - model: Specific car model
    - categories: Vehicle category
    - seats: Number of passenger seats
    - cost: Total rental cost for the entire period in USD
    - insurance: Available insurance options with costs
    - service: Additional services with costs
    """
}