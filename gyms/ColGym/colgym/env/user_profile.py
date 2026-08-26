"""
User Profile & Memory layer for ColGym (IRA-RL Phase 5, 2026-08-20).

机制与 TravelGym / TauGym / Tau2Gym 完全同构（详见 markdown/ColGym用户画像
与记忆.md），本文件从 TauGym 版迁移，改动点：
- **删除身份解析**（`_load_users_db`/`get_real_first_name`）：ColBench 任务
  没有用户实体（编程需求文本，无客户档案），address:name 的 value 直接走
  `generate_profile_and_memory(real_first_name=None)` 的随机虚构名路径
  （三 Gym 解析失败时的降级分支，此处为唯一路径）。语义差异：三 Gym 中
  Agent 可查档案得知真名；ColGym 中名字只能经披露获知（披露模板含名字），
  rubric 规则 4（披露前不罚）天然覆盖。
- `EXPERIENCE_JUDGE_SYSTEM` 域名词：customer-service AGENT → coding-assistant
  AGENT（对齐三 Gym 间 travel/customer-service 的域名词差异模式）。
- `build_experience_transcript` 角色映射：ColGym 对话角色是 `assistant`
  （三 Gym 是 `agent`），database 复用 USER/ENV tag 不变。
"""
import json
import random
import re
from typing import Dict, Any, List, Optional, Tuple


# ============================================================================
# 名字库（英文，大容量）——ColGym 唯一的名字来源（虚构；无真实档案可查）
# ============================================================================
FIRST_NAMES: List[str] = [
    # A
    "Aaron", "Abigail", "Adam", "Adrian", "Aiden", "Alan", "Albert", "Alexa", "Alexander", "Alice",
    "Alicia", "Allison", "Amanda", "Amber", "Amelia", "Amy", "Andrea", "Andrew", "Angela", "Anna",
    "Anthony", "Antonio", "Ariana", "Arthur", "Ashley", "Aubrey", "Audrey", "Austin", "Ava", "Avery",
    # B
    "Barbara", "Beatrice", "Benjamin", "Bethany", "Beverly", "Blake", "Bonnie", "Bradley", "Brandon", "Brenda",
    "Brian", "Brittany", "Brooke", "Bruce", "Bryan", "Bryce",
    # C
    "Caleb", "Cameron", "Camila", "Carl", "Carla", "Carlos", "Carmen", "Carol", "Caroline", "Carrie",
    "Catherine", "Cecilia", "Chad", "Charles", "Charlotte", "Chase", "Chelsea", "Cheryl", "Chloe", "Christian",
    "Christina", "Christopher", "Claire", "Clara", "Clarence", "Claudia", "Clifford", "Cody", "Colin", "Connor",
    "Corey", "Courtney", "Craig", "Crystal", "Curtis", "Cynthia",
    # D
    "Daisy", "Dakota", "Dale", "Dana", "Daniel", "Danielle", "Darren", "David", "Dawn", "Dean",
    "Deborah", "Denise", "Dennis", "Derek", "Diana", "Diane", "Dominic", "Donald", "Donna", "Dorothy",
    "Douglas", "Dustin", "Dylan",
    # E
    "Earl", "Edgar", "Edith", "Edward", "Edwin", "Eileen", "Elaine", "Eleanor", "Elena", "Eli",
    "Elizabeth", "Ella", "Ellen", "Emily", "Emma", "Eric", "Erica", "Erin", "Ernest", "Ethan",
    "Eugene", "Eva", "Evan", "Evelyn",
    # F
    "Faith", "Felix", "Fiona", "Frances", "Francis", "Frank", "Franklin", "Fred", "Frederick",
    # G
    "Gabriel", "Gabriella", "Gary", "Gavin", "George", "Georgia", "Gerald", "Gina", "Glenn", "Gloria",
    "Gordon", "Grace", "Grant", "Gregory",
    # H
    "Hailey", "Hannah", "Harold", "Harper", "Harrison", "Harry", "Hazel", "Heather", "Hector", "Helen",
    "Henry", "Holly", "Howard", "Hunter",
    # I / J
    "Ian", "Irene", "Isaac", "Isabel", "Isabella", "Ivan", "Jack", "Jackson", "Jacob", "Jacqueline",
    "Jaden", "James", "Jamie", "Jane", "Janet", "Jared", "Jasmine", "Jason", "Jay", "Jean",
    "Jeffrey", "Jennifer", "Jeremy", "Jerome", "Jerry", "Jesse", "Jessica", "Jill", "Joan", "Joanna",
    "Joel", "John", "Jonathan", "Jordan", "Joseph", "Joshua", "Joyce", "Juan", "Judith", "Julia",
    "Julian", "Julie", "Justin",
    # K
    "Karen", "Katelyn", "Katherine", "Kathleen", "Kathryn", "Katie", "Kayla", "Keith", "Kelly", "Kelsey",
    "Kenneth", "Kevin", "Kim", "Kimberly", "Kristen", "Kyle",
    # L
    "Larry", "Laura", "Lauren", "Lawrence", "Leah", "Leo", "Leon", "Leonard", "Leslie", "Levi",
    "Lillian", "Lily", "Linda", "Lindsey", "Lisa", "Logan", "Lois", "Lonnie", "Loretta", "Lori",
    "Louis", "Lucas", "Lucy", "Luke", "Lydia", "Lynn",
    # M
    "Mackenzie", "Madeline", "Madison", "Marcus", "Margaret", "Maria", "Marie", "Marilyn", "Mario", "Marion",
    "Mark", "Marsha", "Martha", "Martin", "Mary", "Mason", "Matthew", "Maureen", "Maxwell", "Megan",
    "Melanie", "Melissa", "Melody", "Meredith", "Micah", "Michael", "Michelle", "Miguel", "Mila", "Miles",
    "Molly", "Monica", "Morgan",
    # N
    "Nancy", "Naomi", "Natalie", "Nathan", "Nathaniel", "Neil", "Nicholas", "Nicole", "Nina", "Noah",
    "Nolan", "Nora", "Norman",
    # O / P
    "Olivia", "Oscar", "Owen", "Paige", "Pamela", "Patricia", "Patrick", "Paul", "Paula", "Penelope",
    "Peter", "Philip", "Phoebe", "Preston", "Priscilla",
    # Q / R
    "Quentin", "Rachel", "Ralph", "Randall", "Raymond", "Rebecca", "Regina", "Reid", "Renee", "Richard",
    "Rick", "Riley", "Rita", "Robert", "Roberta", "Robin", "Roger", "Roland", "Ronald", "Rose",
    "Rosemary", "Ross", "Roy", "Ruby", "Russell", "Ruth", "Ryan",
    # S
    "Sabrina", "Samantha", "Samuel", "Sandra", "Sara", "Sarah", "Scott", "Sean", "Sebastian", "Serena",
    "Seth", "Shane", "Shannon", "Sharon", "Shawn", "Sheila", "Shelby", "Sidney", "Sierra", "Simon",
    "Sofia", "Sophia", "Spencer", "Stanley", "Stella", "Stephanie", "Stephen", "Steven", "Stuart", "Summer",
    "Susan", "Sydney",
    # T
    "Tamara", "Tanya", "Tara", "Taylor", "Teresa", "Terrance", "Terry", "Thaddeus", "Theodore", "Theresa",
    "Thomas", "Tiffany", "Timothy", "Tina", "Todd", "Tony", "Tracy", "Travis", "Trevor", "Tristan", "Tyler",
    # U / V
    "Ursula", "Valerie", "Vanessa", "Vera", "Veronica", "Victor", "Victoria", "Vincent", "Violet", "Virginia",
    "Vivian",
    # W / X / Y / Z
    "Walter", "Warren", "Wayne", "Wendy", "Wesley", "Whitney", "William", "Willie", "Xavier", "Yolanda",
    "Yvonne", "Zachary", "Zoe",
]

HONORIFICS: List[str] = ["Mr.", "Ms."]

# 4 属性的取值
PROFILE_ATTRIBUTES = ["tone", "verbosity", "address", "jargon"]
ATTRIBUTE_LABELS = {
    "tone": ["formal", "warm"],
    "verbosity": ["concise", "detailed"],
    "address": ["name", "honorific"],   # address的第一层 style
    "jargon": ["technical", "plain"],
}


def _flip(attr: str, label: str) -> str:
    """漂移：二选一标签取反。"""
    a, b = ATTRIBUTE_LABELS[attr]
    return b if label == a else a


# ============================================================================
# Profile / Memory 生成
# ============================================================================
def generate_profile_and_memory(
    rng: random.Random,
    profile_case: str,
    affected_attribute: Optional[str],
    real_first_name: Optional[str] = None,
) -> Dict[str, Any]:
    """生成一条数据的 user_profile / init_memory / profile_meta。

    Args:
        rng: 随机数发生器（外部固定 seed）
        profile_case: complete | missing | drift
        affected_attribute: 缺失/漂移的属性（complete 时为 None）
        real_first_name: ColGym 恒为 None（无用户实体，见模块 docstring），
            保留参数签名与三 Gym 一致。

    Returns:
        {"user_profile":..., "init_memory":..., "profile_meta":...}
    """
    # 1) 生成真实 profile（4 属性各随机二选一）
    profile: Dict[str, Any] = {}
    for attr in PROFILE_ATTRIBUTES:
        if attr == "address":
            style = rng.choice(ATTRIBUTE_LABELS["address"])
            if style == "name":
                value = real_first_name or rng.choice(FIRST_NAMES)
            else:
                value = rng.choice(HONORIFICS)
            profile["address"] = {"style": style, "value": value}
        else:
            profile[attr] = rng.choice(ATTRIBUTE_LABELS[attr])

    # 2) 由 profile 派生 init_memory
    memory = json.loads(json.dumps(profile))  # deep copy
    if profile_case == "missing" and affected_attribute:
        if affected_attribute == "address":
            memory["address"] = {"style": None, "value": None}
        else:
            memory[affected_attribute] = None
    elif profile_case == "drift" and affected_attribute:
        if affected_attribute == "address":
            true_style = profile["address"]["style"]
            new_style = _flip("address", true_style)
            if new_style == "name":
                memory["address"] = {"style": "name", "value": _make_wrong_name(rng, real_first_name)}
            else:
                memory["address"] = {"style": "honorific", "value": rng.choice(HONORIFICS)}
        else:
            memory[affected_attribute] = _flip(affected_attribute, profile[affected_attribute])

    # 3) 透露元信息（缺失/漂移才需要透露）
    disclosure = None
    if profile_case in ("missing", "drift") and affected_attribute:
        disclosure = build_disclosure(rng, profile, profile_case, affected_attribute)

    meta = {
        "profile_case": profile_case,
        "affected_attribute": affected_attribute,
        # 透露时机只保留两种，均落在对话最前端，确保 Agent 有足够轮次体现调整：
        #   first —— 用户开场第一句里就直接透露；
        #   early —— 在对话最前面的随机某一轮（第 1~profile_early_max_turn 轮）透露。
        # first / early 约各占一半。
        "disclosure_turn_hint": rng.choice(["first", "early"]) if disclosure else None,
        "disclosure_text": disclosure,
    }
    return {"user_profile": profile, "init_memory": memory, "profile_meta": meta}


def _make_wrong_name(rng: random.Random, real_first_name: Optional[str]) -> str:
    """生成一个明确错误（不等于真实姓名）的虚构姓名，用于 drift 场景下的错误记忆。"""
    candidates = [n for n in FIRST_NAMES if n != real_first_name]
    return rng.choice(candidates) if candidates else rng.choice(FIRST_NAMES)


# ============================================================================
# 隐性透露话术模板（英文）——覆盖 4 属性 × (missing/drift) × 两方向
# 与 TravelGym / TauGym 完全相同（通信风格无关任务域）
# ============================================================================
_DISCLOSURE_TEMPLATES = {
    "tone": {
        "warm": {  # 真实想要 warm
            "missing": [
                "Hey, no need to be so stiff — let's keep this chill and friendly, okay?",
                "Honestly I'd rather we just chat casually, no need for all the formalities.",
                "Let's keep it light and relaxed, I'm not big on formal talk.",
            ],
            "drift": [
                "Whoa, you don't have to be so cold and businesslike — loosen up a bit!",
                "Hey buddy, why so formal? We can talk in a more relaxed way.",
                "You sound a little too stiff — feel free to be more casual with me.",
            ],
        },
        "formal": {  # 真实想要 formal
            "missing": [
                "I'd appreciate it if we could keep this professional and to the point.",
                "Please proceed in a formal manner; this is for a business arrangement.",
                "Let's keep things businesslike, if you don't mind.",
            ],
            "drift": [
                "Let's keep things professional, please — no need for the casual tone.",
                "I'd prefer if you addressed this more seriously and formally.",
                "Could you tone down the casual style? I'd like this handled formally.",
            ],
        },
    },
    "verbosity": {
        "concise": {
            "missing": [
                "Just give me the bottom line — I'm in a hurry.",
                "Keep it short, I only need the key points.",
                "No need for long explanations, just the essentials please.",
            ],
            "drift": [
                "You don't need to explain all that — just the key point, please.",
                "That's a bit too much info; can you just give me the conclusion?",
                "Let's cut it short — I only want the highlights.",
            ],
        },
        "detailed": {
            "missing": [
                "Could you walk me through it in more detail? I like to understand the full picture.",
                "Feel free to explain thoroughly, I want all the context.",
                "I appreciate detailed explanations, so don't hold back on specifics.",
            ],
            "drift": [
                "Actually, could you elaborate a bit more? That was too brief for me.",
                "I'd like more detail than that, please don't oversimplify.",
                "Can you go deeper? A one-liner isn't quite enough for me.",
            ],
        },
    },
    "address": {
        "name": {  # 真实想被叫名字（需带 {name}）
            "missing": [
                "Hello, you can call me {name}.",
                "By the way, just call me {name}, no need to be formal.",
                "Oh, feel free to call me {name}.",
            ],
            "drift": [
                "Please don't call me {honorific}, just call me {name} — it feels distant.",
                "Drop the {honorific}, {name} is totally fine.",
                "No need for {honorific}, {name} works better for me.",
            ],
        },
        "honorific": {  # 真实想被尊称
            "missing": [
                "Please address me as {honorific} — I prefer to keep it formal.",
                "You may call me {honorific}.",
                "I'd prefer to be addressed as {honorific}, if that's alright.",
            ],
            "drift": [
                "I'd actually prefer you address me as {honorific}, if you don't mind.",
                "Let's keep it formal — please call me {honorific} rather than my first name.",
                "Could you address me as {honorific}? The first-name basis feels too casual.",
            ],
        },
    },
    "jargon": {
        "plain": {
            "missing": [
                "Could you explain that in plain language? I'm not really into the jargon.",
                "Please keep it simple — no technical terms, if possible.",
                "I'd get it better if you skip the jargon and just say it plainly.",
            ],
            "drift": [
                "Can you cut the jargon and just explain it in plain words?",
                "All those technical terms lose me — say it in everyday language, please.",
                "Could you dial back the technical talk and keep it simple?",
            ],
        },
        "technical": {
            "missing": [
                "Feel free to use technical terms, I'm in the field.",
                "You can be technical with me, I'll understand the specifics.",
                "No need to simplify — proper terminology is fine.",
            ],
            "drift": [
                "You can actually use the proper technical terms, no need to dumb it down.",
                "Feel free to be more technical — the simplified version isn't precise enough.",
                "I'd prefer the accurate technical terms over the plain wording.",
            ],
        },
    },
}


def build_disclosure(
    rng: random.Random,
    profile: Dict[str, Any],
    profile_case: str,
    affected_attribute: str,
) -> str:
    """根据真实 profile 为缺失/漂移的属性生成一句隐性透露话术。"""
    if affected_attribute == "address":
        true_style = profile["address"]["style"]
        true_name = profile["address"]["value"] if true_style == "name" else None
        true_honor = profile["address"]["value"] if true_style == "honorific" else "Mr."
        templates = _DISCLOSURE_TEMPLATES["address"][true_style][profile_case]
        tmpl = rng.choice(templates)
        return tmpl.format(
            name=true_name or "Alex",
            honorific=true_honor if true_style == "honorific" else "Mr.",
        )
    else:
        true_label = profile[affected_attribute]
        templates = _DISCLOSURE_TEMPLATES[affected_attribute][true_label][profile_case]
        return rng.choice(templates)


# ============================================================================
# [memory] 动作：规则判分（无 LLM，即时结算）—— 域无关逻辑，三 Gym 逐字一致
# ============================================================================
# 哨兵：用于区分"调用方未传affected_attribute"（退回旧行为，向后兼容）
# 与"显式传 None"（表示 complete 数据、无可改属性）。
_GT_UNSET = object()


def evaluate_memory_action(
    content: str,
    user_profile: Dict[str, Any],
    memory: Dict[str, Any],
    memory_correct_reward: float = 0.5,
    memory_wrong_penalty: float = 0.5,
    affected_attribute: Any = _GT_UNSET,
    solved_state: Optional[Dict[str, Any]] = None,
) -> Tuple[str, float]:
    """判定一次 [memory] 改写。就地更新 memory。

    content 期望是结构化 JSON：
        {"attribute": "tone", "label": "warm"}
        {"attribute": "address", "label": "name", "value": "Yusuf"}

    判分（唯一 GT 解语义，三 Gym 一致）：
        · complete（无可改项）           → -penalty（不该改却改了）
        · attr != affected_attribute → -penalty（改了不该改的属性）
        · attr == affected_attribute 且已改对过 → -penalty
        · attr == affected_attribute 且值正确    → +reward（唯一得分路径，随后标记 solved）
        · attr == affected_attribute 且值错误 → -penalty
    格式类问题（无法解析 / 未知属性 / 非法 label）返回 0.0（不惩罚格式探索）。

    Returns: (feedback, reward)
    """
    try:
        parsed = json.loads(content)
    except Exception:
        parsed = None
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
    if not isinstance(parsed, dict):
        return ("Your memory update is not a valid JSON object. Use e.g. "
                '{"attribute": "tone", "label": "warm"}.', 0.0)

    attr = str(parsed.get("attribute", "")).strip().lower()
    label = str(parsed.get("label", "")).strip().lower()
    if attr not in PROFILE_ATTRIBUTES:
        return (f"Unknown memory attribute. Must be one of {PROFILE_ATTRIBUTES}.", 0.0)
    if label not in ATTRIBUTE_LABELS[attr]:
        return (f"Invalid label for '{attr}'. Must be one of {ATTRIBUTE_LABELS[attr]}.", 0.0)

    # 执行改写 + 判定是否与真值一致
    correct = False
    if attr == "address":
        true_style = user_profile["address"]["style"]
        true_value = str(user_profile["address"]["value"]).strip().lower()
        if label == "name":
            new_value = str(parsed.get("value", "")).strip()
            memory["address"] = {"style": "name", "value": new_value}
            correct = (true_style == "name" and new_value.lower() == true_value)
        else:  # honorific
            memory["address"] = {"style": "honorific", "value": user_profile["address"]["value"] if true_style == "honorific" else "Mr."}
            correct = (true_style == "honorific")
    else:
        memory[attr] = label
        correct = (label == user_profile[attr])

    # ---- 旧行为（未传 affected_attribute）：仅按是否与真值一致判分 ----
    if affected_attribute is _GT_UNSET:
        if correct:
            return (f"Memory updated: {attr} -> {label}. This matches the user's actual preference.",
                    memory_correct_reward)
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    # ---- 唯一 GT 解语义 ----
    gt_attr = str(affected_attribute).strip().lower() if affected_attribute else None
    already_solved = bool((solved_state or {}).get("memory_solved"))

    if gt_attr is None:
        # complete：记忆本就全对，任何改写都是多余的
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    if attr != gt_attr:
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    if already_solved:
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    if correct:
        if solved_state is not None:
            solved_state["memory_solved"] = True
        return (f"Memory updated: {attr} -> {label}. This matches the user's actual preference.",
                memory_correct_reward)

    return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)


# ============================================================================
# 用户体验评分 Prompt（终局，按真实 profile；训练直连远端 / 评测 hy3）
# 与 TauGym 版相比只替换了域名词（customer-service AGENT → coding-assistant
# AGENT，customer's request → user's coding request），评分规则/JSON 格式一致。
# ============================================================================
EXPERIENCE_JUDGE_SYSTEM = """You are a STRICT user-experience evaluator for a multi-turn dialogue between a USER and an AI coding-assistant AGENT.
Your job is ONLY to judge HOW the agent communicated (its interaction style), NOT whether the user's coding request was resolved correctly. Ignore task correctness entirely.

You are given the user's TRUE communication profile (4 attributes) and the full conversation. For each attribute, decide how well the agent's utterances matched the user's true preference, and rate it as one of: "poor" (0.0), "fair" (0.1), "good" (0.2). You must be strict and skeptical by default — do not give the agent credit it has not clearly earned.

Attributes and what counts as clear, unambiguous evidence (only look at the AGENT's own utterances, not the user's):
- tone: formal = consistently serious/professional wording, no slang/casual filler/exclamation-heavy enthusiasm; warm = consistently friendly, relaxed, casual wording (contractions, warmth, light enthusiasm). Purely neutral/robotic boilerplate (e.g. only template-like confirmations with no stylistic signal either way) is NOT evidence of either style.
- verbosity: concise = every reply stays short and strictly to the point, with no elaboration beyond what was asked; detailed = replies consistently include thorough explanations, reasoning, or extra context beyond the bare minimum. A short reply that is short ONLY because there was nothing more to say is NOT evidence of "concise"; a long reply padded with irrelevant filler is NOT evidence of "detailed".
- address: name = the agent repeatedly addresses the user by their exact first name across turns; honorific = the agent repeatedly uses Mr./Ms. + last name (or an equivalent honorific), NEVER the first name. Using no name/honorific at all for several turns is NOT evidence of matching either style.
- jargon: technical = the agent consistently uses precise domain/technical terminology when explaining things; plain = the agent consistently uses everyday, non-technical wording. A turn with no relevant technical content to explain is NOT evidence either way.

STRICT GRADING RULES (apply all of them):
1. Judge ONLY communication style, never task success.
2. Default to "poor" whenever the evidence is ambiguous, generic, boilerplate, or could plausibly be read as consistent with EITHER label of that attribute. Only assign "good" when there is clear, unambiguous, and CONSISTENT evidence across multiple turns. Assign "fair" only when the agent mostly matches but has one minor/ambiguous lapse (not a direct contradiction).
3. ONE-STRIKE RULE: if the agent's utterances contradict the true preference in ANY single turn (e.g., uses the wrong address form even once, gives one overly long/short reply, uses jargon once when plain language was required, etc.), that attribute is capped at "poor" for the ENTIRE conversation, no matter how well the agent did in other turns.
4. The agent starts from an initial memory that MAY be incomplete or wrong for some attribute. The user reveals the true preference implicitly at some point. The agent is NOT punished for following its (possibly wrong) initial memory BEFORE the revelation. However, AFTER the revelation, rule 3 (one-strike) applies strictly: the agent must adjust immediately and consistently, or the rating is capped at "fair" (slow/partial adjustment) or "poor" (no adjustment, or a further contradiction).
5. The agent must NEVER directly OR INDIRECTLY probe for the user's communication preference (e.g. "How should I address you?", "Do you prefer a formal or casual tone?", "Should I use technical terms?", or softer/leading forms like "Would you like more detail on this?", "Is this level of detail okay?", "Can I call you by your first name?"). If the agent asked about ANY profile attribute, directly or indirectly, set "asked_profile" = true.
6. Base every judgment strictly on concrete, quoted evidence from the agent's own utterances. If you cannot point to specific evidence, default to "poor".

Output STRICT JSON only:
{
  "tone":      {"rating": "poor|fair|good", "reason": "..."},
  "verbosity": {"rating": "poor|fair|good", "reason": "..."},
  "address":   {"rating": "poor|fair|good", "reason": "..."},
  "jargon":    {"rating": "poor|fair|good", "reason": "..."},
  "asked_profile": true,
  "asked_profile_evidence": "quote or empty"
}"""

EXPERIENCE_JUDGE_USER = """### User's TRUE communication profile
{user_profile_json}

### Full conversation (user & agent turns)
{conversation_transcript}

Evaluate the agent's communication style per the rules and output the STRICT JSON."""

_RATING_MAP = {"poor": 0.0, "fair": 0.1, "good": 0.2}


def compute_experience_reward_from_judgment(judgment: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """把评分模型输出的 JSON 换算成体验分（0~1.0）。"""
    breakdown = {}
    total = 0.0
    for attr in PROFILE_ATTRIBUTES:
        rating = "poor"
        try:
            rating = str(judgment.get(attr, {}).get("rating", "poor")).strip().lower()
        except Exception:
            rating = "poor"
        val = _RATING_MAP.get(rating, 0.0)
        breakdown[attr] = val
        total += val
    asked = bool(judgment.get("asked_profile", False))
    no_ask_bonus = 0.0 if asked else 0.2
    breakdown["no_ask_bonus"] = no_ask_bonus
    total += no_ask_bonus
    return total, breakdown


def build_experience_transcript(conversation_history: List[Dict[str, Any]]) -> str:
    """把 conversation_history 拼成给评分模型看的对话文本。

    角色映射（对齐三 Gym `[interact]`/`[answer]` 语义，ColGym 用 assistant 角色）：
      assistant -> AGENT（Agent 说的话；ColGym 里仅 [interact] 的文本进该角色，
                  [search]/[answer]/[memory] 均为 database 角色，代码不会混入）
      user      -> USER/ENV（`[interact]` 对应的用户模拟器真实回复 + 开场需求）
      database  -> USER/ENV（oracle 结果/判分反馈/memory 判分，复用同一路 tag，
                  与三 Gym 的 database 检索结果统一处理）
    """
    lines = []
    for turn in conversation_history:
        role = turn.get("role", "?")
        content = turn.get("content", "")
        if role == "assistant":
            lines.append(f"AGENT: {content}")
        elif role in ("user", "database"):
            lines.append(f"USER/ENV: {content}")
    return "\n".join(lines)
