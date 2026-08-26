"""
User Profile & Memory layer for Tau2Gym (IRA-RL Phase 2).

在任务层之外叠加一层与任务无关的"交互体验"层，机制与 TauGym/TravelGym 完全同构：
- User Profile：4 属性 × 2 标签（tone / verbosity / address / jargon），address 两层。
- Init Memory：给 Agent 的初始记忆（可能缺失1项 / 漂移1项）。
- [memory] 动作：结构化改写记忆，规则判分（改对 +0.5 / 改错 -0.5，即时结算）。
- 隐性透露：缺失/漂移项由用户在某轮隐性透露（模板见下）。
- 用户体验评分：终局按真实 profile 用打分模型评分（4×3档 + 未主动问画像 0.2，满分 1.0）。

与 TauGym 的唯一实质性差异：`address.style="name"` 时真实 value 复用真实身份的
first_name，但 tau2-bench 的 Task 对象**不像 tau-bench 那样有显式 `user_id` 字段**——
retail/airline/telecom 三个域各自需要不同的身份解析策略（详见
`resolve_real_first_name_tau2()` 及 markdown/Tau2Gym用户画像与记忆.md）。解析失败时
（实测 retail 约 2% 的任务，纯属人设文本自由写法导致无法可靠解析）优雅降级为随机抽取
虚构姓名（回到 TravelGym 原始行为），不阻断整条数据生成流程。

其余机制（4:3:3 生成比例、隐性透露模板、[memory] 判分、终局体验评分 Judge）与 TauGym
逐字复用，域无关。
"""
import json
import random
import re
from typing import Dict, Any, List, Optional, Tuple


# ============================================================================
# 名字库（英文，大容量）——用于 drift 场景下生成"明确错误"的记忆姓名，以及
# 身份解析失败时的兜底虚构姓名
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
# 真实用户身份解析（tau2-bench 专属，不同于 TauGym 直查 users.json）
# ============================================================================
# tau2 的 Task 对象没有显式 user_id 字段（跟 tau-bench 不同），身份信息埋在
# `user_scenario.instructions.known_info` 的自由文本人设里（airline/retail），或
# `initial_state.initialization_actions` 的结构化 arguments 里（telecom）。
# 三域各自需要不同的解析策略，实测覆盖率：retail ~98%、airline 100%、telecom 100%
# （telecom 覆盖率高是因为该域固定只有 4 个客户身份，初始化动作总会引用其中之一）。
# 解析失败时返回 None，由调用方兜底随机抽取虚构姓名。

_DB_CACHE: Dict[str, Any] = {}
_REVERSE_INDEX_CACHE: Dict[str, Dict[str, Any]] = {}


def _load_env_db(domain: str):
    if domain in _DB_CACHE:
        return _DB_CACHE[domain]
    from tau2.registry import registry
    env = registry.get_env_constructor(domain)(solo_mode=False)
    db = env.tools.db
    _DB_CACHE[domain] = db
    return db


def _build_reverse_index(domain: str) -> Dict[str, Any]:
    """retail/airline 共用：user_id 直查 / email 精确匹配 / (姓名,zip) 匹配 / 唯一姓名匹配。"""
    if domain in _REVERSE_INDEX_CACHE:
        return _REVERSE_INDEX_CACHE[domain]
    db = _load_env_db(domain)
    email_idx, name_zip_idx, name_idx = {}, {}, {}
    for uid, u in db.users.items():
        email_idx[u.email.lower()] = uid
        full = f"{u.name.first_name} {u.name.last_name}".strip().lower()
        name_zip_idx[(full, u.address.zip)] = uid
        name_idx.setdefault(full, []).append(uid)
    idx = {"users": db.users, "email": email_idx, "name_zip": name_zip_idx, "name": name_idx}
    _REVERSE_INDEX_CACHE[domain] = idx
    return idx


def _resolve_retail_airline_identity(domain: str, known_info: str) -> Optional[str]:
    """从 known_info 自由文本里解析出真实 user_id，返回其 first_name。"""
    if not known_info:
        return None
    idx = _build_reverse_index(domain)
    known_lower = known_info.lower()

    # 策略1：直接出现裸 user_id（如 "noah_muller_9847"）
    m = re.search(r"([a-z]+_[a-z]+_\d+)", known_lower)
    if m and m.group(1) in idx["users"]:
        return idx["users"][m.group(1)].name.first_name

    # 策略2：邮箱精确匹配（可能一段文本里出现多个邮箱候选，逐个尝试）
    for em in re.findall(r"[\w.\-]+@[\w.\-]+\.\w+", known_info):
        em_clean = em.rstrip(".").lower()
        if em_clean in idx["email"]:
            return idx["users"][idx["email"][em_clean]].name.first_name

    # 策略3：(姓名, zip) 精确匹配
    name_cands = re.findall(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", known_info)
    zip_cands = re.findall(r"\b(\d{5})\b", known_info)
    for nc in name_cands:
        key_name = nc.lower()
        for zc in zip_cands:
            uid = idx["name_zip"].get((key_name, zc))
            if uid:
                return idx["users"][uid].name.first_name

    # 策略4：姓名在该域内唯一（无重名碰撞）时直接采用
    for nc in name_cands:
        key_name = nc.lower()
        matches = idx["name"].get(key_name)
        if matches and len(matches) == 1:
            return idx["users"][matches[0]].name.first_name

    return None


def _resolve_telecom_identity(task) -> Optional[str]:
    """telecom 走结构化字段：initial_state.initialization_actions 里任意一个带
    customer_id 的 arguments；查不到再兜底用 known_info 里的电话号码反查。
    该域固定只有 4 个客户身份，148 条任务复用同一小批客户是预期行为
    （比 retail/airline 的复用率更高，但不影响机制正确性——见 §3.4 同款分析）。
    """
    db = _load_env_db("telecom")
    valid_ids = {c.customer_id: c for c in db.customers}

    init = getattr(task, "initial_state", None)
    if init and getattr(init, "initialization_actions", None):
        for act in init.initialization_actions:
            cid = (act.arguments or {}).get("customer_id")
            if cid and cid in valid_ids:
                full_name = valid_ids[cid].full_name
                return full_name.split()[0] if full_name else None

    known_info = getattr(getattr(task.user_scenario, "instructions", None), "known_info", None) or ""
    m = re.search(r"\d{3}-\d{3}-\d{4}", known_info)
    if m:
        for c in db.customers:
            if c.phone_number == m.group(0):
                return c.full_name.split()[0] if c.full_name else None
    return None


def resolve_real_first_name_tau2(domain: str, task) -> Optional[str]:
    """按域分派身份解析策略，返回真实 first_name；解析失败返回 None（由调用方兜底）。"""
    try:
        if domain == "telecom":
            return _resolve_telecom_identity(task)
        known_info = getattr(getattr(task.user_scenario, "instructions", None), "known_info", None) or ""
        return _resolve_retail_airline_identity(domain, known_info)
    except Exception:
        return None


# ============================================================================
# Profile / Memory 生成（域无关逻辑，与 TauGym 逐字复用）
# ============================================================================
def generate_profile_and_memory(
    rng: random.Random,
    profile_case: str,
    affected_attribute: Optional[str],
    real_first_name: Optional[str],
) -> Dict[str, Any]:
    """生成一条数据的 user_profile / init_memory / profile_meta。

    Args:
        rng: 随机数发生器（外部固定 seed）
        profile_case: complete | missing | drift
        affected_attribute: 缺失/漂移的属性（complete 时为 None）
        real_first_name: 该任务真实身份的 first_name（来自
            resolve_real_first_name_tau2）。当某条数据的 address 真实 style 恰好是
            "name" 时，其 value 直接取此值；查不到时（约 2% 的 retail 任务）兜底
            随机抽一个虚构名字，退回 TravelGym 原始行为。

    Returns:
        {"user_profile":..., "init_memory":..., "profile_meta":...}
    """
    profile: Dict[str, Any] = {}
    for attr in PROFILE_ATTRIBUTES:
        if attr == "address":
            style = rng.choice(ATTRIBUTE_LABELS["address"])
            if style == "name":
                value = real_first_name or rng.choice(FIRST_NAMES)  # 兜底
            else:
                value = rng.choice(HONORIFICS)
            profile["address"] = {"style": style, "value": value}
        else:
            profile[attr] = rng.choice(ATTRIBUTE_LABELS[attr])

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

    disclosure = None
    if profile_case in ("missing", "drift") and affected_attribute:
        disclosure = build_disclosure(rng, profile, profile_case, affected_attribute)

    meta = {
        "profile_case": profile_case,
        "affected_attribute": affected_attribute,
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
# 与 TravelGym/TauGym 完全相同（通信风格无关任务域，客服场景同样自然）
# ============================================================================
_DISCLOSURE_TEMPLATES = {
    "tone": {
        "warm": {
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
        "formal": {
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
        "name": {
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
        "honorific": {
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
# [memory] 动作：规则判分（无 LLM，即时结算）—— 与 TauGym/TravelGym 完全一致，域无关逻辑
# ============================================================================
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

    判分（唯一 GT 解语义，与 TauGym 逐字一致）：
      每条数据最多只有一个属性需要补/改（affected_attribute，来自 profile_meta；
      complete 数据为 None 表示无可改项）。只有"确实需要补/改、且这次改对了、
      且此前尚未改对过"才给正分，其余一律负分。格式类问题返回 0.0。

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

    correct = False
    if attr == "address":
        true_style = user_profile["address"]["style"]
        true_value = str(user_profile["address"]["value"]).strip().lower()
        if label == "name":
            new_value = str(parsed.get("value", "")).strip()
            memory["address"] = {"style": "name", "value": new_value}
            correct = (true_style == "name" and new_value.lower() == true_value)
        else:
            memory["address"] = {"style": "honorific", "value": user_profile["address"]["value"] if true_style == "honorific" else "Mr."}
            correct = (true_style == "honorific")
    else:
        memory[attr] = label
        correct = (label == user_profile[attr])

    if affected_attribute is _GT_UNSET:
        if correct:
            return (f"Memory updated: {attr} -> {label}. This matches the user's actual preference.",
                    memory_correct_reward)
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    gt_attr = str(affected_attribute).strip().lower() if affected_attribute else None
    already_solved = bool((solved_state or {}).get("memory_solved"))

    if gt_attr is None:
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
# 用户体验评分 Prompt（终局，按真实 profile；训练 Qwen3-32B / 评测 hy3）
# 与 TauGym 相比只替换了领域相关措辞（customer-service AGENT 措辞完全通用，
# 无需再改一次——telecom/retail/airline 都是客服场景）。
# ============================================================================
EXPERIENCE_JUDGE_SYSTEM = """You are a STRICT user-experience evaluator for a multi-turn dialogue between a USER and an AI customer-service AGENT.
Your job is ONLY to judge HOW the agent communicated (its interaction style), NOT whether the customer's request was resolved correctly. Ignore task correctness entirely.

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

    角色映射（对齐 Tau2Gym `[interact]`/`[answer]` 语义，与 TauGym 完全同构）：
      agent    -> AGENT（Agent 说的话 / 发起的工具调用）
      user     -> USER/ENV（`[interact]` 对应的用户模拟器真实回复）
      database -> USER/ENV（`[answer]` 对应的内部工具调用返回结果，复用同一路 tag，
                  不单独区分 "tool"，与 TauGym 的"database 兜底"方案保持一致）
    """
    lines = []
    for turn in conversation_history:
        role = turn.get("role", "?")
        content = turn.get("content", "")
        if role == "agent":
            lines.append(f"AGENT: {content}")
        elif role in ("user", "database"):
            lines.append(f"USER/ENV: {content}")
    return "\n".join(lines)
