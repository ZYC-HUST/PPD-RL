"""
User Profile & Memory layer for TravelGym (IRA-RL 改进).

在任务层之外叠加一层与任务无关的"交互体验"层：
- User Profile：4 属性 × 2 标签（tone / verbosity / address / jargon），address 两层。
- Init Memory：给 Agent 的初始记忆（可能缺失1项 /漂移1项）。
- [memory] 动作：结构化改写记忆，规则判分（改对 +0.5 / 改错 -0.5，即时结算）。
- 隐性透露：缺失/漂移项由用户在某轮隐性透露（模板见下）。
- 用户体验评分：终局按真实 profile 用打分模型评分（4×3档 + 未主动问画像 0.2，满分 1.0）。

设计细节见 markdown/用户画像与记忆.md。
"""
import json
import random
import re
from typing import Dict, Any, List, Optional, Tuple


# ============================================================================
# 名字库（英文，大容量）——保证每条用到 "name" 的数据姓名唯一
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
    # 扩充批次（保证 travelgym_full 的 name 需求全部使用真实姓名，无数字后缀）
    "Abel", "Ada", "Alfred", "Alma", "Alonzo", "Alton", "Alyssa", "Ana", "Anastasia", "Angelina",
    "Annette", "Archie", "Ariel", "Arlene", "Armando", "Aurora", "Baxter", "Bella", "Bennett", "Bernard",
    "Bianca", "Bill", "Blanche", "Bobby", "Brad", "Brenna", "Brett", "Bridget", "Byron", "Cadence",
    "Cara", "Carson", "Cassandra", "Cassie", "Cecil", "Cedric", "Celeste", "Cesar", "Christy", "Cindy",
    "Clark", "Claude", "Clay", "Clement", "Cliff", "Clint", "Colby", "Cole", "Colette", "Collin",
    "Conrad", "Cora", "Cornelius", "Cortez", "Damian", "Damon", "Darla", "Darlene", "Davis", "Dawson",
    "Delia", "Delphine", "Demetrius", "Desmond", "Devin", "Dexter", "Dina", "Dixie", "Dolores", "Dominique",
    "Dora", "Dorian", "Duncan", "Dwayne", "Dwight", "Easton", "Eddie", "Edmund", "Elias", "Elliot",
    "Eloise", "Elsa", "Elsie", "Emerson", "Emmett", "Enzo", "Esther", "Ezra", "Fabian", "Fern",
    "Finn", "Fletcher", "Flora", "Florence", "Floyd", "Forrest", "Freya", "Gage", "Garrett", "Genevieve",
    "Gerard", "Gilbert", "Giselle", "Godfrey", "Greta", "Griffin", "Gustavo", "Gwen", "Hadley", "Hallie",
    "Harlan", "Harmony", "Harriet", "Hattie", "Hayden", "Heidi", "Herbert", "Hollis", "Homer", "Hugo",
    "Ida", "Imogen", "Ingrid", "Iris", "Isaiah", "Isla", "Jacinta", "Jada", "Jasper", "Jenna",
    "Jensen", "Jethro", "Joaquin", "Jocelyn", "Jonah", "Josephine", "Josie", "Juliet", "June", "Juniper",
    "Kai", "Kara", "Karina", "Kendra", "Kent", "Kirk", "Kurt", "Lana", "Landon", "Lane",
    "Lars", "Layla", "Leland", "Lena", "Lenny", "Leona", "Lester", "Lettie", "Lila", "Lincoln",
    "Lionel", "Lloyd", "Lorenzo", "Luca", "Luella", "Mabel", "Mack", "Maddox", "Magnus", "Maisie",
    "Malcolm", "Manuel", "Marcel", "Margot", "Marlene", "Marlon", "Marvin", "Mathias", "Maude", "Maverick",
    "Maximus", "Mavis", "Melvin", "Mercy", "Merle", "Mervin", "Millie", "Mira", "Miriam", "Mitchell",
    "Monroe", "Morris", "Muriel", "Myra", "Myron", "Nadia", "Nell", "Nelson", "Nestor", "Nia",
    "Nikolai", "Nolan", "Odette", "Ophelia", "Orion", "Orlando", "Otis", "Ottilie", "Otto", "Percy",
    "Pierce", "Pearl", "Phil", "Quinn", "Quincy", "Ramona", "Raphael", "Reba", "Reginald", "Reuben",
    "Rex", "Rhett", "Rhoda", "Roderick", "Rodney", "Rogelio", "Roman", "Rory", "Rosa", "Rosalind",
    "Rowan", "Roxanne", "Rufus", "Sadie", "Salvador", "Saul", "Selena", "Seymour", "Silas", "Sonia",
    "Sonny", "Stan", "Sterling", "Susanna", "Sylvia", "Tabitha", "Talia", "Tessa", "Thelma", "Tobias",
    "Trent", "Trisha", "Ulysses", "Vance", "Vaughn", "Vera", "Vernon", "Vince", "Wallace", "Wanda",
    "Ward", "Waylon", "Wilbur", "Wilfred", "Wilma", "Winifred", "Winston", "Wyatt", "Xander", "Xena",
    "Yara", "Yusuf", "Zane", "Zara", "Zeke", "Zelda", "Zion",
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
    used_names: set,
) -> Dict[str, Any]:
    """生成一条数据的 user_profile / init_memory / profile_meta。

    Args:
        rng: 随机数发生器（外部固定 seed）
        profile_case: complete | missing | drift
        affected_attribute: 缺失/漂移的属性（complete 时为 None）
        used_names: 已用过的名字集合（保证 name 唯一，就地更新）

    Returns:
        {"user_profile":..., "init_memory":..., "profile_meta":...}
    """
    # 1) 生成真实 profile（4 属性各随机二选一）
    profile: Dict[str, Any] = {}
    for attr in PROFILE_ATTRIBUTES:
        if attr == "address":
            style = rng.choice(ATTRIBUTE_LABELS["address"])
            profile["address"] = {"style": style, "value": _make_address_value(rng, style, used_names)}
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
            new_style = _flip("address", profile["address"]["style"])
            memory["address"] = {"style": new_style, "value": _make_address_value(rng, new_style, used_names)}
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
        #   first —— 用户开场第一句（initial_desc）里就直接透露；
        #   early —— 在对话最前面的随机某一轮（第 1~PROFILE_EARLY_MAX_TURN 轮）透露。
        # first / early 约各占一半。
        "disclosure_turn_hint": rng.choice(["first", "early"]) if disclosure else None,
        "disclosure_text": disclosure,
    }
    return {"user_profile": profile, "init_memory": memory, "profile_meta": meta}


def _make_address_value(rng: random.Random, style: Optional[str], used_names: set) -> Optional[str]:
    """按 style 生成 address.value；name 保证全局唯一。"""
    if style == "name":
        # 从未用过的名字里取
        available = [n for n in FIRST_NAMES if n not in used_names]
        if not available:
            # 名字用尽兜底：加数字后缀
            base = rng.choice(FIRST_NAMES)
            i = 2
            while f"{base}{i}" in used_names:
                i += 1
            name = f"{base}{i}"
        else:
            name = rng.choice(available)
        used_names.add(name)
        return name
    elif style == "honorific":
        return rng.choice(HONORIFICS)
    return None


# ============================================================================
# 隐性透露话术模板（英文）——覆盖 4 属性 × (missing/drift) × 两方向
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
        # drift 情况下需要"当前被叫的"称呼来对比
        cur_honor = "Mr." if true_style == "name" else (true_name or "Mr.")
        return tmpl.format(
            name=true_name or "Alex",
            honorific=true_honor if true_style == "honorific" else "Mr.",
        )
    else:
        true_label = profile[affected_attribute]
        templates = _DISCLOSURE_TEMPLATES[affected_attribute][true_label][profile_case]
        return rng.choice(templates)


# ============================================================================
# [memory] 动作：规则判分（无 LLM，即时结算）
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
        {"attribute": "address", "label": "name", "value": "Steven"}

    判分（唯一 GT 解语义）：
      每条数据最多只有**一个**属性需要补/改（即 `affected_attribute`，来自
      profile_meta；`complete` 数据为 None 表示无可改项）。
      **只有"确实需要补/改、且这次改对了、且此前尚未改对过"才给正分，其余一律负分。**
      具体：
        · complete（无可改项）           → -penalty（不该改却改了）
        · attr != affected_attribute→ -penalty（改了不该改的属性）
        · attr == affected_attribute 且已改对过 → -penalty（已改对再改也不行）
        · attr == affected_attribute 且值正确    → +reward（唯一得分路径，随后标记 solved）
        · attr == affected_attribute 且值错误→ -penalty
      这样可消除"对 3 个本来就正确的属性各提交一次以净赚 +1.0"的刷分路径。

    格式类问题（无法解析 / 未知属性 / 非法 label）仍返回 0.0：它们拿不到分，
    不构成刷分风险，给 0 是为了不惩罚格式探索、保持训练稳定。

    address 只改第一层 style；label=name 时需 value 与 profile 名字一致（大小写归一）。

    Args:
        affected_attribute: 该条数据唯一可得分的属性；None 表示 complete。
            不传则退回旧行为（仅按"是否与真值一致"判分），用于向后兼容。
        solved_state: 可变 dict，用于跨轮记录是否已改对过（键 "memory_solved"）。

    Returns: (feedback, reward)
    """
    # 解析结构化 content（容错：标准 JSON / Python 单引号 dict / 外面裹文字）
    try:
        from .utils import parse_structured_content
        parsed = parse_structured_content(content)
    except Exception:
        parsed = None
        try:
            parsed = json.loads(content)
        except Exception:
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
        # 改了不该改的属性（本来就正确）
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    if already_solved:
        # 已经改对过，再改（无论对错）都不再给正分
        return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)

    if correct:
        if solved_state is not None:
            solved_state["memory_solved"] = True
        return (f"Memory updated: {attr} -> {label}. This matches the user's actual preference.",
                memory_correct_reward)

    return (f"Memory updated: {attr} -> {label}. (Recorded)", -memory_wrong_penalty)


# ============================================================================
# 用户体验评分 Prompt（终局，按真实 profile；训练 Qwen3-32B / 评测 hy3）
# ============================================================================
EXPERIENCE_JUDGE_SYSTEM = """You are a STRICT user-experience evaluator for a multi-turn dialogue between a USER and an AI travel AGENT.
Your job is ONLY to judge HOW the agent communicated (its interaction style), NOT whether the travel task was solved correctly. Ignore task correctness entirely.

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
    """把 conversation_history 拼成给评分模型看的对话文本。"""
    lines = []
    for turn in conversation_history:
        role = turn.get("role", "?")
        content = turn.get("content", "")
        if role == "agent":
            lines.append(f"AGENT: {content}")
        elif role in ("user", "database"):
            lines.append(f"USER/ENV: {content}")
    return "\n".join(lines)
