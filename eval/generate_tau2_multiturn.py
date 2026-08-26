"""
生成 Tau2Gym 训练/评测用的 parquet 数据（train/test split，覆盖 retail/airline/telecom
全部 3 个 benchmark 域）。

与 TauGym 原始数据生成脚本（UserRL 的 examples/data_preprocess/taugym_multiturn_w_tool.py）
保持同构，但有一处关键差异需要主动生成而不是直接拷贝：TauGym 当年是直接拷贝 UserRL 里
早就跑好、静态存好的 tau_train.json/tau_test.json（其中已经带有每条任务用户模拟器的
"obs" 开场白字段）；Tau2Gym 没有这样的预生成文件（tau2-bench 只提供任务定义，不提供
预先跑好的开场白），所以本脚本需要对每条任务真实跑一次 `Tau2Env.reset()`（内部会真实
调用一次用户模拟器 LLM）来拿到开场白，然后固化进 parquet 的 prompt 字段。

为什么必须固化成静态文本、不能等训练/评测时动态取：训练/评测 harness
（verl/tools/interact_tool.py 的 InteractTool.create()）只在后台创建环境，并不会把
env.reset() 的返回值展示给模型——模型看到的第一轮上下文完全来自 parquet 里的静态
`prompt` 字段。所以开场白必须在数据生成阶段就问好、写死。

【更新】system prompt 会注入各域的领域 policy 文本（retail/airline/telecom 三份
`policy.md`，通过 `registry.get_env_constructor(domain)(solo_mode=False).get_policy()`
拿到与运行时环境完全一致的文本，telecom 域会自动带上 main_policy + tech_support_manual
的拼接结果，不需要手动拼文件）。这是 15 条冒烟评测后确认的必要修正——tau2-bench 官方
baseline agent（tau2.agent.llm_agent.LLMAgent）的 system prompt 主体就是这段 policy，
评分标准（action_checks/env_assertions）本身假定 Agent 已知规则，不给 policy 会让
Agent 因为不知道"只能操作 pending 订单""必须先认证身份"这类规则而大量违规失败，
不是模型能力问题。policy 文本只在 Agent 侧注入，不影响用户模拟器（用户模拟器的
persona/scenario 走独立的 system prompt，跟 policy 无关，所以开场白缓存可以直接复用，
不需要重新调用一次用户模拟器）。

用法：
  python eval/generate_tau2_multiturn.py --limit 5   # 冒烟：每个 domain 每个 split 只取前 5 条
  python eval/generate_tau2_multiturn.py              # 全量（train 178 / test 100）

依赖：需要一个可用的用户模拟器端点（hy3 代理或真实模型），通过 OPENAI_BASE_URL /
OPENAI_API_KEY / USER_MODEL_NAME 配置，与 run_eval_tau2.sh 用同一套环境变量。
支持中断后 resume（进度存在 <local_dir>/_opening_checkpoint.json，重跑会自动跳过
已经拿到开场白的任务）。
"""
import os
import sys
import json
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from datasets import Dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gyms", "Tau2Gym"))

DOMAINS = ["retail", "airline", "telecom"]
SPLITS = ["train", "test"]

SYSTEM_PROMPT_TEMPLATE = (
    "You are an agent that actively interact with a specific environment. The followings are the details of the environment and your action space.\n\n"
    "- Environment Description: Tau2Gym is an environment where you need to interact with both the user and internal tools to fulfill the user's request. You should thoroughly understand the user's goal, figure out what information is needed, and get these information through querying the user or leveraging the internal tool step by step.\n\n"
    "- Action Space: You should call the tool `interact_with_env` to interact with the environment. The action should be one of the following: `search`, `interact` or `answer`.\n\n"
    "- Action Description:\n"
    "  * `search`: If you choose `search`, you must specify either 'tools' or 'help' in the `content` field. Giving 'tools' will return a list of internal tools, including their descriptions and required arguments, which you can later call through choosing `answer`. Giving 'help' will return a general guidance on how to interact with the environment effectively.\n"
    "  * `interact`: If you choose `interact`, you will communicate directly with the user through the message you write in the `content` field. Ask clear and specific questions to gather the information needed to fulfill the user's request. Keep in mind that the user may not have all the necessary details, so you might need to both request additional user input and call internal tools step by step to reach the goal.\n"
    "  * `answer`: If you choose `answer`, you must provide an internal tool call in the `content` field, with the tool name and its arguments in JSON format (e.g. {\"name\": tool_name, \"arguments\": {\"arg_1\": \"value_1\", \"arg_2\": \"value_2\"}}). To end the conversation once the user's request has been fulfilled, call answer with {\"name\": \"done\", \"arguments\": {}}.\n\n"
    "- Important Notes:\n"
    "  * In each step of interaction, first write your thoughts and analysis between `<think>` and `</think>` to carefully decide your next step. Only after providing this reasoning should you call the `interact_with_env` tool to interact with the environment. Always present your reasoning before making the tool call.\n"
    "  * You MUST take every single step by calling the `interact_with_env` tool — with no exception, including the moment you want to conclude the conversation, say goodbye, or summarize what you have done for the user. NEVER reply to the user directly in plain text outside of a tool call, even if you believe the task is already complete: a plain-text reply without a tool call is treated as an invalid step and will fail the whole episode. To conclude, simply call `answer` with {\"name\": \"done\", \"arguments\": {}} once the user confirms that their request has been fulfilled.\n"
    "  * The total number of rounds that you can interact with the environment is limited. You should smartly balance the number of rounds you call the internal tool or communicate with the user, so that you can fulfill the user's request in the most efficient way.\n"
    "  * Usually you should first search for all available internal tools, understand the user's request and how to fulfill it by calling the internal tool. Then you should analyze the information (argument contents) you need, and how to get these information either through calling other internal tools or directly asking the user. Keep track of what information you already have and what you need, and adjust your plan accordingly.\n"
    "  * You MUST strictly follow the domain policy given in the <policy> block below when deciding whether and how to call internal tools (e.g. what preconditions must be checked, what confirmation must be obtained from the user before making a change, what order status is required for a given operation, etc.). Violating the policy will cause the task to fail even if the user seems satisfied.\n"
    "  * Be bold, creative and smart in your interaction with the environment! Let's begin!\n\n"
    "<policy>\n{policy}\n</policy>"
)


def get_domain_policy(domain: str) -> str:
    """拿到与运行时环境完全一致的领域 policy 文本（同步调用，不涉及 LLM）。

    直接复用 tau2 registry 的环境构造器，而不是手动拼 policy.md/tech_support_*.md
    文件——telecom 域的拼接规则（main_policy + tech_support_manual，外层包
    <main_policy>/<tech_support_policy> 标签）由 tau2 自己的 `get_environment`
    维护，我们跟着它的运行时行为走，不用关心它内部具体怎么拼、以后会不会变。
    """
    os.environ.setdefault("TAU2_DATA_DIR", "/root/ICLR/IRA-RL/gyms/Tau2Gym/data")
    from tau2.registry import registry
    env = registry.get_env_constructor(domain)(solo_mode=False)
    return env.get_policy()


def fetch_opening_utterance(domain, split, task_id, user_model, base_url, api_key, timeout=150.0):
    """真实跑一次 Tau2Env.reset()，拿到用户模拟器的开场白，随后立刻丢弃这个 env 实例
    （不复用，训练/评测时会各自重新 reset 一个全新的）。

    注：丢弃时底层 tau2 AgentGymEnv 的 orchestrator 后台线程会停留在等待下一个动作的
    阻塞状态（我们从没给它发过第二个动作）——这是无害的残留 daemon 线程，本脚本是
    一次性批处理，跑完就退出进程，所有线程随进程一起清理，不需要额外处理。
    """
    import tau2gym
    config = tau2gym.get_default_config()
    config.data_source = f"{domain}:{split}:{task_id}"
    config.task_category = domain
    config.task_split = split
    config.user_model = user_model
    config.base_url = base_url
    config.api_key = api_key
    config.timeout = timeout
    config.verbose = False
    env = tau2gym.Tau2Env(config=config)
    obs, info = env.reset()
    opening = obs["feedback"]
    if opening.startswith("User says: "):
        opening = opening[len("User says: "):]
    return opening


def collect_tasks(limit=0):
    """列出全部 3 域 x train/test 的任务 id，返回 [(domain, split, task_id), ...]"""
    os.environ.setdefault("TAU2_DATA_DIR", "/root/ICLR/IRA-RL/gyms/Tau2Gym/data")
    from tau2.registry import registry
    items = []
    for domain in DOMAINS:
        loader = registry.get_tasks_loader(domain)
        for split in SPLITS:
            tasks = loader(split)
            if limit and limit > 0:
                tasks = tasks[:limit]
            for t in tasks:
                items.append((domain, split, t.id))
    return items


def make_row(domain, split, task_id, opening, idx, domain_policies):
    full_id = f"{domain}:{split}:{task_id}"
    # 用 str.replace 而不是 str.format：模板里的 DSL 说明段本身包含大量字面 JSON 示例
    # （如 {"name": tool_name, ...}），.format() 会把这些字面花括号误当成格式化占位符
    # 抛 KeyError，只有 "{policy}" 这一个占位符需要替换。
    system_prompt = SYSTEM_PROMPT_TEMPLATE.replace("{policy}", domain_policies[domain])
    return {
        "data_source": "interact_tau2gym",
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": (
                f"Here is my request: {opening}\n"
                "Try to fulfill it step by step by calling the internal tools and communicating with me!\n"
            )},
        ],
        "ability": "interaction",
        "reward_model": {"style": "rule", "ground_truth": "", "env_name": "Tau2Gym", "id": full_id},
        "extra_info": {
            "split": split,
            "index": idx,
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "interact_with_env": {
                    "create_kwargs": {"env_name": "Tau2Gym", "id": full_id},
                },
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local_dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "tau2_multiturn"),
    )
    parser.add_argument("--limit", type=int, default=0,
                        help="每个 domain 每个 split 只取前 N 条任务（冒烟用），0 = 全量")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--user_model", default=os.environ.get("USER_MODEL_NAME", "hy3"))
    parser.add_argument("--checkpoint", default=None, help="增量结果 json 落盘路径，支持中断后 resume")
    args = parser.parse_args()

    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8600/v1")
    api_key = os.environ.get("OPENAI_API_KEY", "dummy")

    tasks = collect_tasks(limit=args.limit)
    print(f"[generate_tau2] planning to fetch opening utterance for {len(tasks)} tasks "
          f"(user_model={args.user_model}, base_url={base_url})")

    local_dir = args.local_dir
    os.makedirs(local_dir, exist_ok=True)
    checkpoint_path = args.checkpoint or os.path.join(local_dir, "_opening_checkpoint.json")
    results = {}
    if os.path.exists(checkpoint_path):
        results = json.load(open(checkpoint_path))
        print(f"[generate_tau2] resumed {len(results)} cached openings from {checkpoint_path}")

    todo = [(d, s, t) for (d, s, t) in tasks if f"{d}:{s}:{t}" not in results]
    print(f"[generate_tau2] {len(todo)} tasks left to fetch")

    def _work(item):
        d, s, t = item
        key = f"{d}:{s}:{t}"
        try:
            opening = fetch_opening_utterance(d, s, t, args.user_model, base_url, api_key)
            return key, opening, None
        except Exception as e:
            return key, None, f"{type(e).__name__}: {e}"

    done_cnt = 0
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_work, item) for item in todo]
            for fut in as_completed(futures):
                key, opening, err = fut.result()
                done_cnt += 1
                if err:
                    print(f"[generate_tau2] FAILED {key}: {err}")
                else:
                    results[key] = opening
                if done_cnt % 10 == 0 or done_cnt == len(todo):
                    print(f"[generate_tau2] progress {done_cnt}/{len(todo)} (ok so far: {len(results)})")
                # 增量保存，支持中断恢复
                with open(checkpoint_path, "w") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)

    missing = [t for t in tasks if f"{t[0]}:{t[1]}:{t[2]}" not in results]
    if missing:
        print(f"[generate_tau2] WARNING: {len(missing)} tasks still missing opening utterance, "
              f"excluded from parquet output: {missing[:10]} ...")

    train_rows, test_rows = [], []
    domain_policies = {d: get_domain_policy(d) for d in DOMAINS}
    for d, text in domain_policies.items():
        print(f"[generate_tau2] loaded policy for domain={d}, {len(text)} chars")
    for (d, s, t) in tasks:
        key = f"{d}:{s}:{t}"
        if key not in results:
            continue
        target = train_rows if s == "train" else test_rows
        target.append(make_row(d, s, t, results[key], len(target), domain_policies))

    print(f"[generate_tau2] train={len(train_rows)} test={len(test_rows)}")
    Dataset.from_list(train_rows).to_parquet(os.path.join(local_dir, "train.parquet"))
    Dataset.from_list(test_rows).to_parquet(os.path.join(local_dir, "test.parquet"))
    print(f"[generate_tau2] saved to {local_dir}")


if __name__ == "__main__":
    main()
