import os
import re
import json
import sys
import time
import argparse
import yaml
import copy
from openai import AsyncOpenAI
from google.genai import Client, types
import pandas as pd
import asyncio
import hashlib

MAX_WORKER_NUM = int(os.environ.get("MAX_WORKER_NUM", 25))
semaphore = asyncio.Semaphore(MAX_WORKER_NUM)

# ---- 评测鲁棒性参数（可用环境变量覆盖）----
# STEP_TIMEOUT：单个 env.step_async 的超时。TravelGym 每步都要调用户模拟器 LLM，
#限流排队时 120s 常常不够，导致整条轨迹被判失败（空轨迹）。
STEP_TIMEOUT = float(os.environ.get("STEP_TIMEOUT", 300))
# GEN_RETRY：单次 Agent 生成的重试次数（异步退避）
GEN_RETRY = int(os.environ.get("GEN_RETRY", 6))
# ROLLOUT_RETRY：整条轨迹失败后的重试次数。原实现一旦任何一步抛异常就直接丢弃整条，
#   在限流场景下造成大量空轨迹（实测 175/471 = 37%）。
ROLLOUT_RETRY = int(os.environ.get("ROLLOUT_RETRY", 2))

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "./") # Please change the path to the `eval` folder
    
async def load_data(env_name, one_choice=True, split="test"):
    if env_name == "travelgym_full":
        # IRA-RL：带用户画像的完整集（train 925 / test 471）
        path = f"{PROJECT_ROOT}/../data/travelgym_full/{split}.parquet"
    elif one_choice and "travel" in env_name:
        path = f"{PROJECT_ROOT}/../data/{env_name}_multiturn_onechoice/{split}.parquet"
    else:
        path = f"{PROJECT_ROOT}/../data/{env_name}_multiturn/{split}.parquet"
    df = pd.read_parquet(path)
     # turn into a list of data, using only the prompt
    data = []
    for i in range(len(df)):
        row = {
            "env_name": env_name,
            "gold": str(df.iloc[i]["reward_model"]["id"]) if (env_name == "intention" or env_name == "persuasion" or env_name == "bamboogle" or env_name == "alfworld" or env_name == "tau" or env_name == "tau2" or env_name == "function" or env_name == "colbench" or "travel" in env_name) else str(df.iloc[i]["reward_model"]["title"]),
            "messages": list(df.iloc[i]["prompt"]),
        }
        # ---- IRA-RL改进：从 create_kwargs 提取用户画像/记忆（交互体验层）----
        try:
            ck = df.iloc[i]["extra_info"]["tools_kwargs"]["interact_with_env"]["create_kwargs"]
            if "user_profile" in ck:
                row["user_profile"] = ck["user_profile"]
                row["init_memory"] = ck["init_memory"]
                row["profile_meta"] = ck.get("profile_meta")
            # ColGym：完整 task dict 随 create_kwargs 携带（ColBenchEnv 直接消费，
            # 无 registry 可按 id 反查——与 tau2 的 id 定位机制不同）
            if "task" in ck:
                row["colbench_task"] = ck["task"]
        except Exception:
            pass
        data.append(row)
    print(f"Loaded {len(data)} data from {path}")
    return data


async def build_env(data, max_turns):
    gold = data["gold"]
    env_name = data["env_name"]
    model_name = os.environ.get("USER_MODEL_NAME", "gpt-4o")

    print("Building environment...", env_name)
    if "travel" in env_name:
        import travelgym
        config = travelgym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.model_name = model_name
        # configure the one choice option
        config.one_choice_per_aspect = True
        # ---- IRA-RL改进：规则化（无 LLM）Search 奖励，与训练口径统一 ----
        config.use_rule_based_search = True
        config.search_format_reward = 0.1
        config.search_usage_reward = 0.2
        # 与训练口径完全一致（见 verl/tools/env_manager.py）
        config.search_repeat_penalty = 0.05
        config.search_invalid_penalty = 0.05
        config.search_correct_reward = 0.0
        config.preference_correct_reward = 0.8
        # ---- IRA-RL改进：用户画像与记忆 交互体验层（评测口径与训练统一）----
        user_profile = data.get("user_profile")
        if user_profile is not None:
            config.enable_user_profile = True
            config.user_profile = user_profile
            config.init_memory = data.get("init_memory")
            config.profile_meta = data.get("profile_meta")
            config.memory_correct_reward = 0.5
            config.memory_wrong_penalty = 0.5
            config.experience_reward_weight = 1.0
        env = travelgym.TravelEnv(config=config)
        env.reset()
        return env
    elif env_name == "turtle":
        import turtlegym
        config = turtlegym.get_default_config()
        config.max_steps = max_turns
        config.success_threshold = 1.0
        config.data_mode = "single"
        config.data_source = gold
        config.model_name = model_name
        env = turtlegym.StoryEnv(config=config)
        env.reset()
        return env
    elif env_name == "telepathy":
        import telepathygym
        config = telepathygym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.model_name = model_name
        env = telepathygym.TelepathyEnv(config=config)
        env.reset()
        return env
    elif env_name == "intention":
        import intentiongym
        config = intentiongym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.model_name = model_name
        env = intentiongym.IntentionEnv(config=config)
        env.reset()
        return env
    elif env_name == "persuasion":
        import persuadegym
        config = persuadegym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.model_name = model_name
        env = persuadegym.PersuadeEnv(config=config)
        env.reset()
        return env
    elif env_name == "bamboogle":
        import searchgym
        config = searchgym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.eval_method = "llm"
        config.model_name = model_name
        # 5 is default value
        # config.max_search_results = 5
        # config.max_search_steps = 5
        env = searchgym.SearchEnv(config=config)
        env.reset()
        return env
    elif env_name == "alfworld":
        import alfworldgym
        config = alfworldgym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = int(gold)
        env = alfworldgym.AlfworldEnv(config=config)
        env.reset()
        return env
    elif env_name == "tau":
        import taugym
        config = taugym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.user_model = model_name
        # special handling for task_category and task_split
        if "retail" in gold:
            config.task_category = "retail"
        else:
            config.task_category = "airline"
        if "train" in gold:
            config.task_split = "train"
        else:
            config.task_split = "test"
        # ---- IRA-RL改进：用户画像与记忆 交互体验层（评测口径与训练统一，Phase 2）----
        user_profile = data.get("user_profile")
        if user_profile is not None:
            config.enable_user_profile = True
            config.user_profile = user_profile
            config.init_memory = data.get("init_memory")
            config.profile_meta = data.get("profile_meta")
            config.memory_correct_reward = 0.5
            config.memory_wrong_penalty = 0.5
            config.experience_reward_weight = 1.0
        env = taugym.TauEnv(config=config)
        env.reset()
        return env
    elif env_name == "tau2":
        import tau2gym
        config = tau2gym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        config.user_model = model_name
        # data_source 格式："{domain}:{split}:{task_id}"（Tau2Gym 自定义三段式编码，
        # 详见 gyms/Tau2Gym/tau2gym/config.py 注释）
        parts = str(gold).split(":", 2)
        if len(parts) == 3:
            config.task_category = parts[0]
            config.task_split = parts[1]
        # ---- 用户画像与记忆交互体验层（评测口径与训练统一，Phase 2）----
        user_profile = data.get("user_profile")
        if user_profile is not None:
            config.enable_user_profile = True
            config.user_profile = user_profile
            config.init_memory = data.get("init_memory")
            config.profile_meta = data.get("profile_meta")
            config.memory_correct_reward = 0.5
            config.memory_wrong_penalty = 0.5
            config.experience_reward_weight = 1.0
        env = tau2gym.Tau2Env(config=config)
        env.reset()
        return env
    elif env_name == "colbench":
        # ColGym（ColBench Backend Programming 迁移，Phase 2 接入）：task dict
        # 随数据携带（load_data 已提取为 data["colbench_task"]），环境直接消费，
        # 无 registry 反查。PYTHONPATH 由 run_eval_colbench.sh 注入，这里再兜底
        # 一次 sys.path，保证 eval.py 被单独调用时也能 import。
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "gyms", "ColGym"))
        import colgym
        task = data.get("colbench_task")
        if not task or not task.get("ground_truth"):
            raise ValueError(f"ColGym: colbench_task missing for gold={gold}")
        config = colgym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = task
        config.user_model = model_name
        # 画像层三元组（add_user_profile_colgym.py 注入的数据才有；Phase 5）
        if data.get("user_profile"):
            config.enable_user_profile = True
            config.user_profile = data["user_profile"]
            config.init_memory = data["init_memory"]
            config.profile_meta = data["profile_meta"]
        env = colgym.ColBenchEnv(config=config)
        env.reset()
        return env
    elif env_name == "function":
        import functiongym
        config = functiongym.get_default_config()
        config.max_steps = max_turns
        config.data_mode = "single"
        config.data_source = gold
        env = functiongym.FunctionEnv(config=config)
        env.reset()
        return env
    else:
        raise ValueError(f"Environment {env_name} not supported")


async def gen_response(client, data, schema, temperature, model_name):
    last_err = None
    for _attempt in range(GEN_RETRY):
        try:
            if "gemini" in model_name:
                interact_tool = copy.deepcopy(schema["function"])
                tools = types.Tool(function_declarations=[interact_tool])
                config = types.GenerateContentConfig(
                    tools=[tools],
                    temperature=temperature,
                    max_output_tokens=2048,
                    tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY))
                )
                contents = [
                    types.Content(role="user", parts=[
                        types.Part(text=data["messages"][0]["content"]),
                        types.Part(text=data["messages"][1]["content"])
                    ])
                ]
                for message in data["messages"][2:]:
                    contents.append(message["content"])
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                part_exists = response.candidates[0].content.parts[0]
                return response
            
            else:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=data["messages"],
                    tools=[schema],
                    tool_choice="required" if str(os.environ.get("TOOL_CHOICE", "required")) == "required" else "auto",
                    temperature=temperature,
                    max_tokens=2048,
                    n=1,
                    # reasoning_effort="high"
                )
                return response
        
        except Exception as e:
            # 修复：原来用同步 time.sleep(2)，在 async 函数里会阻塞整个事件循环，
            # 限流/报错时所有并发任务被一起拖住 → 连锁超时 → 大批空轨迹。
            # 改为await asyncio.sleep + 指数退避（带上限）。
            last_err = e
            print(f"[local tool call] attempt {_attempt + 1}/{GEN_RETRY} failed: {e}")
            await asyncio.sleep(min(2 * (2 ** _attempt), 30))

    print(f"[local tool call] failed {GEN_RETRY} times, please check the model name and API key.")
    raise RuntimeError(f"!!! Local function_call failed {GEN_RETRY} times: {last_err} !!!")


def hash(data):
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


# 畸形工具调用兜底（salvage）——框架级，非某个 Gym 专属。
#
# 背景：本地开源模型（sglang qwen25 tool-call-parser，同样适用于 Qwen3 非
# coder 变体）有时会把工具调用退化成 Qwen 原生 `<tool_call>\n{"name": xxx,
# "arguments": {...}}\n</tool_call>` 纯文本写进 `message.content`，而不是走
# 结构化的 `message.tool_calls`。sglang 的 `parse_base_json` 要求 "name" 必须
# 精确匹配注册的工具名 "interact_with_env"，不匹配则整个调用被静默丢弃，
# 表现为 finish_reason="tool_calls" 但 tool_calls==[]。小模型（Qwen3-4B）
# 写长 payload（尤其代码）时会把 DSL 的 choice 枚举值（answer/search/...）
# 误当成函数名——exec100 实测 90 次最终交卷中 81 次依赖本兜底救回。
#
# 2026-08-20 起实现统一收口到 verl/tools/salvage.py（唯一事实来源），评测
# （本文件）与训练 rollout（sglang_rollout_customized.py）共享同一实现，
# 保证两侧口径一致；完整的根因分析、历史 bug 修复记录（arguments 裸字符串
# / 空字典两类死循环）与实测依赖度数据见该模块 docstring 及
# markdown/ColGym工具改造方案.md §10。此次收口同时把 Tau2Gym 的 transfer
# 与 TauGym 的 think 补入已知动作枚举（此前遗漏，畸形 transfer 调用救不回）。
# 注意：必须先把仓库根注入 sys.path[0] 再导入——userrl 环境里 pip 装了另一个
# verl（/root/ICLR/UserRL），若先 import 失败会把那个包缓存进 sys.modules，
# 之后的任何重试都会命中缓存继续失败（2026-08-20 实测踩坑）。
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from verl.tools.salvage import salvage_malformed_tool_call as _salvage_malformed_tool_call


# 连续重复同一 (choice, content) 达到该次数即判定为确定性死循环并提前中止
# （框架级防御，非 Tau2Gym 专属）。发现动机：审计 Tau2Gym 50 条真实评测时，
# 发现两条 completed=True 的轨迹里模型在 temperature=0 下对着完全相同的环境
# 报错反复输出一模一样的动作 11 次以上，直到耗尽 max_turns 才停——因为循环
# 本身没有抛异常，此前完全没有机制能检测到这种"看似跑完但纯属空转"的轨迹。
# 这类死循环一旦发生就是确定性的（相同输入 -> 相同输出），继续等它自己走出来
# 没有意义，唯一有效的办法是让 rollout() 的整段重试机制从头开始（此时用户模拟器
# 的应答等外部依赖有机会走出不同的路径）。
_STUCK_LOOP_REPEAT_THRESHOLD = 3


class _StuckLoopError(Exception):
    """检测到确定性死循环（连续 N 次输出完全相同的动作），主动中止本次尝试。"""
    pass


async def _rollout_once(data, client, function, temperature, max_turns, model_name):
    turn = 0
    rewards = []
    hash_id = hash(data)
    history = []
    json_data = copy.deepcopy(data)
    # 体验分（交互体验层）：由环境终局评出，这里单独采集用于评测指标
    experience = {"score": None, "breakdown": None}
    failure = None
    _last_action_key = None
    _repeat_count = 0

    try:
        env = await build_env(data, max_turns)
        while turn < max_turns:
            if "gemini" in model_name:
                response = await gen_response(client, data, function, temperature, model_name)
                # print(f"Model response: {response}")
                try:
                    json_args = response.candidates[0].content.parts[0].function_call.args
                    if isinstance(json_args, str):
                        json_args = json.loads(json_args)
                except Exception as e:
                    assert False, f"Invalid response (response without tool call detected): {response}"
            else:
                response = await gen_response(client, data, function, temperature, model_name)
                print(f"Model response: {response}")
                salvaged_this_turn = False
                try:
                    args = response.choices[0].message.tool_calls[0].function.arguments
                    if isinstance(args, str):
                        json_args = json.loads(args)
                    else:
                        json_args = args
                except Exception as e:
                    # 兜底救回：结构化 tool_calls 为空/缺失时，尝试从裸文本里抽取被
                    # sglang（qwen25 tool-call-parser）丢弃的畸形 <tool_call> 块
                    # （见 _salvage_malformed_tool_call 上方的详细说明）。
                    salvaged = _salvage_malformed_tool_call(
                        getattr(response.choices[0].message, "content", None)
                    )
                    if salvaged is not None:
                        print(f"[salvage] recovered malformed tool call -> {salvaged}")
                        json_args = salvaged
                        salvaged_this_turn = True
                    else:
                        assert False, f"Invalid response (response without tool call detected): {response}"

            assert "choice" in json_args and "content" in json_args, f"Invalid response: {args}"

            choice = json_args["choice"]
            # 修复：当模型把 `content` 直接作为 JSON 对象返回时（search / memory 都是结构化 JSON），
            # 解析后是 dict/list，若用 str() 会得到 Python repr 的单引号形式 {'aspect': 'flight'}，
            # 下游 json.loads 失败 → search 格式分与 memory 判分全部拿不到。统一序列化成合法 JSON。
            _raw_content = json_args["content"]
            if isinstance(_raw_content, (dict, list)):
                content = json.dumps(_raw_content, ensure_ascii=False)
            else:
                content = str(_raw_content)
            if choice == "interact" and not content.startswith("[interact]"):
                # 覆盖 TravelGym 与 TauGym 的 [interact]（TauGym Phase 2 已从 [action]
                # 改名为 interact，与 TravelGym 术语统一，两者共用这一分支）。
                formatted_action = "[interact] " + content
            elif choice == "answer" and not content.startswith("[answer]"):
                formatted_action = "[answer] " + content
            elif choice == "search" and not content.startswith("[search]"):
                formatted_action = "[search] " + content
            elif choice == "memory" and not content.startswith("[memory]"):
                # 修复：原先缺 memory 分支 → choice="memory" 走else 直接传裸content，
                # 环境无法识别动作类型，memory 判分全部作废（实测143/153 报格式错误）。
                formatted_action = "[memory] " + content
            elif choice == "finish" and not content.startswith("[finish]"):
                # TauGym 专属动作：Agent 主动结束 episode，content 通常为空。
                # 注意：Phase 2 起工具 schema 已移除 finish 选项，正常情况下不会
                # 被模型触发，这里仅作防御性兜底（保留兼容旧数据/手测场景）。
                formatted_action = "[finish]" if not content.strip() else "[finish] " + content
            else:
                formatted_action = content
            
            observation, reward, terminated, truncated, info = await asyncio.wait_for(
                env.step_async(formatted_action),
                timeout=STEP_TIMEOUT
            )
            feedback = observation["feedback"]

            if len(feedback) > 512 and choice == "search":
                output_feedback = feedback[:256] + "  ... ... " + feedback[-256:]
            else:
                output_feedback = feedback
            
            # 注意：只对**打印**做 round，rewards/history 里存的仍是原始精确值，
            # 避免影响奖励信号（0.1*1.0+0.2*1.0 = 0.30000000000000004 属IEEE754 固有表现）
            _reward_show = round(reward, 6) if isinstance(reward, (int, float)) else reward
            print(f"In {data['env_name']}, turn {turn}, action: {formatted_action}, feedback: {output_feedback}, reward: {_reward_show}")
            rewards.append(reward)

            history.append({
                "turn": turn,
                "choice": choice,
                "content": content,
                "feedback": feedback,
                "reward": reward,
            })

            json_data["messages"].append({
                "role": "assistant",
                "content": {"name": "interact_with_env", "arguments": json_args}
            })
            json_data["messages"].append({
                "role": "tool",
                "content": feedback
            })

            # ---- 确定性死循环检测（防御性，见函数外的 _StuckLoopError 说明）----
            _action_key = (choice, content)
            if _action_key == _last_action_key:
                _repeat_count += 1
            else:
                _repeat_count = 1
                _last_action_key = _action_key
            if _repeat_count >= _STUCK_LOOP_REPEAT_THRESHOLD:
                raise _StuckLoopError(
                    f"Detected {_repeat_count} consecutive identical actions "
                    f"(choice={choice!r}, content={content[:150]!r}); "
                    f"aborting this attempt instead of burning the remaining turn budget."
                )

            if terminated or truncated:
                break

            if "gpt" in model_name:
                tool_call = response.choices[0].message.tool_calls[0]
                content = response.choices[0].message.content
                data["messages"].append({"role": "assistant", "tool_calls": [tool_call], "content": content})
                data["messages"].append({"role": "tool", "tool_call_id": tool_call.id, "content": feedback})
            elif "gemini" in model_name:
                tool_call = response.candidates[0].content.parts[0].function_call
                function_response_part = types.Part.from_function_response(name=tool_call.name, response={"result": feedback})
                response_content = types.Content(role="user", parts=[function_response_part])
                data["messages"].append({"role": "assistant", "content": response.candidates[0].content})
                data["messages"].append({"role": "tool", "content": response_content})
            else:
                if salvaged_this_turn:
                    # 救回路径：模型实际没有产出结构化 tool_calls，真实生成内容就是那段
                    # 包含 <tool_call>...</tool_call> 的纯文本。原样存回对话历史（不伪造
                    # 一个 OpenAI 风格的 tool_calls 字段），让模型在后续轮次里能看到自己
                    # 上一轮实际说了什么，行为与真实生成保持一致。
                    try:
                        reasoning_content = response.choices[0].message.reasoning_content
                        reasoning_content = "" if not reasoning_content else "<think>" + reasoning_content + "</think>"
                    except Exception:
                        reasoning_content = ""
                    raw_content = getattr(response.choices[0].message, "content", None) or ""
                    data["messages"].append({"role": "assistant", "content": reasoning_content + raw_content})
                    data["messages"].append({"role": "tool", "content": feedback})
                    turn += 1
                    continue
                tool_call = response.choices[0].message.tool_calls[0]
                try:
                    content = response.choices[0].message.content
                    content = "" if not content else content
                except:
                    content = ""
                # Add this for reasoning models like qwen3
                try:
                    reasoning_content = response.choices[0].message.reasoning_content
                    reasoning_content = "" if not reasoning_content else "<think>" + reasoning_content + "</think>"
                except:
                    reasoning_content = ""
                final_content = reasoning_content + content
                data["messages"].append({"role": "assistant", "tool_calls": [tool_call], "content": final_content})
                data["messages"].append({"role": "tool", "content": feedback})
            turn += 1

        # ---- 采集环境终局体验分（交互体验层）----
        experience["score"] = getattr(env, "experience_score", None)
        experience["breakdown"] = getattr(env, "experience_breakdown", None)
        # ---- 采集 tau-bench 原生任务完成分（与画像层严格分开，避免混进 reward 里，
        #      详见 markdown/TauGym迁移设计.md §5）----
        task_reward = getattr(env, "task_reward", None)
        total_reward = rewards
        return {"hash_id": hash_id, "reward": total_reward, "history": history,
                "data": json_data, "experience": experience, "failure": None,
                "completed": True, "task_reward": task_reward}

    except asyncio.TimeoutError:
        print(f"==================== [local] rollout timeout !!! ====================")
        failure = "timeout"
    except Exception as e:
        print(f"==================== [local] rollout failed: {e} ====================")
        # 修复：此前截断到 200 字符会把 AssertionError 里最关键的调试信息（模型的
        # 完整 message.content/reasoning_content）切掉，只留下 ChatCompletion 对象
        # 的开头样板字段，导致落盘的 failure 原因基本没有排障价值。放宽到 4000 字符。
        failure = f"error: {type(e).__name__}: {str(e)[:4000]}"

    # 失败路径：尽量保留已跑出的部分结果 + 失败原因（供上层决定是否重试）
    task_reward = None
    try:
        experience["score"] = getattr(env, "experience_score", None)
        experience["breakdown"] = getattr(env, "experience_breakdown", None)
        task_reward = getattr(env, "task_reward", None)
    except Exception:
        pass
    total_reward = rewards if len(rewards) > 0 else [0]
    return {"hash_id": hash_id, "reward": total_reward, "history": history,
            "data": json_data, "experience": experience, "failure": failure,
            "completed": False, "task_reward": task_reward}


async def rollout(data, client, function, temperature, max_turns, model_name):
    """带轨迹级重试的 rollout。

    原实现：任何一步抛异常/超时就直接丢弃整条轨迹，限流场景下产生大量空轨迹
    （实测 175/471 = 37% history为空、reward=[0]，把指标严重拉低）。
    现在：失败后整条重试 ROLLOUT_RETRY 次（异步退避）；优先返回"跑完"的结果，
    若始终失败则返回历史最长的那次尝试（尽量保留部分信息）。
    """
    best = None
    for attempt in range(ROLLOUT_RETRY + 1):
        # 每次尝试都用干净的数据副本，避免上次失败残留的 messages 污染上下文
        result = await _rollout_once(copy.deepcopy(data), client, function,
                                     temperature, max_turns, model_name)
        if result.get("completed"):
            if attempt > 0:
                print(f"[rollout] recovered on retry {attempt}")
            return result
        # 保留信息量最大的一次（history 最长）
        if best is None or len(result.get("history") or []) > len(best.get("history") or []):
            best = result
        if attempt < ROLLOUT_RETRY:
            wait = min(5 * (2 ** attempt), 60)
            print(f"[rollout] attempt {attempt + 1}/{ROLLOUT_RETRY + 1} failed "
                  f"({result.get('failure')}), retrying in {wait}s ...")
            await asyncio.sleep(wait)
    print(f"[rollout] give up after {ROLLOUT_RETRY + 1} attempts: {best.get('failure')}")
    return best


async def post_process_results(results, reward_cache, env, pass_k):
    if "travel" in env:
        results[env][str(pass_k)] = {}
        number_of_1 = []
        number_of_08 = []
        micro_avg = []
        micro_max = []
        # ---- 交互体验层指标（IRA-RL 改进）----
        exp_scores = []            # 体验总分（0~1.0）
        exp_attr = {"tone": [], "verbosity": [], "address": [], "jargon": []}
        no_ask_bonus = []          # 未主动追问画像的加分（0 / 0.2）
        n_completed = 0
        n_total = 0
        # ---- 用户模拟器健康度：统计 interact 拿到"兜底文本"的比例 ----
        # 该文本是用户模拟器彻底失败时的最终fallback。占比高说明用户模拟器
        # 实际未工作（如代理未启动），此时澄清奖励/体验分全部作废，指标无意义。
        _SIM_FALLBACK = "I'm sorry, I'm not sure how to respond to your latest utterance"
        n_interact = 0
        n_interact_fallback = 0

        def _count_close(xs, target, tol=1e-6):
            """带容差的计数。

            原实现用 `turn_scores.count(1.0)` / `.count(0.8)` 做**精确浮点相等**比较。
            当前恰好安全（best=1.0 / correct=0.8 是直接赋值的常量，且默认
            reward_scale=1.0、step_penalty=0.0，运算不改变精确值）。
            但这非常脆弱：一旦有人设了 reward_scale/step_penalty（例如 0.8 变成
            0.7999999999999999），count() 会**全部漏计**，指标静默变 0 而难以察觉。
            故改为容差比较，行为等价但不再依赖浮点精确性。
            """
            return sum(1 for x in xs if isinstance(x, (int, float)) and abs(x - target) < tol)

        for hash_id in reward_cache[env]:
            rec = reward_cache[env][hash_id]
            turn_scores = rec["reward"][-1]
            number_of_1.append(_count_close(turn_scores, 1.0)) # best choice
            number_of_08.append(_count_close(turn_scores, 0.8)) # correct choice
            micro_avg.append(sum(turn_scores) / len(turn_scores) if len(turn_scores) > 0 else 0)
            micro_max.append(max(turn_scores) if len(turn_scores) > 0 else 0)
            # 完成率：轨迹是否正常跑完（非超时/异常）
            n_total += 1
            comp = rec.get("completed")
            if isinstance(comp, list):
                comp = comp[-1] if comp else None
            if comp:
                n_completed += 1
            # 用户模拟器健康度：扫描该轨迹里interact 的 feedback
            _h = rec.get("history") or []
            _h = _h[-1] if _h else []
            for _t in (_h or []):
                if isinstance(_t, dict) and _t.get("choice") == "interact":
                    n_interact += 1
                    if _SIM_FALLBACK in str(_t.get("feedback") or ""):
                        n_interact_fallback += 1
            # 体验分：只统计真正评出分的轨迹（失败/未启用画像的为 None，不计入均值）
            exp_list = rec.get("experience")
            exp = exp_list[-1] if isinstance(exp_list, list) and exp_list else exp_list
            if isinstance(exp, dict) and exp.get("score") is not None:
                exp_scores.append(float(exp["score"]))
                bd = exp.get("breakdown") or {}
                for a in exp_attr:
                    if isinstance(bd.get(a), (int, float)):
                        exp_attr[a].append(float(bd[a]))
                if isinstance(bd.get("no_ask_bonus"), (int, float)):
                    no_ask_bonus.append(float(bd["no_ask_bonus"]))

        def _mean(xs):
            return (sum(xs) / len(xs)) if len(xs) > 0 else 0.0

        results[env][str(pass_k)]["micro_avg"] = _mean(micro_avg)
        results[env][str(pass_k)]["micro_max"] = _mean(micro_max)
        results[env][str(pass_k)]["avg_number_of_08"] = _mean(number_of_08)
        results[env][str(pass_k)]["avg_number_of_1"] = _mean(number_of_1)
        # 完成率（诊断用：过低说明并发/限流导致大量轨迹失败，指标不可信）
        results[env][str(pass_k)]["completion_rate"] = (n_completed / n_total) if n_total else 0.0
        results[env][str(pass_k)]["n_completed"] = n_completed
        results[env][str(pass_k)]["n_total"] = n_total
        # 用户体验指标
        results[env][str(pass_k)]["experience_avg"] = _mean(exp_scores)
        results[env][str(pass_k)]["experience_n"] = len(exp_scores)
        results[env][str(pass_k)]["experience_breakdown"] = {
            a: _mean(exp_attr[a]) for a in exp_attr
        }
        results[env][str(pass_k)]["experience_no_ask_bonus"] = _mean(no_ask_bonus)
        # asked_profile_rate：主动追问画像的比例（no_ask_bonus==0 即为追问过）
        results[env][str(pass_k)]["asked_profile_rate"] = (
            _mean([1.0 if b == 0 else 0.0 for b in no_ask_bonus]) if no_ask_bonus else 0.0
        )
        _r = results[env][str(pass_k)]
        #用户模拟器健康度（关键可信度指标）
        _fb_rate = (n_interact_fallback / n_interact) if n_interact else 0.0
        _r["user_sim_fallback_rate"] = _fb_rate
        _r["n_interact"] = n_interact
        _r["n_interact_fallback"] = n_interact_fallback
        print(f"\n ######### Pass {pass_k} reward: {_r['micro_max']} ######### ")
        print(f" ######### Pass {pass_k} experience: {_r['experience_avg']:.4f} "
              f"(n={_r['experience_n']}) | completion: {_r['completion_rate']:.2%} "
              f"({n_completed}/{n_total}) ######### ")
        if n_interact:
            print(f" ######### user_sim fallback: {_fb_rate:.2%} "
                  f"({n_interact_fallback}/{n_interact}) ######### ")
        #醒目告警：这两种情况说明本轮指标不可信
        if _fb_rate > 0.2:
            print("\n" + "!" * 78)
            print(f"!! 警告：用户模拟器兜底率 {_fb_rate:.1%} 过高 —— 用户模拟器很可能未正常工作！")
            print("!! 澄清奖励与体验分基本作废，本轮指标不可信。请检查 hy3代理/远端模拟器是否可用。")
            print("!" * 78 + "\n")
        if _r["experience_n"] == 0 and n_total > 0:
            print("\n" + "!" * 78)
            print("!! 警告：没有任何轨迹拿到体验分（全部 judge_failed）——打分模型不可用！")
            print("!" * 78 + "\n")
        print()
    elif env in ("tau", "tau2"):
        # ---- TauGym/Tau2Gym 专属统计----
        # 原生任务完成分与画像层（[memory] ±reward / 终局体验分，Phase 2 才有）
        # 严格分开统计，避免混进同一个 reward 数值后无法判断"分是从哪来的"
        # （详见 markdown/TauGym迁移设计.md §5 的风险提示）。
        # 注意：tau（tau-bench）的任务完成分是稀疏 0/1；tau2（tau2-bench）是连续值
        # （db_check+action_checks+env_assertions 组合，落在 [0,1]），字段名沿用
        # task_success_rate 不变，但对 tau2 而言语义是"平均任务完成度"而非严格二值成功率。
        results[env][str(pass_k)] = {}
        task_success = []          # tau-bench 原生完成分（0/1），只统计真正结算过的
        micro_avg = []              # 总 reward（含画像层）均值，仅供参考，不是任务成功率
        micro_max = []
        n_completed = 0
        n_total = 0
        exp_scores = []
        exp_attr = {"tone": [], "verbosity": [], "address": [], "jargon": []}
        no_ask_bonus = []
        mem_correct = 0             # [memory] 动作拿到正分的次数（含改对已solved后重复改判定为0的情况不计入）
        mem_wrong = 0                # [memory] 动作拿到负分的次数
        mem_opportunities = 0        # 有可改属性（missing/drift）的轨迹数
        mem_solved = 0                # 上述轨迹中，最终把可改属性改对过的数量

        for hash_id in reward_cache[env]:
            rec = reward_cache[env][hash_id]
            turn_scores = rec["reward"][-1] if rec.get("reward") else []
            micro_avg.append(sum(turn_scores) / len(turn_scores) if len(turn_scores) > 0 else 0)
            micro_max.append(max(turn_scores) if len(turn_scores) > 0 else 0)

            n_total += 1
            comp = rec.get("completed")
            comp = comp[-1] if isinstance(comp, list) and comp else comp
            if comp:
                n_completed += 1

            tr_list = rec.get("task_reward")
            tr = tr_list[-1] if isinstance(tr_list, list) and tr_list else tr_list
            if isinstance(tr, (int, float)):
                task_success.append(float(tr))

            exp_list = rec.get("experience")
            exp = exp_list[-1] if isinstance(exp_list, list) and exp_list else exp_list
            if isinstance(exp, dict) and exp.get("score") is not None:
                exp_scores.append(float(exp["score"]))
                bd = exp.get("breakdown") or {}
                for a in exp_attr:
                    if isinstance(bd.get(a), (int, float)):
                        exp_attr[a].append(float(bd[a]))
                if isinstance(bd.get("no_ask_bonus"), (int, float)):
                    no_ask_bonus.append(float(bd["no_ask_bonus"]))

            # memory 相关统计：从 history（每轮 choice+reward）+ data（含 profile_meta）里提取
            h_list = rec.get("history")
            h = h_list[-1] if isinstance(h_list, list) and h_list else h_list
            d_list = rec.get("data")
            d = d_list[-1] if isinstance(d_list, list) and d_list else d_list
            profile_meta = (d or {}).get("profile_meta") or {}
            affected = profile_meta.get("affected_attribute")
            solved_this = False
            for t in (h or []):
                if isinstance(t, dict) and t.get("choice") == "memory":
                    rwd = t.get("reward")
                    if isinstance(rwd, (int, float)):
                        if rwd > 0:
                            mem_correct += 1
                            solved_this = True
                        elif rwd < 0:
                            mem_wrong += 1
            if affected is not None:
                mem_opportunities += 1
                if solved_this:
                    mem_solved += 1

        def _mean(xs):
            return (sum(xs) / len(xs)) if len(xs) > 0 else 0.0

        r = results[env][str(pass_k)]
        # ---- 任务完成度（tau-bench 原生，最重要的一组数字）----
        r["task_success_rate"] = _mean(task_success)
        r["task_success_n"] = len(task_success)
        r["completion_rate"] = (n_completed / n_total) if n_total else 0.0
        r["n_completed"] = n_completed
        r["n_total"] = n_total
        # ---- 画像层：交互体验分 ----
        r["experience_avg"] = _mean(exp_scores)
        r["experience_n"] = len(exp_scores)
        r["experience_breakdown"] = {a: _mean(exp_attr[a]) for a in exp_attr}
        r["experience_no_ask_bonus"] = _mean(no_ask_bonus)
        r["asked_profile_rate"] = (
            _mean([1.0 if b == 0 else 0.0 for b in no_ask_bonus]) if no_ask_bonus else 0.0
        )
        # ---- 画像层：[memory] 动作统计 ----
        r["memory_correct_count"] = mem_correct
        r["memory_wrong_count"] = mem_wrong
        r["memory_opportunities"] = mem_opportunities
        r["memory_solve_rate"] = (mem_solved / mem_opportunities) if mem_opportunities else 0.0
        # ---- 总 reward（含画像层叠加），仅供参考，不能当作任务成功率看 ----
        r["micro_avg"] = _mean(micro_avg)
        r["micro_max"] = _mean(micro_max)

        print(f"\n ######### Pass {pass_k} task_success_rate: {r['task_success_rate']:.4f} "
              f"(n={r['task_success_n']}/{n_total}) ######### ")
        print(f" ######### Pass {pass_k} experience_avg: {r['experience_avg']:.4f} (n={r['experience_n']}) "
              f"| memory_solve_rate: {r['memory_solve_rate']:.2%} ({mem_solved}/{mem_opportunities}) "
              f"| memory correct/wrong: {mem_correct}/{mem_wrong} "
              f"| completion: {r['completion_rate']:.2%} ({n_completed}/{n_total}) ######### ")
        print(f" ######### (参考) 总reward均值 micro_avg={r['micro_avg']:.4f} micro_max={r['micro_max']:.4f} "
              f"—— 含画像层叠加，不是任务成功率 ######### \n")
    else: # env in ["turtle", "telepathy", "intention", "persuasion", etc.]
        results[env][str(pass_k)] = {}
        micro_avg = []
        for hash_id in reward_cache[env]:
            all_rewards = reward_cache[env][hash_id]["reward"]
            all_rewards = [sum(r) if isinstance(r, list) else r for r in all_rewards]
            micro_avg.append(sum(all_rewards) / len(all_rewards) if len(all_rewards) > 0 else 0)
        results[env][str(pass_k)]["micro_avg"] = sum(micro_avg) / len(micro_avg)
        micro_max = []
        for hash_id in reward_cache[env]:
            all_rewards = reward_cache[env][hash_id]["reward"]
            all_rewards = [sum(r) if isinstance(r, list) else r for r in all_rewards]
            micro_max.append(max(all_rewards) if len(all_rewards) > 0 else 0)
        results[env][str(pass_k)]["micro_max"] = sum(micro_max) / len(micro_max)
        print(f"\n ######### Pass {pass_k} reward: {results[env][str(pass_k)]['micro_max']} ######### \n")
    return results


async def limited_rollout(*args, **kwargs):
    async with semaphore:
        return await rollout(*args, **kwargs)
    

async def preflight_check(agent_base_url, agent_model, skip=False):
    """评测启动前的健康检查（fail-fast）。

    动机（真实事故）：hy3 代理曾因用错 python 解释器缺少 httpx 而未启动成功，
    但TravelGym 对用户模拟器失败做了层层兜底（最终返回
    "I'm sorry, I'm not sure how to respond..."），于是评测"看起来正常跑完了"、
    completion_rate 100%，却产出了完全无意义的指标（interact 196/196 全是兜底文本、
    体验评分 189/189 judge_failed）。这种**静默失效**比直接报错危险得多。

    因此在正式评测前，各发1 次真实探测：
      1) 用户模拟器（OPENAI_BASE_URL，即 hy3 代理/远端 32B）——必须能返回可解析 JSON；
      2) 被评测Agent（本地 sglang）——必须能正常返回。
    任一失败则直接退出，避免浪费数小时跑出废数据。
    """
    if skip:
        print("[preflight] skipped by --skip-preflight")
        return

    user_base = os.environ.get("OPENAI_BASE_URL", "")
    user_model = os.environ.get("USER_MODEL_NAME", "gpt-4o")
    print(f"[preflight] checking USER SIMULATOR: model={user_model} base_url={user_base}")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gyms", "TravelGym"))
        from travelgym.env.prompt_async import async_model_call
        mc = {
            "api_key": os.environ.get("OPENAI_API_KEY", "dummy"),
            "base_url": user_base,
            "model_name": user_model,
            "temperature": 0.0,
            "max_tokens": 256,
            "timeout": float(os.environ.get("USER_SIM_TIMEOUT", 150)),
        }
        probe = await async_model_call(
            'You are a health-check endpoint. Output STRICT JSON only: {"ok": true}',
            'Reply exactly {"ok": true}', mc)
        if not isinstance(probe, dict):
            raise RuntimeError(
                "user simulator returned unparsable/None response. "
                "常见原因：hy3 代理未启动成功（如用错python 解释器导致 ModuleNotFoundError: httpx）、"
                "端口未监听、或 OPENAI_BASE_URL 配置错误。")
        print(f"[preflight] USER SIMULATOR OK -> {probe}")
    except Exception as e:
        print("\n" + "=" * 78)
        print("[preflight] FATAL: 用户模拟器不可用，评测已中止。")
        print(f"  原因: {e}")
        print("  若继续跑，TravelGym 会对每次 interact 返回兜底文本")
        print('("I\'m sorry, I\'m not sure how to respond...")，澄清奖励与体验分全部作废，')
        print("  但completion_rate 仍会显示 100% —— 产出的指标完全无意义。")
        print("  排查：")
        print("    1) 确认代理已用正确解释器启动："
              " /opt/conda/envs/userrl/bin/python eval/hy3_proxy.py")
        print("    2) 确认端口在监听：ss -ltnp | grep 8600")
        print("    3) 确认 OPENAI_BASE_URL / USER_MODEL_NAME 正确")
        print("=" * 78 + "\n")
        sys.exit(2)

    print(f"[preflight] checking AGENT: model={agent_model} base_url={agent_base_url}")
    try:
        probe_client = AsyncOpenAI(api_key="dummy", base_url=agent_base_url)
        resp = await probe_client.chat.completions.create(
            model=agent_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=8, temperature=0, timeout=120)
        _ = resp.choices[0].message
        print("[preflight] AGENT OK")
    except Exception as e:
        print("\n" + "=" * 78)
        print("[preflight] FATAL: 被评测 Agent 不可用，评测已中止。")
        print(f"  原因: {e}")
        print(f"  排查：确认 sglang 已在 {agent_base_url} 启动"
              " (bash eval/host_qwen3_4b_sglang.sh)，且 --model_name 与 SERVED_NAME 一致。")
        print("=" * 78 + "\n")
        sys.exit(2)


async def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--model_name", type=str, default="Qwen2.5-7B-Instruct")
    arg_parser.add_argument("--port", type=int, default=8000)
    arg_parser.add_argument("--max_turns", type=int, default=8)
    arg_parser.add_argument("--pass_k", type=int, nargs="+", default=[1])
    arg_parser.add_argument("--temperature", type=float, default=1.0)
    arg_parser.add_argument("--envs", type=str, nargs="+", default=["travel22", "travel33", "travel44"])
    arg_parser.add_argument("--save_name", type=str, default="results")
    arg_parser.add_argument("--limit", type=int, default=0, help="Limit number of tasks per env (0 = all). Useful for smoke tests under QPM limits.")
    arg_parser.add_argument("--shuffle", type=int, default=0,
                            help="Random seed to shuffle tasks BEFORE --limit sampling (0 = keep dataset order). "
                                 "Makes sampled subsets reproducible: same seed -> same subset.")
    arg_parser.add_argument("--skip-preflight", action="store_true",
                            help="跳过启动前的用户模拟器/Agent 健康检查（不建议）")

    args = arg_parser.parse_args()

    print(args)

    if "gpt" in args.model_name and "gpt-oss" not in args.model_name:
        client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url="https://api.openai.com/v1")
    elif "gemini" in args.model_name:
        client = Client(api_key=os.environ["GENAI_API_KEY"])
    else:
        base_url = f"http://localhost:{args.port}/v1"
        client = AsyncOpenAI(api_key="dummy", base_url=base_url)

    # ---- 启动前健康检查：避免用户模拟器静默失效导致整轮评测产出废数据 ----
    await preflight_check(f"http://localhost:{args.port}/v1", args.model_name,
                          skip=args.skip_preflight)

    # 工具 schema 按 env 名动态选择：TravelGym 系（interact/answer/search/memory）与
    # TauGym（search/interact/answer/memory）、Tau2Gym（search/interact/answer，无
    # memory/finish）的 choice 枚举不同，不能共用一份 schema。
    # 默认沿用原 interact_tool.yaml，保证已有 TravelGym 评测行为不受任何影响。
    _default_function = yaml.safe_load(open(f"{PROJECT_ROOT}/schema/interact_tool.yaml", "r"))["tool_schema"]
    _tau_function = yaml.safe_load(open(f"{PROJECT_ROOT}/schema/interact_tool_tau.yaml", "r"))["tool_schema"]
    _tau2_function = yaml.safe_load(open(f"{PROJECT_ROOT}/schema/interact_tool_tau2.yaml", "r"))["tool_schema"]
    _colbench_function = yaml.safe_load(open(f"{PROJECT_ROOT}/schema/interact_tool_colbench.yaml", "r"))["tool_schema"]
    function = _default_function

    if os.path.exists(f"{PROJECT_ROOT}/{args.save_name}_results.json"):
        results = json.load(open(f"{PROJECT_ROOT}/{args.save_name}_results.json", "r"))
    else:
        results = {}
    if os.path.exists(f"{PROJECT_ROOT}/{args.save_name}_reward_cache.json"):
        reward_cache = json.load(open(f"{PROJECT_ROOT}/{args.save_name}_reward_cache.json", "r"))
    else:
        reward_cache = {}
    
    for env in args.envs:
        print(f"Evaluating {env}...")
        # 按 env 名选择对应的 choice 枚举 schema（tau 用 [search/interact/answer/memory]，
        # tau2 用 [search/interact/answer/memory]，colbench 用 [search/interact/answer]，
        # 其余保持原有 [interact/answer/search/memory] 不变）。
        if env == "tau":
            function = _tau_function
        elif env == "tau2":
            function = _tau2_function
        elif env == "colbench":
            function = _colbench_function
        else:
            function = _default_function
        data = await load_data(env)
        # 先按种子洗牌再切前 N 条：同一 seed 可复现同一子集（配合 --limit 随机抽样）
        if args.shuffle:
            import random as _random
            _random.Random(args.shuffle).shuffle(data)
            print(f"[smoke] env {env}: shuffled with seed {args.shuffle}")
        if args.limit and args.limit > 0:
            data = data[: args.limit]
            print(f"[smoke] env {env}: limited to {len(data)} task(s)")
        if env not in results:
            results[env] = {}
        if env not in reward_cache:
            reward_cache[env] = {}
        
        for pass_k in args.pass_k:
            if str(pass_k) in results[env]:
                print(f"Pass {pass_k} already evaluated, skipping...")
                continue

            reqs = []
            # use limited rollout to avoid getting stuck
            for d in data:
                data_id = hash(d)
                existing_number = len(reward_cache[env][data_id]["reward"]) if data_id in reward_cache[env] else 0
                needed_number = max(0, pass_k - existing_number)
                if needed_number == 0:
                    print(f"Data {data_id} already has enough rollouts, skipping...")
                    continue
                for _ in range(needed_number):
                    reqs.append(
                        limited_rollout(copy.deepcopy(d), client, function, args.temperature, args.max_turns, args.model_name)
                    )

            save_dir = args.save_name.rsplit("/", 1)[0]
            if not os.path.exists(f"{PROJECT_ROOT}/{save_dir}"):
                os.makedirs(f"{PROJECT_ROOT}/{save_dir}")

            # Run rollouts and checkpoint after EACH one completes, so a long/slow
            # (e.g. QPM-limited) run is resumable and never loses all progress on crash.
            done_cnt = 0
            for coro in asyncio.as_completed(reqs):
                r = await coro
                hash_id = r["hash_id"]
                reward = r["reward"]
                history = r["history"]
                data = r["data"]
                post_processed_reward = reward # if "travel" in env else sum(reward)
                if hash_id not in reward_cache[env]:
                    reward_cache[env][hash_id] = {"history": [], "reward": [], "data": [],
                                                  "experience": [], "completed": [], "task_reward": [],
                                                  "failure": []}
                #兼容旧缓存文件（无experience/completed/task_reward/failure 键）
                reward_cache[env][hash_id].setdefault("experience", [])
                reward_cache[env][hash_id].setdefault("completed", [])
                reward_cache[env][hash_id].setdefault("task_reward", [])
                reward_cache[env][hash_id].setdefault("failure", [])
                reward_cache[env][hash_id]["history"].append(history)
                reward_cache[env][hash_id]["data"].append(data)
                reward_cache[env][hash_id]["reward"].append(post_processed_reward)
                # 交互体验层：记录体验分与轨迹是否正常完成
                reward_cache[env][hash_id]["experience"].append(r.get("experience"))
                reward_cache[env][hash_id]["completed"].append(bool(r.get("completed")))
                # tau-bench 原生任务完成分（与画像层严格分开统计）
                reward_cache[env][hash_id]["task_reward"].append(r.get("task_reward"))
                # 修复：此前 rollout() 返回的 failure 原因只在 stdout 打印，从未落盘，
                # 导致持久化的 reward_cache 里 completed=False 的轨迹永久丢失失败原因
                # （只能在跑评测时的实时日志里看一眼，评测跑完后就再也查不到了）。
                reward_cache[env][hash_id]["failure"].append(r.get("failure"))
                # incremental checkpoint of reward_cache
                with open(f"{PROJECT_ROOT}/{args.save_name}_reward_cache.json", "w") as f:
                    json.dump(reward_cache, f, indent=4)
                done_cnt += 1
                print(f"[progress] {env} pass{pass_k}: {done_cnt}/{len(reqs)} rollouts done")

            # Post-process the results
            results = await post_process_results(results, reward_cache, env, pass_k)

            with open(f"{PROJECT_ROOT}/{args.save_name}_results.json", "w") as f:
                json.dump(results, f, indent=4)
            with open(f"{PROJECT_ROOT}/{args.save_name}_reward_cache.json", "w") as f:
                json.dump(reward_cache, f, indent=4)
        

if __name__ == "__main__":
    asyncio.run(main())


    
    
    