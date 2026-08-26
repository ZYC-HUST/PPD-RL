# IRA-RL 详细文档

> 本项目是从 `ICLR/UserRL`（Salesforce UserRL，ICLR）拷贝的**最小实现**，仅保留 **TravelGym** 环境上的 **评测（eval）** 与 **GRPO 多轮 RL 训练** 两条链路，作为改进自有方法（IRA-RL）的 baseline。
>
> 本文档细致介绍：项目结构、核心概念、环境配置、训练、评测，以及排错与调优经验。
> 更完整的调试背景另见 `markdown/训练.md`、`markdown/评测.md`、`markdown/环境配置.md`。
> **代码版本管理（如何推送到 GitHub、长期免 token 配置）见 `markdown/Git推送.md`。**

---

## 目录

1. [项目概述与设计](#1-项目概述与设计)
2. [目录结构](#2-目录结构)
3. [核心概念](#3-核心概念)
4. [环境配置](#4-环境配置)
5. [自包含机制（PYTHONPATH）](#5-自包含机制pythonpath)
6. [RL 训练](#6-rl-训练)
7. [评测](#7-评测)
8. [关键参数速查](#8-关键参数速查)
9. [常见问题与排错](#9-常见问题与排错)
10. [如何在此基础上改进](#10-如何在此基础上改进)

---

## 1. 项目概述与设计

IRA-RL 用 **GRPO 多轮强化学习** 训练一个 **Agent 模型**（Qwen3-4B），让它在 **TravelGym** 环境中与"用户"和"数据库"多轮交互，逐步澄清用户偏好、检索、并给出推荐，以最大化环境奖励。

两条链路都涉及**两个模型角色**：

| 角色 | 用什么 | 在哪 | 谁调用 |
|---|---|---|---|
| **被训练/被评测 Agent** | Qwen3-4B | 本地 GPU（训练：sglang rollout + FSDP；评测：sglang serve） | verl / eval.py |
| **用户模拟器 / 评审** | 训练：H20 的 Qwen3-32B；评测：hy3 API | 远端 | 各 gym 内部（OpenAI SDK） |

**关键认知**：Agent 的多轮上下文在本地；用户模拟器由 gym 每步现构造 prompt 去远端调用。训练/评测的吞吐**主要受用户模拟器的调用速度限制**，而非本地 GPU 算力。

---

## 2. 目录结构

```
IRA-RL/
├── verl/                                   # 训练框架（GRPO 多轮 + sglang rollout），IRA-RL 自己的副本
│   ├── trainer/
│   │   ├── main_ppo.py                     # 训练入口（python -m verl.trainer.main_ppo）
│   │   ├── config/ppo_trainer.yaml         # 训练默认配置（被 grpo_multiturn.yaml 继承）
│   │   └── ppo/ray_trainer.py              # GRPO 多轮训练主循环（fit）
│   ├── workers/rollout/sglang_rollout/
│   │   ├── sglang_rollout_customized.py    # ★ sync rollout（含 tool-call parser 环境变量覆盖修复）
│   │   └── async_sglang_rollout_customized.py
│   └── tools/
│       ├── interact_tool.py                # ★ InteractTool：Agent 通过它与 env 交互（外层超时 120s）
│       └── env_manager.py                  # env_name → gym 的懒加载映射
├── gyms/TravelGym/                         # TravelGym 环境包
│   └── travelgym/
│       ├── config.py                       # ★ 环境配置（timeout=60、reward 权重等）
│       ├── env/travel_env.py               # TravelEnv：step/reset/reward
│       ├── env/prompts.py|prompt_async.py  # 用户模拟器/评审的 prompt 构造与调用
│       └── data/travelgym_data_*.json      # 8 个难度 tier 的场景数据（环境内容）
├── examples/sglang_multiturn/
│   ├── config/
│   │   ├── grpo_multiturn.yaml             # 训练配置（继承 ppo_trainer）
│   │   └── tool_config/interact_tool_config.yaml   # interact_with_env 工具 schema
│   └── train_travel.sh                     # ★ 训练入口脚本
├── eval/
│   ├── eval.py                             # ★ 评测主程序（增量落盘、断点续跑、--limit）
│   ├── analyze.py                          # 汇总各难度平均分
│   ├── hy3_proxy.py                        # ★ hy3 限流代理（QPM 限制 + 429 退避 + 并发）
│   ├── host_qwen3_4b_sglang.sh             # ★ 托管被评测 Agent（Qwen3-4B, :8500）
│   └── run_eval_travel.sh                  # ★ 评测入口脚本
├── data/
│   ├── travel{22,33,44,233,333,334,444,2222}_multiturn_onechoice/   # 8 难度 tier（train/test）
│   └── travelgym_full/                     # 论文口径完整集（train 925 / test 471）
├── plot_train_curve.py                     # 从 console 日志画学习曲线
├── setup.py / requirements.txt             # 包元数据（本项目走 PYTHONPATH，无需安装）
├── README.md                               # 速览
└── DOC.md                                  # 本文档
```

---

## 3. 核心概念

### 3.1 TravelGym 任务
Agent 要为用户规划旅行（如公寓 + 租车等多个"维度/aspect"）。每个维度有隐含偏好，Agent 需通过 `search`（查数据库）、`action`（问用户）、`answer`（推荐某个选项 ID）三类动作来完成。难度由数据集名的数字编码：
- **位数** = 需满足的维度数（要给几个 answer）；
- **每位数值** = 该维度的偏好难度。
- 例：`travel22`=2 维度（最简单）；`travel2222`=4 维度；`travel444`=3 维度但每维更难。

### 3.2 奖励（reward）
`gyms/TravelGym/travelgym/config.py` 中：
- `search_correct_reward`（正确检索）
- `preference_correct_reward`（正确澄清偏好）
- `choice_best_reward` / `choice_correct_reward`（推荐到最优/正确选项）
> 训练时 `env_manager` 对 TravelGym 设 `search_correct_reward=0.0`、`preference_correct_reward=0.8`（见 `env_manager._create_travelgym_environment`）。多维度任务的最高分可 >1（各维度累加）。

### 3.3 GRPO 多轮
- **rollout.n**（=8）：每个任务独立采样 8 条轨迹组成一组，用**组内奖励差异**估计优势（无需 critic）。**这是信号质量的关键，勿减**。
- **turn_level_method=Equalized**：把轨迹奖励平均分配到各轮。
- **trajectory_score_method=R2G**：reward-to-go 方式给轨迹打分（脚本里覆盖为 R2G；yaml 默认 Sum）。
- **gamma=0.8**：多轮折扣。

### 3.4 工具调用
Agent 每轮先写 `<think>...</think>`，再调用工具 `interact_with_env`（参数 `choice ∈ {search, action, answer}` + `content`）。rollout 用 sglang 的 `FunctionCallParser` 解析工具调用——**必须用 `qwen25` parser**，否则解析为空、env 不 step、reward 恒 0（详见 §9）。

---

## 4. 环境配置

IRA-RL 复用 UserRL 已搭好的 conda 环境 **`userrl`**（Python 3.12），核心依赖：

| 包 | 版本 | 说明 |
|---|---|---|
| torch | 2.8.0+cu128 | |
| sglang | 0.5.4.post1 | rollout / serve 引擎（安全版，规避低版本 RCE） |
| sgl-kernel | 0.3.16.post4 | |
| flashinfer | 0.4.1 | |
| flash-attn | 2.8.3.post1 | |
| transformers | 4.57.1 | |
| tensordict | 0.6.2 | |
| protobuf | 5.29.6 | **勿升到 7.x**（破坏 sglang/cutlass；tensorboard 用 2.19.0 兼容） |
| setuptools | 75.8.2 | **勿用 83+**（删了 pkg_resources） |

TravelGym 自身依赖（`gyms/TravelGym/setup.py`）：`gymnasium / numpy / openai / pyyaml`，均已在环境内。

**激活环境**：
```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate userrl
```

**必要的环境变量**（各脚本已内置，此处说明）：
- `SETUPTOOLS_USE_DISTUTILS=local`：py3.12 无 stdlib distutils，避免构建报错。
- `LD_LIBRARY_PATH` 前置 pip 的 CUDA 12.8 库：规避系统 CUDA 12.4 的符号冲突
  （`libc10_cuda.so: undefined symbol cudaGetDriverEntryPointByVersion`）。
- `SGLANG_TOOL_CALL_PARSER=qwen25`：见 §3.4 / §9。
- `no_proxy` 加入 `0.0.0.0,127.0.0.1,localhost`（+ H20 IP）：避免本地/内网请求走公司代理被拒。

> Agent 基础模型放在 `/dev/shm/Qwen3-4B`（若被清空需重新准备）。

### 4.1 大数据文件（Git 未纳入，需单独获取）

为控制仓库体积，以下大文件被 `.gitignore` 排除，**clone 后需手动补齐才能运行**：

| 内容 | 路径 | 体积 | 如何获取 |
|---|---|---|---|
| TravelGym 场景数据（8 个难度 JSON） | `gyms/TravelGym/travelgym/data/travelgym_data_*.json` | ~191M | 从上游 UserRL 拷贝：`cp /path/to/UserRL/gyms/TravelGym/travelgym/data/*.json gyms/TravelGym/travelgym/data/`，或从 UserRL 官方仓库下载 |
| Agent 基础模型 | `/dev/shm/Qwen3-4B` | ~7.6G | 从 HuggingFace 下载 `Qwen/Qwen3-4B` |
| 训练/评测产物 | `checkpoints/`、`outputs/`、`*.log` | — | 运行时自动生成，无需获取 |

> 说明：`data/*_multiturn_onechoice/*.parquet`（任务列表，仅 ~730K）**已随仓库入库**，无需额外获取；但它们引用的场景内容在上面的大 JSON 里，所以运行前必须补齐 JSON。

---

## 5. 自包含机制（PYTHONPATH）

UserRL 的 `verl` 和各 gym 是以 **editable 方式安装**在 `userrl` 环境里、指向 `UserRL/` 目录。为了让 IRA-RL **用自己的代码副本**（改动即时生效、且不影响 UserRL），本项目**不重新安装**，而是在所有运行脚本里前置 `PYTHONPATH`：

```bash
export PYTHONPATH="/root/ICLR/IRA-RL:/root/ICLR/IRA-RL/gyms/TravelGym:$PYTHONPATH"
```

原理：`PYTHONPATH` 的条目在 `sys.path` 中排在 site-packages 之前，因此 `import verl` / `import travelgym` 会优先命中 IRA-RL 的副本。已实测：设置后 `verl.__file__` / `travelgym.__file__` 均指向 `/root/ICLR/IRA-RL/...`；不设置则回落到 UserRL。

**含义**：
- 改 `IRA-RL/verl/**` 或 `IRA-RL/gyms/TravelGym/**` 立即生效（无需 `pip install`）。
- 与 UserRL 完全隔离、互不影响。
- 若你新开终端手动跑 Python，也需先 `export PYTHONPATH=...` 才会用到 IRA-RL 的副本。

---

## 6. RL 训练

### 6.1 前置
- 8×A100-40G 空闲；`/dev/shm/Qwen3-4B` 就位。
- 用户模拟器：远端 H20 的 Qwen3-32B（`http://29.77.193.240:8000/v1`）**在线**（TP=2×DP=4 配置，`--max-model-len 16384`）。

### 6.2 一键启动
```bash
cd /root/ICLR/IRA-RL
# 完整 TravelGym（train 925 / test 471），batch=64：
nohup env RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1 \
  bash examples/sglang_multiturn/train_travel.sh > train.log 2>&1 &
```

### 6.3 冒烟（快速验证链路）
```bash
TRAIN_FILES=$PWD/data/travel22_multiturn_onechoice/train.parquet \
VAL_FILES=$PWD/data/travel22_multiturn_onechoice/test.parquet \
  bash examples/sglang_multiturn/train_travel.sh \
  data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  trainer.total_training_steps=1
```

### 6.4 脚本做了什么（`train_travel.sh`）
1. 激活 `userrl` + 设 `PYTHONPATH`（自包含）+ CUDA 库前置修复；
2. 启动前自清理（`ray stop --force` + `pkill`，避免端口 EADDRINUSE 残留）；
3. 设用户模拟器（H20）、`SGLANG_TOOL_CALL_PARSER=qwen25`、`no_proxy`；
4. 跑 `python -m verl.trainer.main_ppo`，关键参数见 §8。
5. 可用环境变量覆盖：`MODEL_PATH` / `TRAIN_FILES` / `VAL_FILES`；命令行尾部可追加任意 hydra override（`$@`）。

### 6.5 监测
```bash
# 学习曲线（核心：critic/score/mean 是否随 step 抬头）
grep -E "step:[0-9]+ - global_seqlen" train.log | \
  grep -oE "training/global_step:[0-9.]+|critic/score/mean:[0-9.]+|critic/score/max:[0-9.]+|response_length/clip_ratio:[0-9.]+|timing_s/step:[0-9.]+" | paste - - - - -
# 用脚本出表格 + ASCII 曲线 + PNG
python plot_train_curve.py train.log --png curve.png
# 健康
echo "Executed=$(grep -c 'Turn .*: Executed' train.log)  Timeout=$(grep -c 'Request timed out' train.log)  OOM=$(grep -c 'OutOfMemory' train.log)"
```
判据：出现 `Turn X: Executed ... reward: 非零`、`critic/score/mean` 随 step 上升、`OOM=0`。

### 6.6 显存与稳定性要点（40G 卡）
- `gpu_memory_utilization=0.60`：hybrid engine 下 sglang KV 与训练争显存，0.6 给训练腾出峰值空间（曾在 0.70 时第 2 步 `update_actor` OOM）。
- `ppo_micro_batch_size_per_gpu=1`：训练更新的激活峰值减半（纯"时间换显存"，不改梯度数学、不影响结果）。
- **不要**设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`：与 sglang 的 TorchMemorySaver 不兼容，会启动即崩。
- 训练日志用 `trainer.logger=[console]`（不用 tensorboard，避免其文件 I/O 错误拖垮整个训练；曲线用 `plot_train_curve.py`）。

### 6.7 数据来源（复现论文口径）
- `data/travel{tier}_multiturn_onechoice/`：8 个难度 tier 各自的 train/test。
- `data/travelgym_full/`：**论文口径完整 TravelGym**——train 925（8 tier 各取 35% 合并）、test 471（8 tier 完整 test 合并）。

---

## 7. 评测

### 7.1 评测架构
- **被评测 Agent**：本地 `sglang serve` 托管 Qwen3-4B（:8500）。
- **用户模拟器 / 评审**：hy3 API，经本地限流代理 `:8600` 接入（QPM≤40）。

### 7.2 三步启动
```bash
cd /root/ICLR/IRA-RL
# 1) 起 hy3 限流代理（QPM=39，留余量）
HY3_QPM=39 nohup python eval/hy3_proxy.py > /tmp/hy3_proxy.log 2>&1 &
# 2) 起被评测 Agent（占 1 张 GPU）
CUDA_VISIBLE_DEVICES=0 bash eval/host_qwen3_4b_sglang.sh
# 3) 跑评测（8 个难度 tier 全量）
nohup bash eval/run_eval_travel.sh > eval_travel_full.log 2>&1 &
# 冒烟：
bash eval/run_eval_travel.sh --limit 2 --envs travel22
```

### 7.3 hy3 限流代理（`hy3_proxy.py`）
把 hy3 包装成 OpenAI 兼容端点，做全局限流：
- `HY3_QPM`（默认 38，<40 留余量）→ 最小发起间隔 `60/QPM` 秒；
- **只把"发起间隔"串行化**，网络调用并发在途——否则会被 hy3 单次延迟卡成串行、达不到目标 QPM；
- 429 指数退避重试。
- 可用环境变量：`HY3_QPM / HY3_PROXY_PORT(8600) / HY3_API_KEY / HY3_BASE_URL / HY3_TIMEOUT / HY3_MAX_RETRIES`。

### 7.4 eval.py 要点
- `--envs`：要评测的环境，如 `travel22 travel33 ... travel2222`（本项目脚本默认这 8 个）。
- `--limit N`：每个 env 只跑前 N 条（0=全部），冒烟/抽样用。
- `--pass_k`：pass@k（默认 1）。`--max_turns 16`、`--temperature 0`。
- **数据读取**：从 `{PROJECT_ROOT}/../data/{env}_multiturn_onechoice/test.parquet` 取任务列表与 `gold` id，交给对应 gym 构建环境（gym 用其内部 JSON 加载场景内容）。
- **增量落盘 + 断点续跑**：每完成一条即写 `{save_name}_reward_cache.json`；每个 env/pass 完成写 `{save_name}_results.json`。中断后重跑会跳过已完成的（`Pass k already evaluated, skipping`）。
- 输出目录由 `--save_name`（如 `outputs/results_ira_travel_full`）决定。

### 7.5 结果指标
`post_process_results` 对每个 env 汇总：
- `micro_avg`：平均 reward；
- `micro_max`：pass@k 内取每题最好一次的平均（脚本打印的 `Pass k reward` 即 `micro_max`）；
- `avg_number_of_08` / `avg_number_of_1`：达到 0.8 / 1.0 的比例（TravelGym）。

汇总全部难度：
```bash
cd /root/ICLR/IRA-RL/eval && python analyze.py     # 读 outputs/*_reward_cache.json
```

### 7.6 规模与耗时
完整 TravelGym test = 471 任务 × 8 难度，多轮交互 → 约数千次 hy3 调用；40 QPM 下约 **1.5-3 小时**。想快速看趋势可 `--limit 20`。

---

## 8. 关键参数速查

**训练（`train_travel.sh`）**
| 参数 | 值 | 含义 |
|---|---|---|
| `data.train_batch_size` | 64 | 每步任务数（×n=512 轨迹）；大稳小快，总吞吐由用户模拟器封顶 |
| `actor.ppo_mini_batch_size` | 32 | 一次优化器更新的样本数 |
| `actor.ppo_micro_batch_size_per_gpu` | 1 | 单卡前反向粒度（梯度累积，不改数学，防 OOM） |
| `rollout.n` | 8 | GRPO 组大小，**勿减** |
| `rollout.gpu_memory_utilization` | 0.60 | sglang KV 显存占比（防训练 OOM） |
| `rollout.multi_turn.max_turns` | 16 | 每条对话最多轮数 |
| `data.max_prompt_length / max_response_length` | 1152 / 8192 | 输入/输出上限（注意 clip_ratio 偏高） |
| `algorithm.gamma` | 0.8 | 多轮折扣 |
| `turn_level_method / trajectory_score_method` | Equalized / R2G | 论文最佳 |
| `actor.optim.lr` | 1e-6 | 学习率 |
| `trainer.total_epochs / save_freq / test_freq` | 3 / 10 / -1 | 轮数/存档/内联验证 |

**评测（`run_eval_travel.sh` / `eval.py`）**
| 参数 | 值 | 含义 |
|---|---|---|
| `USER_MODEL_NAME` | hy3 | 用户模拟器模型名 |
| `OPENAI_BASE_URL` | http://localhost:8600/v1 | 指向 hy3 代理 |
| `MAX_WORKER_NUM` | 40 | 评测并发 worker |
| `--max_turns / --temperature / --pass_k` | 16 / 0 / 1 | |

---

## 9. 常见问题与排错

| 现象 | 根因 | 解决 |
|---|---|---|
| **reward 恒为 0**，日志只有 `Created conversation`、无 `Turn X: Executed` | tool-call parser 自动探测在 Qwen3 上误选 `glm`，解析工具调用为空 | `export SGLANG_TOOL_CALL_PARSER=qwen25`（sync/async rollout 均已加环境变量覆盖） |
| `libc10_cuda.so: undefined symbol cudaGetDriverEntryPointByVersion` | 系统 CUDA 12.4 与 pip CUDA 12.8 符号冲突 | 脚本已前置 pip CUDA 12.8 库到 `LD_LIBRARY_PATH` |
| `EADDRINUSE port 30xxx` | 上次残留进程占分布式端口 | 脚本启动前 `ray stop --force` + `pkill` |
| 第 2 步 `update_actor` OOM | KV 占用高、长序列激活峰值大 | `gpu_memory_utilization=0.60` + `ppo_micro_batch_size_per_gpu=1` |
| 启动即崩 `TorchMemorySaver ... expandable_segments is not supported` | 与 sglang 省显存机制不兼容 | **不要**设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 训练写 tensorboard 时 `FileNotFoundError` 拖垮训练 | tensorboard 文件 I/O 脆弱 | 用 `trainer.logger=[console]`，曲线用 `plot_train_curve.py` |
| 大量 `Request timed out` | 用户模拟器慢/超时阈值太短 | 已把 gym `timeout` 调到 60s、`InteractTool` 外层 120s；训练用扩容后的 H20 |
| eval host 报 `No module named 'sglang'` | host 脚本未激活 conda | `host_qwen3_4b_sglang.sh` 已内置 `conda activate userrl` |
| sglang serve 启动即退 | 代理污染 warmup（`0.0.0.0` 未绕过） | 脚本已 `no_proxy` 加环回 + `unset *_proxy` |
| hy3 偶发 429 | QPM 贴边 | 代理有退避重试；如频繁把 `HY3_QPM` 降到 36 |
| `import verl` 报 `No module named pandas` | 用了 base 环境 | 先 `conda activate userrl` |

---

## 10. 如何在此基础上改进

因为是 PYTHONPATH 自包含，直接改 IRA-RL 的副本即可、无需重装：

- **改 GRPO / 优势 / reward 归一**：`verl/trainer/ppo/ray_trainer.py`（`fit` 主循环、advantage 计算）、`verl/workers/rollout/sglang_rollout/sglang_rollout_customized.py`（多轮 rollout、轮级 reward 分配）。
- **改环境奖励 / 交互逻辑**：`gyms/TravelGym/travelgym/env/travel_env.py`、`config.py`（reward 权重）、`env/prompts.py`（用户模拟器/评审 prompt）。
- **改工具接口**：`verl/tools/interact_tool.py`、`examples/sglang_multiturn/config/tool_config/interact_tool_config.yaml`。
- **改训练超参**：`examples/sglang_multiturn/train_travel.sh` 或命令行 hydra override。

建议改动流程：先用 §6.3 冒烟（travel22 + 小 batch + 限步）快速验证不报错、reward 非零，再用 `travelgym_full` + batch=64 正式跑；评测用 §7 对比 baseline 与你的方法在 8 个难度上的 `micro_max`。

---

## 附：验证状态

- ✅ **导入/数据/环境**：verl+travelgym 均来自 IRA-RL；travel22 数据加载；TravelGym 环境创建成功。
- ✅ **训练**：初始化→建 TravelGym 环境→多轮 env 交互（Executed）→生成，全用 IRA-RL 自身代码，无报错、Timeout=0。
- ✅ **评测**：travel22 `--limit 1` 端到端跑通，`Pass 1 reward: 0.2`；hy3 QPM=39 通路正常。
