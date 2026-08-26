"""绘制 IRA-RL 训练曲线。

用法：
    python eval/plot_train_curves.py <train.log> <out.png>

从 verl 的 step汇总行解析指标，并按 step 归属动作事件，输出 6 张子图：
  1) reward 曲线与线性趋势
  2) response length与截断率
  3) entropy 与 grad_norm
  4) 每轨迹动作次数（核心：interact 是否上升）
  5) 每轨迹奖励来源分解
  6) 相对 step-1 的归一化趋势
"""
import json
import re
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOG = sys.argv[1] if len(sys.argv) > 1 else "/dockerdata/ira_checkpoints/train_v3.log"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/root/ICLR/IRA-RL/markdown/train_v3_curves.png"

# ---------------- 1. 解析 step 汇总指标 ----------------
metrics = {}
step_sum = re.compile(r"step:(\d+) - (.*)")
with open(LOG, "rb") as f:
    for raw in f:
        line = raw.decode("utf-8", "ignore")
        m = step_sum.search(line)
        if not m:
            continue
        step = int(m.group(1))
        kv = {}
        for part in m.group(2).split(" - "):
            if ":" in part:
                k, _, v = part.partition(":")
                try:
                    kv[k.strip()] = float(v)
                except ValueError:
                    pass
        if kv:
            metrics.setdefault(step, {}).update(kv)

# ---------------- 2. 按 step 归属动作事件 ----------------
step_mark = re.compile(rb"step:(\d+) - global_seqlen/min")
act_pat = re.compile(
    rb"Turn \d+: Executed (interact|search|answer|memory) in conversation "
    rb"([0-9a-f-]{36}).*?reward: (-?[0-9.]+)"
)
cur = 1
acts = defaultdict(lambda: defaultdict(Counter))     # step -> conv -> counts
rews = defaultdict(lambda: defaultdict(float))       # step -> action -> total reward
convs = defaultdict(set)
with open(LOG, "rb") as f:
    for raw in f:
        for m in act_pat.finditer(raw):
            a = m.group(1).decode()
            c = m.group(2).decode()
            r = float(m.group(3))
            acts[cur][c][a] += 1
            rews[cur][a] += r
            convs[cur].add(c)
        sm = step_mark.search(raw)
        if sm:
            cur = int(sm.group(1)) + 1

ACTIONS = ["search", "interact", "answer", "memory"]
act_per_traj, rew_per_traj = {}, {}
for st in sorted(acts):
    n = len(convs[st])
    if n < 50:          # 过滤日志折叠导致样本过少的 step
        continue
    tot = Counter()
    for c in acts[st].values():
        tot.update(c)
    act_per_traj[st] = {a: tot[a] / n for a in ACTIONS}
    rew_per_traj[st] = {a: rews[st][a] / n for a in ACTIONS}
    rew_per_traj[st]["sum"] = sum(rew_per_traj[st][a] for a in ACTIONS)

steps = sorted(metrics)
aks = sorted(act_per_traj)


def g(key):
    return [metrics[s].get(key, np.nan) for s in steps]


def ga(d, key):
    ks = sorted(d)
    return ks, [d[k][key] for k in ks]


# ---------------- 3. 绘图 ----------------
fig, ax = plt.subplots(2, 3, figsize=(19, 9.5))
fig.suptitle(
    "IRA-RL Long Training — 42 steps / 3 epochs / 9h14m  (user-simulator thinking ON)",
    fontsize=15, fontweight="bold")

# (1) reward
sm = g("critic/score/mean")
ax[0, 0].plot(steps, sm, "o-", color="#1f77b4", lw=2, ms=4, label="score/mean")
ax[0, 0].plot(steps, g("critic/score/max"), "^--", color="#aec7e8", ms=3, alpha=.7,
              label="score/max")
z = np.polyfit(steps, sm, 1)
ax[0, 0].plot(steps, np.poly1d(z)(steps), "r--", lw=1.8,
              label=f"trend {z[0]:+.4f}/step")
ax[0, 0].set_title("Reward (critic/score)", fontweight="bold")
ax[0, 0].set_xlabel("step")
ax[0, 0].legend(fontsize=8)
ax[0, 0].grid(alpha=.3)

# (2) response length & clip ratio
a2 = ax[0, 1]
a2.plot(steps, g("response_length/mean"), "o-", color="#2ca02c", lw=2, ms=4,
        label="resp_len mean")
a2.axhline(8192, ls=":", color="gray", label="limit 8192")
a2.set_ylabel("tokens", color="#2ca02c")
a2.set_xlabel("step")
a2b = a2.twinx()
a2b.plot(steps, g("response_length/clip_ratio"), "s-", color="#d62728", lw=2, ms=3.5,
         label="clip_ratio")
a2b.set_ylabel("clip_ratio", color="#d62728")
a2.set_title("Response length & truncation  (improving)", fontweight="bold")
h1, l1 = a2.get_legend_handles_labels()
h2, l2 = a2b.get_legend_handles_labels()
a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
a2.grid(alpha=.3)

# (3) entropy & grad norm
a3 = ax[0, 2]
a3.plot(steps, g("actor/entropy"), "o-", color="#9467bd", lw=2, ms=4, label="entropy")
a3.set_xlabel("step")
a3.set_ylabel("entropy", color="#9467bd")
a3b = a3.twinx()
a3b.plot(steps, g("actor/grad_norm"), "s-", color="#8c564b", ms=3, alpha=.75,
         label="grad_norm")
a3b.set_ylabel("grad_norm", color="#8c564b")
a3b.set_ylim(0, 1.2)
a3.set_title("Entropy & grad norm", fontweight="bold")
h1, l1 = a3.get_legend_handles_labels()
h2, l2 = a3b.get_legend_handles_labels()
a3.legend(h1 + h2, l1 + l2, fontsize=8)
a3.grid(alpha=.3)

# (4) actions per trajectory
for key, c in [("search", "#ff7f0e"), ("answer", "#2ca02c"),
               ("interact", "#d62728"), ("memory", "#9467bd")]:
    ks, v = ga(act_per_traj, key)
    ax[1, 0].plot(ks, v, "o-", color=c, lw=2, ms=3.5, label=key)
ax[1, 0].set_title("Actions per trajectory   (interact DOWN = problem)",
                   fontweight="bold")
ax[1, 0].set_xlabel("step")
ax[1, 0].set_ylabel("count / trajectory")
ax[1, 0].legend(fontsize=8)
ax[1, 0].grid(alpha=.3)

# (5) reward contribution
for key, c in [("answer", "#2ca02c"), ("memory", "#9467bd"),
               ("search", "#ff7f0e"), ("interact", "#d62728")]:
    ks, v = ga(rew_per_traj, key)
    ax[1, 1].plot(ks, v, "o-", color=c, lw=2, ms=3.5, label=key)
ks, v = ga(rew_per_traj, "sum")
ax[1, 1].plot(ks, v, "k--", lw=1.6, alpha=.6, label="sum (actions only)")
ax[1, 1].set_title("Reward contribution per trajectory", fontweight="bold")
ax[1, 1].set_xlabel("step")
ax[1, 1].legend(fontsize=8)
ax[1, 1].grid(alpha=.3)

# (6) normalized trends
_, it = ga(act_per_traj, "interact")
_, se = ga(act_per_traj, "search")
ax[1, 2].plot(aks, [x / it[0] * 100 for x in it], "o-", color="#d62728", lw=2, ms=3.5,
              label="interact")
ax[1, 2].plot(aks, [x / se[0] * 100 for x in se], "o-", color="#ff7f0e", lw=2, ms=3.5,
              label="search")
ax[1, 2].plot(steps, [x / sm[0] * 100 for x in sm], "o-", color="#1f77b4", lw=2, ms=3.5,
              label="score/mean")
ax[1, 2].axhline(100, ls=":", color="gray")
ax[1, 2].set_title("Normalized to step 1 (%)", fontweight="bold")
ax[1, 2].set_xlabel("step")
ax[1, 2].set_ylabel("% of step 1")
ax[1, 2].legend(fontsize=8)
ax[1, 2].grid(alpha=.3)

plt.tight_layout()
plt.savefig(OUT, dpi=115, bbox_inches="tight")
print("saved:", OUT)

json.dump({"metrics": {str(k): v for k, v in metrics.items()},
           "actions": {str(k): v for k, v in act_per_traj.items()},
           "rewards": {str(k): v for k, v in rew_per_traj.items()}},
          open("/tmp/train_v3_parsed.json", "w"))
print("parsed json: /tmp/train_v3_parsed.json")
