#!/usr/bin/env python3
"""
ColGym Phase 0：数据抽样与质检（详见 markdown/ColGym搭建方案.md §3）。

从 InfoPO 的 colbench_code 全量数据中，按可复现 seed 洗牌后抽样并通过质检，
输出干净子集：
    data/colbench_multiturn/train.parquet  （默认 1000 条）
    data/colbench_multiturn/test.parquet   （默认 500 条）

质检标准（每条任务在子进程沙箱中执行，单条 10s 超时）：
    1. ground_truth 可 exec 且定义出至少一个函数；
    2. 过滤 null 后有效测试输入恰好 10 个；
    3. 10 个测试表达式在 ground_truth 命名空间中 eval 全部无异常
       （ground_truth 自身跑不通的任务属于脏数据，剔除）。

剔除脏任务后继续向后取，直至足额；全程记录剔除原因。

用法：
    python eval/sample_colbench.py [--n-train 1000] [--n-test 500] [--seed 42]
                                    [--src /root/ICLR/InfoPO/data/colbench_code]
                                    [--dst data/colbench_multiturn]
"""
import argparse
import ast
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

import pandas as pd

TASK_TIMEOUT_S = 10          # 单条任务质检超时
BATCH = 256                  # 每批预检条数
N_WORKERS = 16


def get_task_dict(row: dict) -> dict:
    """从 verl 格式行中取出 task（tools_kwargs.create_kwargs.task），取不到返回 {}。"""
    try:
        return (row["extra_info"]["tools_kwargs"]["interact_with_env"]
                ["create_kwargs"]["task"])
    except Exception:
        return {}


def _first_func_name(source: str):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return None


def validate_task(payload) -> tuple:
    """子进程中执行的单条质检。payload = (idx, row_dict)。返回 (idx, ok, reason, meta)。"""
    idx, row = payload
    task = get_task_dict(row)
    gt = task.get("ground_truth")
    if not gt:
        return idx, False, "no_ground_truth", {}
    # 1) 可 exec 且定义出函数
    try:
        ns = {}
        exec(gt, ns)  # noqa: S102 —— 可信度中等的数据代码，且本函数只跑在子进程中
        fname = _first_func_name(gt)
        if not fname or fname not in ns:
            return idx, False, "no_function_defined", {}
    except Exception:
        return idx, False, "exec_error", {}
    # 2) 有效测试恰好 10 个
    tc = {k: v for k, v in (task.get("test_cases") or {}).items() if v}
    if len(tc) != 10:
        return idx, False, f"test_cases_{len(tc)}", {}
    # 3) 10 个表达式在 ground_truth 命名空间中全部可求值
    for k, expr in tc.items():
        try:
            eval(expr, ns)  # noqa: S102 —— 同上
        except Exception as e:
            return idx, False, f"eval_error:{k}:{type(e).__name__}", {}
    meta = {
        "gt_len": len(gt),
        "func_name": fname,
        "desc_len": len(task.get("problem_description") or ""),
    }
    return idx, True, "", meta


def sample_split(src_parquet: str, n_target: int, seed: int, split_name: str):
    df = pd.read_parquet(src_parquet)
    order = list(range(len(df)))
    random.Random(seed).shuffle(order)  # 可复现：同 seed 同顺序

    results, drop_reasons, metas = {}, {}, {}
    cursor = 0
    t0 = time.time()
    while len(results) < n_target and cursor < len(order):
        batch = order[cursor: cursor + BATCH]
        cursor += BATCH
        payloads = [(i, df.iloc[i].to_dict()) for i in batch]
        with mp.Pool(N_WORKERS, maxtasksperchild=64) as pool:
            async_results = [pool.apply_async(validate_task, (p,)) for p in payloads]
            for i, ar in zip(batch, async_results):
                try:
                    idx, ok, reason, meta = ar.get(timeout=TASK_TIMEOUT_S)
                except mp.TimeoutError:
                    idx, ok, reason, meta = i, False, "timeout", {}
                except Exception:
                    idx, ok, reason, meta = i, False, "worker_crash", {}
                if ok:
                    results[idx] = True
                    metas[idx] = meta
                else:
                    drop_reasons[reason.split(":")[0]] = drop_reasons.get(reason.split(":")[0], 0) + 1

        print(f"[{split_name}] 已预检 {min(cursor, len(order))}/{len(order)}，"
              f"通过 {len(results)}/{n_target}，本阶段耗时 {time.time()-t0:.0f}s", flush=True)

    kept = [i for i in order if results.get(i)][:n_target]
    print(f"[{split_name}] 完成：通过质检 {len(results)} 条，取前 {len(kept)} 条；"
          f"剔除原因分布 {drop_reasons}")
    return df.iloc[kept].reset_index(drop=True), drop_reasons, metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src", default="/root/ICLR/InfoPO/data/colbench_code")
    ap.add_argument("--dst", default="data/colbench_multiturn")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    report = {}
    for split, n in (("train", args.n_train), ("test", args.n_test)):
        out_df, drops, metas = sample_split(
            os.path.join(args.src, f"{split}.parquet"), n, args.seed, split)
        if len(out_df) < n:
            print(f"[{split}] 警告：全量通过质检的仅 {len(out_df)} < 目标 {n}，按实际数量输出")
        out_path = os.path.join(args.dst, f"{split}.parquet")
        out_df.to_parquet(out_path)
        gt_lens = [m["gt_len"] for m in metas.values()]
        desc_lens = [m["desc_len"] for m in metas.values()]
        funcs = {m["func_name"] for m in metas.values()}
        report[split] = {
            "kept": len(out_df), "dropped": drops,
            "gt_len_mean": sum(gt_lens) / max(len(gt_lens), 1),
            "desc_len_mean": sum(desc_lens) / max(len(desc_lens), 1),
            "unique_func_names": len(funcs),
        }
        print(f"[{split}] -> {out_path} ({len(out_df)} rows)")
    print("\n===== Phase 0 统计报告 =====")
    for split, r in report.items():
        print(f"{split}: kept={r['kept']}, gt_len_mean={r['gt_len_mean']:.0f}, "
              f"desc_len_mean={r['desc_len_mean']:.0f}, unique_funcs={r['unique_func_names']}")
        print(f"  剔除原因: {r['dropped']}")


if __name__ == "__main__":
    main()
