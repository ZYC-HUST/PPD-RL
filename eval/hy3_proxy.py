"""
hy3 限流代理 (OpenAI 兼容)
==========================
把 hy3 (http://api.taiji.woa.com/openapi/v2/chat/completions) 包装成一个
本地 OpenAI 兼容端点，并强制全局 QPM 限流（默认 38/min < 40 的硬限制，留余量）。

用途：UserRL 的 gym 用户模拟器通过 OpenAI SDK 调用它，无需改动 gym 代码。

启动：
    conda activate userrl
    python eval/hy3_proxy.py
    # 或自定义：
    HY3_QPM=38 HY3_PROXY_PORT=8600 python eval/hy3_proxy.py

然后在评测环境里设置：
    export OPENAI_BASE_URL="http://localhost:8600/v1"
    export OPENAI_API_KEY="dummy"      # 真正的 key 由本代理注入
    export USER_MODEL_NAME="hy3"

说明：
- hy3 返回的就是标准 OpenAI ChatCompletion JSON，代理直接透传。
- 只向 hy3 转发 {model, messages, stream:false}，丢弃 temperature/max_tokens 等
  额外字段以保证兼容性（对用户模拟足够）。
- 限流方式：只把"发起间隔"串行化（相邻两次发起 >= 60/QPM 秒），网络调用本身
  并发在途，从而真正达到目标 QPM（否则会被 hy3 单次延迟卡成串行低吞吐）；
  并对 429 做指数退避重试。
"""

import os
import time
import asyncio
import logging

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

# ---------------- 配置（可用环境变量覆盖）----------------
HY3_BASE_URL = os.environ.get("HY3_BASE_URL", "http://api.taiji.woa.com")
HY3_ENDPOINT = f"{HY3_BASE_URL}/openapi/v2/chat/completions"
HY3_API_KEY = os.environ.get("HY3_API_KEY", "9d3df25d-89f5-45c0-8075-5a4ea28c31e6")
HY3_MODEL = os.environ.get("HY3_MODEL", "hy3")

# QPM 限制：默认 38（<40，留余量）。据此换算最小发起间隔。
HY3_QPM = float(os.environ.get("HY3_QPM", "38"))
MIN_INTERVAL = 60.0 / HY3_QPM  # 秒

PROXY_PORT = int(os.environ.get("HY3_PROXY_PORT", "8600"))
REQUEST_TIMEOUT = float(os.environ.get("HY3_TIMEOUT", "120"))
MAX_RETRIES = int(os.environ.get("HY3_MAX_RETRIES", "5"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [hy3_proxy] %(message)s")
logger = logging.getLogger("hy3_proxy")

app = FastAPI()

# 全局限流状态：串行化 + 最小间隔
_rate_lock = asyncio.Lock()
_last_call_ts = 0.0
_call_count = 0


async def _throttle():
    """确保任意两次对 hy3 的调用间隔 >= MIN_INTERVAL。"""
    global _last_call_ts, _call_count
    now = time.monotonic()
    wait = MIN_INTERVAL - (now - _last_call_ts)
    if wait > 0:
        await asyncio.sleep(wait)
    _last_call_ts = time.monotonic()
    _call_count += 1
    return _call_count


async def _call_hy3(messages):
    payload = {"model": HY3_MODEL, "messages": messages, "stream": False}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {HY3_API_KEY}",
    }
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for attempt in range(MAX_RETRIES):
            resp = await client.post(HY3_ENDPOINT, headers=headers, json=payload)
            if resp.status_code == 429:
                backoff = MIN_INTERVAL * (attempt + 1)
                logger.warning(f"429 from hy3, backoff {backoff:.1f}s (attempt {attempt+1})")
                await asyncio.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp.json()
    raise RuntimeError("hy3 rate-limited (429) after max retries")


@app.get("/v1/models")
async def list_models():
    # 某些客户端会探测 /v1/models
    return {"object": "list", "data": [{"id": HY3_MODEL, "object": "model", "owned_by": "taiji"}]}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    try:
        # 限流：仅把"发起间隔"串行化（锁内只做 _throttle，保证相邻发起 >= MIN_INTERVAL），
        # 随后释放锁再做网络调用，使多个请求可并发在途 —— 这样才能真正跑到目标 QPM。
        async with _rate_lock:
            n = await _throttle()
        logger.info(f"call #{n} -> hy3 ({len(messages)} msgs)")
        result = await _call_hy3(messages)
        return JSONResponse(result)
    except Exception as e:
        logger.error(f"error: {e}")
        return JSONResponse(status_code=500, content={"error": {"message": str(e), "type": "hy3_proxy_error"}})


if __name__ == "__main__":
    logger.info(f"hy3 proxy on :{PROXY_PORT} | QPM={HY3_QPM} (min interval {MIN_INTERVAL:.2f}s) -> {HY3_ENDPOINT}")
    uvicorn.run(app, host="0.0.0.0", port=PROXY_PORT, log_level="warning")
