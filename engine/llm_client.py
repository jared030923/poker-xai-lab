"""공통 OpenAI 호환 LLM 클라이언트 · JSONL 디스크 캐시 · 배치 실행기.

상용 API(OpenAI, Gemini OpenAI 호환) 및 오픈소스 7~8B(Ollama, Groq, OpenRouter, vLLM 등)를
동일한 인터페이스로 호출한다. 모든 응답은 sha256 키 기반 JSONL 캐시에 즉시 기록되어
중단 후 재실행 시 중복 호출 없이 이어서 실행할 수 있다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, TypeVar

import httpx

T = TypeVar("T")
R = TypeVar("R")


def safe_model_tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def cache_key(model: str, temperature: float, system: str, user: str) -> str:
    payload = json.dumps(
        {"m": model, "t": round(float(temperature), 4), "s": system, "u": user},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _RateLimiter:
    """간단한 슬라이딩 간격 기반 분당 호출(RPM) 제한기."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self):
        if self.interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                delay = self._next_at - now
                self._next_at += self.interval
            else:
                delay = 0.0
                self._next_at = now + self.interval
        if delay > 0:
            time.sleep(delay)


class LLMClient:
    """OpenAI 호환 /chat/completions 클라이언트 (디스크 캐시 + 재시도 + 통계)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
        temperature: float = 0.2,
        max_tokens: int = 512,
        cache_path: Path | str | None = None,
        max_retries: int = 4,
        rpm: float = 0.0,
        transport=None,
    ):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_retries = int(max_retries)
        self._limiter = _RateLimiter(rpm)
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                with open(self.cache_path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            if "key" in rec and "text" in rec:
                                self._cache[rec["key"]] = rec
                        except json.JSONDecodeError:
                            continue
        self._http = httpx.Client(timeout=self.timeout_s, transport=transport)
        self.stats = {
            "calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latencies": [],
        }

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def chat_meta(self, system: str, user: str, timeout: float | None = None) -> dict:
        k = cache_key(self.model, self.temperature, system, user)
        with self._lock:
            hit = self._cache.get(k)
        if hit is not None:
            with self._lock:
                self.stats["cache_hits"] += 1
            return {**hit, "cached": True}

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        to = float(timeout) if timeout is not None else self.timeout_s
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            t0 = time.time()
            try:
                resp = self._http.post(url, headers=headers, json=body, timeout=to)
                if resp.status_code in (429, 500, 502, 503, 504):
                    ra = resp.headers.get("Retry-After")
                    wait_s = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(30.0, (2 ** attempt) + random.uniform(0.1, 0.8))
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    if attempt < self.max_retries:
                        time.sleep(wait_s)
                        continue
                    raise last_err
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                lat = round(time.time() - t0, 3)
                rec = {
                    "key": k,
                    "model": self.model,
                    "text": text,
                    "latency_s": lat,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                }
                with self._lock:
                    self._cache[k] = rec
                    if self.cache_path is not None:
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    self.stats["calls"] += 1
                    self.stats["prompt_tokens"] += rec["prompt_tokens"]
                    self.stats["completion_tokens"] += rec["completion_tokens"]
                    self.stats["latencies"].append(lat)
                return {**rec, "cached": False}
            except (httpx.TimeoutException, httpx.TransportError, KeyError, IndexError, ValueError, RuntimeError) as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) + random.uniform(0.1, 0.6)))
                    continue
        with self._lock:
            self.stats["errors"] += 1
        assert last_err is not None
        raise last_err

    def chat(self, system: str, user: str, timeout: float | None = None) -> str:
        return self.chat_meta(system, user, timeout=timeout)["text"]

    def summary(self) -> dict:
        lats = sorted(self.stats["latencies"])
        n = len(lats)
        return {
            "model": self.model,
            "base_url": self.base_url,
            "api_calls": self.stats["calls"],
            "cache_hits": self.stats["cache_hits"],
            "errors": self.stats["errors"],
            "prompt_tokens": self.stats["prompt_tokens"],
            "completion_tokens": self.stats["completion_tokens"],
            "mean_latency_s": round(sum(lats) / n, 3) if n else None,
            "p95_latency_s": round(lats[min(n - 1, int(0.95 * n))], 3) if n else None,
        }


def run_batch(
    items: Iterable[T],
    fn: Callable[[T], R],
    workers: int = 4,
    label: str = "batch",
    every: int = 50,
) -> list[R]:
    """항목 리스트에 fn을 적용한다. workers<=1이면 순차, >1이면 스레드풀로 순서 유지."""
    seq = list(items)
    n = len(seq)
    if n == 0:
        return []
    if workers <= 1:
        out = []
        for i, x in enumerate(seq):
            out.append(fn(x))
            if every and ((i + 1) % every == 0 or i + 1 == n):
                print(f"  [{label}] {i + 1}/{n}", flush=True)
        return out
    out: list[R | None] = [None] * n
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, x): i for i, x in enumerate(seq)}
        for fut in as_completed(futs):
            idx = futs[fut]
            out[idx] = fut.result()
            done += 1
            if every and (done % every == 0 or done == n):
                print(f"  [{label}] {done}/{n}", flush=True)
    return out  # type: ignore[return-value]


def add_llm_args(ap: argparse.ArgumentParser):
    ap.add_argument("--base-url", default=None, help="OpenAI 호환 API base URL (기본 LLM_BASE_URL)")
    ap.add_argument("--api-key", default=None, help="API 키 (미지정 시 --api-key-env 환경변수)")
    ap.add_argument("--api-key-env", default="LLM_API_KEY", help="API 키 환경변수 이름")
    ap.add_argument("--model", default=None, help="모델 이름 (기본 LLM_MODEL)")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4, help="동시 호출 스레드 수")
    ap.add_argument("--rpm", type=float, default=0.0, help="분당 최대 호출 수 제한 (0=무제한)")
    ap.add_argument("--cache", default=None, help="JSONL 캐시 파일 경로")
    ap.add_argument("--tag", default="", help="출력 파일 이름 꼬리표")
    ap.add_argument("--start", type=int, default=0, help="시작 인덱스 (분할 실행용)")
    ap.add_argument("--limit", type=int, default=0, help="최대 처리 개수 (0=전체)")


def client_from_args(args: argparse.Namespace, default_cache_dir: Path) -> LLMClient:
    model = args.model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
    key = args.api_key if args.api_key is not None else os.environ.get(args.api_key_env, "")
    cache = Path(args.cache) if args.cache else (default_cache_dir / f"{safe_model_tag(model)}.jsonl")
    return LLMClient(
        base_url=args.base_url,
        api_key=key,
        model=model,
        timeout_s=args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        cache_path=cache,
        rpm=args.rpm,
    )


def merge_caches(paths: list[Path], out_path: Path) -> int:
    """여러 PC에서 분할 실행한 JSONL 캐시를 key 기준으로 중복 제거하여 합친다."""
    seen: dict[str, dict] = {}
    for p in paths:
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "key" in rec and "text" in rec:
                    seen[rec["key"]] = rec
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in seen.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(seen)
