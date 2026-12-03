"""공통 OpenAI 호환 LLM 클라이언트 · JSONL 디스크 캐시 · 모델 프로필 · 배치 실행기.

상용 API(OpenAI GPT-6 Luna 등) 및 오픈소스 로컬(Ollama Qwen3.5 등)·OpenRouter를
동일한 인터페이스로 호출한다. 모든 응답은 base_url과 실제 요청 body 전체(extra_body 포함)의
sha256 키 기반 JSONL 캐시에 즉시 기록되어 설정이 바뀌어도 섞이지 않고 중단 후 이어서 실행할 수 있다.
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
from typing import Any, Callable, Iterable, TypeVar

import httpx
import yaml

T = TypeVar("T")
R = TypeVar("R")

_ROOT = Path(__file__).resolve().parents[1]
_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>(.*)$", re.IGNORECASE | re.DOTALL)
_FATAL_HTTP = (400, 401, 403, 404)


class FailFastError(RuntimeError):
    """치명적 API 설정 오류(4xx) 또는 연속 실패 한도 초과 시 배치를 즉시 중단."""


def safe_model_tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def strip_think_blocks(raw: str) -> tuple[str, str]:
    """<think>...</think>(닫히지 않은 잘림 포함)을 본문에서 분리한다. (정제 본문, 생각 텍스트) 반환."""
    if not raw:
        return "", ""
    parts: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if inner:
            parts.append(inner)
        return ""

    cleaned = _THINK_CLOSED_RE.sub(_collect, raw)
    if "<think" in cleaned.lower():
        cleaned = _THINK_OPEN_RE.sub(_collect, cleaned)
    return cleaned.strip(), "\n\n".join(parts)


def request_cache_key(base_url: str, body: dict[str, Any]) -> str:
    """실제 전송되는 접속 주소 + 요청 body 전체로 캐시 키를 만든다."""
    payload = json.dumps(
        {"u": base_url.rstrip("/"), "b": body},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key(
    model: str,
    temperature: float | None,
    system: str,
    user: str,
    base_url: str = "",
    max_tokens: int | None = None,
    max_tokens_param: str = "max_tokens",
    extra_body: dict[str, Any] | None = None,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if temperature is not None:
        body["temperature"] = round(float(temperature), 4)
    if max_tokens is not None and int(max_tokens) > 0:
        body[max_tokens_param] = int(max_tokens)
    if extra_body:
        body.update(extra_body)
    return request_cache_key(base_url, body)


def load_profile(name_or_path: str, profiles_file: Path | None = None) -> dict[str, Any]:
    """config/llm_profiles.yaml 의 프로필 이름 또는 직접 지정한 YAML/JSON 파일에서 설정을 읽는다."""
    p = Path(name_or_path)
    if p.exists() and p.is_file():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"프로필 파일 형식 오류: {p}")
        return data
    pf = Path(profiles_file) if profiles_file else (_ROOT / "config" / "llm_profiles.yaml")
    if not pf.exists():
        raise FileNotFoundError(f"프로필 파일을 찾을 수 없습니다: {pf}")
    all_p = yaml.safe_load(pf.read_text(encoding="utf-8")) or {}
    if name_or_path not in all_p or not isinstance(all_p[name_or_path], dict):
        avail = ", ".join(all_p.keys()) if isinstance(all_p, dict) else ""
        raise KeyError(f"알 수 없는 LLM 프로필 '{name_or_path}' (사용 가능: {avail})")
    return dict(all_p[name_or_path])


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
    """OpenAI 호환 /chat/completions 클라이언트 (디스크 캐시 + 재시도 + fail-fast + 통계)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
        temperature: float | None = 0.2,
        max_tokens: int = 512,
        max_tokens_param: str = "max_tokens",
        extra_body: dict[str, Any] | None = None,
        strip_think: bool = True,
        fail_fast: int = 5,
        cache_path: Path | str | None = None,
        max_retries: int = 4,
        rpm: float = 0.0,
        transport=None,
    ):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature) if temperature is not None else None
        self.max_tokens = int(max_tokens)
        self.max_tokens_param = str(max_tokens_param or "max_tokens")
        self.extra_body = dict(extra_body) if extra_body else {}
        self.strip_think = bool(strip_think)
        self.fail_fast = int(fail_fast)
        self.max_retries = int(max_retries)
        self._limiter = _RateLimiter(rpm)
        self._lock = threading.Lock()
        self._consec_errors = 0
        self._fatal_err: Exception | None = None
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
                            txt = rec.get("text")
                            if "key" in rec and isinstance(txt, str) and txt.strip():
                                self._cache[rec["key"]] = rec
                        except json.JSONDecodeError:
                            continue
        self._http = httpx.Client(timeout=self.timeout_s, transport=transport)
        self.stats: dict[str, Any] = {
            "calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "cost_count": 0,
            "latencies": [],
            "response_models": set(),
            "system_fingerprints": set(),
            "providers": set(),
        }

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _build_body(self, system: str, user: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            body["temperature"] = round(self.temperature, 4)
        if self.max_tokens > 0:
            body[self.max_tokens_param] = self.max_tokens
        if self.extra_body:
            body.update(self.extra_body)
        return body

    def _record_meta(self, rec: dict[str, Any]) -> None:
        if rec.get("response_model"):
            self.stats["response_models"].add(rec["response_model"])
        if rec.get("system_fingerprint"):
            self.stats["system_fingerprints"].add(rec["system_fingerprint"])
        if rec.get("provider"):
            self.stats["providers"].add(rec["provider"])

    def chat_meta(self, system: str, user: str, timeout: float | None = None) -> dict:
        if self.fail_fast > 0:
            with self._lock:
                fatal = self._fatal_err
            if fatal is not None:
                raise FailFastError(f"이전 치명적 API 오류로 중단됨: {fatal}") from fatal

        body = self._build_body(system, user)
        k = request_cache_key(self.base_url, body)
        with self._lock:
            hit = self._cache.get(k)
            if hit is not None:
                self.stats["cache_hits"] += 1
                self._record_meta(hit)
                return {**hit, "cached": True}

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        to = float(timeout) if timeout is not None else self.timeout_s
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.fail_fast > 0:
                with self._lock:
                    fatal = self._fatal_err
                if fatal is not None:
                    raise FailFastError(f"이전 치명적 API 오류로 중단됨: {fatal}") from fatal
            self._limiter.wait()
            t0 = time.time()
            try:
                resp = self._http.post(url, headers=headers, json=body, timeout=to)
                if resp.status_code in _FATAL_HTTP:
                    msg = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    with self._lock:
                        self.stats["errors"] += 1
                        self._consec_errors += 1
                        if self.fail_fast > 0:
                            self._fatal_err = FailFastError(msg)
                    if self.fail_fast > 0:
                        raise FailFastError(msg)
                    raise RuntimeError(msg)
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
                msg_obj = data["choices"][0]["message"]
                raw_content = msg_obj.get("content")
                if not isinstance(raw_content, str) or not raw_content.strip():
                    raise ValueError("Empty LLM response (content is null/empty)")
                ext_reason = str(msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
                if self.strip_think:
                    text, inline_think = strip_think_blocks(raw_content)
                    if not text.strip():
                        raise ValueError("Empty LLM response after stripping <think> block")
                else:
                    text, inline_think = raw_content, ""
                thinking = "\n\n".join(x for x in (ext_reason, inline_think) if x)
                usage = data.get("usage") or {}
                ctd = usage.get("completion_tokens_details") or {}
                reasoning_tokens = int(ctd.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
                cost_raw = usage.get("cost")
                cost_usd = float(cost_raw) if cost_raw is not None else None
                lat = round(time.time() - t0, 3)
                rec: dict[str, Any] = {
                    "key": k,
                    "model": self.model,
                    "response_model": data.get("model"),
                    "system_fingerprint": data.get("system_fingerprint"),
                    "provider": data.get("provider"),
                    "text": text,
                    "latency_s": lat,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "reasoning_tokens": reasoning_tokens,
                    "cost_usd": cost_usd,
                }
                if thinking:
                    rec["thinking"] = thinking
                with self._lock:
                    self._consec_errors = 0
                    self._cache[k] = rec
                    if self.cache_path is not None:
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    self.stats["calls"] += 1
                    self.stats["prompt_tokens"] += rec["prompt_tokens"]
                    self.stats["completion_tokens"] += rec["completion_tokens"]
                    self.stats["reasoning_tokens"] += reasoning_tokens
                    if cost_usd is not None:
                        self.stats["cost_usd"] += cost_usd
                        self.stats["cost_count"] += 1
                    self.stats["latencies"].append(lat)
                    self._record_meta(rec)
                return {**rec, "cached": False}
            except FailFastError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) + random.uniform(0.1, 0.6)))
                    continue
        with self._lock:
            self.stats["errors"] += 1
            self._consec_errors += 1
            if self.fail_fast > 0 and self._consec_errors >= self.fail_fast:
                self._fatal_err = last_err
                raise FailFastError(f"연속 {self._consec_errors}회 API 오류로 중단: {last_err}") from last_err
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
            "max_tokens_param": self.max_tokens_param,
            "temperature": self.temperature,
            "extra_body": self.extra_body,
            "response_models": sorted(self.stats["response_models"]),
            "system_fingerprints": sorted(self.stats["system_fingerprints"]),
            "providers": sorted(self.stats["providers"]),
            "api_calls": self.stats["calls"],
            "cache_hits": self.stats["cache_hits"],
            "errors": self.stats["errors"],
            "prompt_tokens": self.stats["prompt_tokens"],
            "completion_tokens": self.stats["completion_tokens"],
            "reasoning_tokens": self.stats["reasoning_tokens"],
            "cost_usd": round(self.stats["cost_usd"], 6) if self.stats["cost_count"] > 0 else None,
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
        try:
            for fut in as_completed(futs):
                idx = futs[fut]
                out[idx] = fut.result()
                done += 1
                if every and (done % every == 0 or done == n):
                    print(f"  [{label}] {done}/{n}", flush=True)
        except Exception:
            for f in futs:
                f.cancel()
            raise
    return out  # type: ignore[return-value]


def add_llm_args(ap: argparse.ArgumentParser):
    ap.add_argument("--profile", default=None, help="config/llm_profiles.yaml 프로필 이름 또는 YAML 경로")
    ap.add_argument("--profiles-file", type=Path, default=_ROOT / "config" / "llm_profiles.yaml")
    ap.add_argument("--base-url", default=None, help="OpenAI 호환 API base URL (기본 LLM_BASE_URL)")
    ap.add_argument("--api-key", default=None, help="API 키 (미지정 시 --api-key-env 환경변수)")
    ap.add_argument("--api-key-env", default=None, help="API 키 환경변수 이름 (기본 LLM_API_KEY)")
    ap.add_argument("--model", default=None, help="모델 이름 (기본 LLM_MODEL)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--no-temperature", action="store_true", help="요청 body에서 temperature 제외")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-tokens-param", default=None, help="토큰 제한 키 이름 (max_tokens | max_completion_tokens)")
    ap.add_argument("--extra-body", default=None, help="요청 body에 병합할 JSON 객체 (예: '{\"reasoning_effort\":\"none\"}')")
    ap.add_argument("--fail-fast", type=int, default=None, help="연속 API 실패 허용 횟수 (0=비활성, 4xx는 즉시 중단)")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None, help="동시 호출 스레드 수")
    ap.add_argument("--rpm", type=float, default=None, help="분당 최대 호출 수 제한 (0=무제한)")
    ap.add_argument("--cache", default=None, help="JSONL 캐시 파일 경로")
    ap.add_argument("--tag", default="", help="출력 파일 이름 꼬리표")
    ap.add_argument("--start", type=int, default=0, help="시작 인덱스 (분할 실행용)")
    ap.add_argument("--limit", type=int, default=0, help="최대 처리 개수 (0=전체)")


def client_from_args(args: argparse.Namespace, default_cache_dir: Path) -> LLMClient:
    prof: dict[str, Any] = {}
    if getattr(args, "profile", None):
        prof = load_profile(args.profile, getattr(args, "profiles_file", None))

    base_url = getattr(args, "base_url", None) or prof.get("base_url") or os.environ.get("LLM_BASE_URL") or None
    model = getattr(args, "model", None) or prof.get("model") or os.environ.get("LLM_MODEL") or "gpt-4o-mini"

    key_env = getattr(args, "api_key_env", None) or prof.get("api_key_env") or "LLM_API_KEY"
    if getattr(args, "api_key", None) is not None:
        key = args.api_key
    elif prof.get("api_key") is not None:
        key = str(prof["api_key"])
    else:
        key = os.environ.get(key_env, "") or os.environ.get("LLM_API_KEY", "")

    if getattr(args, "no_temperature", False):
        temperature = None
    elif getattr(args, "temperature", None) is not None:
        temperature = args.temperature
    elif "temperature" in prof:
        temperature = prof["temperature"]
    else:
        temperature = 0.2

    max_tokens = getattr(args, "max_tokens", None)
    if max_tokens is None:
        max_tokens = int(prof.get("max_tokens", 512))
    max_tokens_param = getattr(args, "max_tokens_param", None) or prof.get("max_tokens_param") or "max_tokens"

    extra_body: dict[str, Any] = dict(prof.get("extra_body") or {})
    raw_eb = getattr(args, "extra_body", None)
    if raw_eb:
        extra_body.update(json.loads(raw_eb))

    timeout = getattr(args, "timeout", None)
    if timeout is None:
        timeout = float(prof.get("timeout", 30.0))
    workers = getattr(args, "workers", None)
    if workers is None:
        workers = int(prof.get("workers", 4))
    rpm = getattr(args, "rpm", None)
    if rpm is None:
        rpm = float(prof.get("rpm", 0.0))
    fail_fast = getattr(args, "fail_fast", None)
    if fail_fast is None:
        fail_fast = int(prof.get("fail_fast", 5))

    # 스크립트 본문이 args.workers / args.timeout을 참조하므로 해석된 값으로 채워 둔다.
    args.workers = workers
    args.timeout = timeout

    cache = Path(args.cache) if getattr(args, "cache", None) else (default_cache_dir / f"{safe_model_tag(model)}.jsonl")
    return LLMClient(
        base_url=base_url,
        api_key=key,
        model=model,
        timeout_s=timeout,
        temperature=temperature,
        max_tokens=max_tokens,
        max_tokens_param=max_tokens_param,
        extra_body=extra_body or None,
        fail_fast=fail_fast,
        cache_path=cache,
        max_retries=int(prof.get("max_retries", 4)),
        rpm=rpm,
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
                txt = rec.get("text")
                if "key" in rec and isinstance(txt, str) and txt.strip():
                    seen[rec["key"]] = rec
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in seen.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(seen)
