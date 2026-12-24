"""Unified OpenAI-compatible API client for Tongji AI Service Platform."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(env_path: Path | None = None) -> None:
    """Lightweight .env loader without requiring python-dotenv."""
    path = env_path or (ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


@dataclass
class ChatResult:
    content: str
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    model: str = ""
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw_message: dict[str, Any] = field(default_factory=dict)


class TongjiOpenAIClient:
    """Thread-safe OpenAI-compatible REST client for https://agi.tongji.edu.cn/v1."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        direct_connect: bool | None = None,
        timeout: int = 120,
        max_retries: int = 5,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.environ.get("TONGJI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Missing API key. Set TONGJI_API_KEY in .env or environment variables.")
        self.base_url = (base_url or os.environ.get("TONGJI_BASE_URL", "https://agi.tongji.edu.cn/v1")).rstrip("/")
        self.model = model or os.environ.get("TONGJI_MODEL", "DeepSeek-V4.1-Flash")
        if direct_connect is None:
            direct_connect = os.environ.get("TONGJI_DIRECT_CONNECT", "true").lower() in {"1", "true", "yes"}
        self.direct_connect = direct_connect
        self.timeout = timeout
        self.max_retries = max_retries

    def _new_session(self) -> requests.Session:
        session = requests.Session()
        if self.direct_connect:
            session.trust_env = False
        return session

    def list_models(self) -> list[str]:
        with self._new_session() as session:
            resp = session.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return [m["id"] for m in data.get("data", [])]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                with self._new_session() as session:
                    resp = session.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    )
                latency = time.perf_counter() - t0
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                choice = data["choices"][0]
                msg = choice["message"]
                usage = data.get("usage") or {}
                return ChatResult(
                    content=(msg.get("content") or "").strip(),
                    reasoning=(msg.get("reasoning") or msg.get("reasoning_content") or "").strip(),
                    tool_calls=msg.get("tool_calls") or [],
                    finish_reason=choice.get("finish_reason") or "",
                    model=data.get("model") or payload["model"],
                    latency_s=round(latency, 3),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    total_tokens=int(usage.get("total_tokens") or 0),
                    raw_message=msg,
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 6.0))
        raise RuntimeError(f"API call failed after {self.max_retries} attempts: {last_err}") from last_err


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
