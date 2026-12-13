from __future__ import annotations

import json
import re
import ssl
import time
from dataclasses import dataclass
from typing import Protocol

import httpx
import truststore

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)
_ESCAPES = re.compile(r'\\\\|\\(?=u(?![0-9a-fA-F]{4}))|\\(?!["\\/bfnrtu])')


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class Call:
    stage: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    caps: float
    cost_usd: float
    seconds: float
    ok: bool
    error: str = ""


class LLM(Protocol):
    model: str

    def complete_json(self, stage: str, system: str, user: str) -> tuple[dict, Call]: ...


def parse_json(content: str) -> dict:
    text = _FENCE.sub("", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise LLMError("в ответе нет JSON")
    raw = text[start : end + 1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        try:
            data = json.loads(
                _ESCAPES.sub(lambda m: m.group(0) if m.group(0) == "\\\\" else "\\\\", raw)
            )
        except json.JSONDecodeError:
            raise LLMError(f"невалидный JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("ответ не объект")
    return data


class ChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        prompt_version: str,
        caps_per_input: float = 0.0,
        caps_per_output: float = 0.0,
        max_tokens: int = 4000,
        reasoning_effort: str | None = "none",
        timeout: float = 180,
        retries: int = 4,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.prompt_version = prompt_version
        self.caps_per_input = caps_per_input
        self.caps_per_output = caps_per_output
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.retries = retries
        self.json_mode = True
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            transport=transport,
        )

    def _post(self, body: dict) -> dict:
        for attempt in range(self.retries):
            try:
                response = self._http.post("/chat/completions", json=body)
            except httpx.TransportError as exc:
                if attempt == self.retries - 1:
                    raise LLMError(f"сеть: {exc}") from exc
                time.sleep(2 * (attempt + 1))
                continue
            if response.status_code == 400 and "response_format" in body:
                body = {k: v for k, v in body.items() if k != "response_format"}
                self.json_mode = False
                continue
            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retries - 1:
                time.sleep(5 * 2**attempt)
                continue
            if response.status_code != 200:
                raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
            return response.json()
        raise LLMError("исчерпаны повторы")

    def complete_json(self, stage: str, system: str, user: str) -> tuple[dict, Call]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        started = time.perf_counter()
        error, data, usage = "", {}, {}
        try:
            payload = self._post(body)
            usage = payload.get("usage") or {}
            choice = payload["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("ответ обрезан по max_tokens")
            data = parse_json(choice["message"]["content"] or "")
        except (LLMError, KeyError, IndexError, TypeError) as exc:
            error = str(exc)
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        call = Call(
            stage=stage,
            model=self.model,
            prompt_version=self.prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            caps=input_tokens * self.caps_per_input + output_tokens * self.caps_per_output,
            cost_usd=float(usage.get("cost") or 0.0),
            seconds=round(time.perf_counter() - started, 2),
            ok=not error,
            error=error[:500],
        )
        if error:
            raise LLMCallError(error, call)
        return data, call


class LLMCallError(LLMError):
    def __init__(self, message: str, call: Call) -> None:
        super().__init__(message)
        self.call = call
