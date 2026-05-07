"""OpenAI Codex OAuth-backed chat model for Open Deep Research."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


OPENAI_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
OPENAI_OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
OPENAI_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"


class ChatOpenAICodex(BaseChatModel):
    """LangChain chat model backed by ChatGPT Codex OAuth."""

    model: str = "gpt-5.4"
    temperature: float | None = None
    timeout: float = 300.0
    max_tokens: int | None = Field(default=None, alias="max_tokens")
    auth_file: str | None = None

    @property
    def _llm_type(self) -> str:
        return "openai-codex"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        token, account_id = self._get_token()
        payload = self._build_payload(messages, stop=stop)
        headers = self._headers(token, account_id)

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{OPENAI_CODEX_BASE_URL}/responses",
                headers=headers,
                json=payload,
            )
            _raise_for_status(response)
            data = _parse_sse_lines(response.iter_lines())

        return self._chat_result(data)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        token, account_id = self._get_token()
        payload = self._build_payload(messages, stop=stop)
        headers = self._headers(token, account_id)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{OPENAI_CODEX_BASE_URL}/responses",
                headers=headers,
                json=payload,
            )
            _raise_for_status(response)
            data = await _parse_async_sse_lines(response.aiter_lines())

        return self._chat_result(data)

    def _build_payload(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        instructions: list[str] = []
        input_items: list[dict[str, Any]] = []

        for message in messages:
            content = _message_text(message)
            if isinstance(message, SystemMessage):
                if content:
                    instructions.append(content)
                continue
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            input_items.append({"role": role, "content": content})

        payload: dict[str, Any] = {
            "model": _strip_openai_codex_prefix(self.model),
            "input": input_items,
            "store": False,
            "stream": True,
            "reasoning": {"effort": "none"},
        }
        if instructions:
            payload["instructions"] = "\n\n".join(instructions)
        else:
            payload["instructions"] = "You are a research assistant."
        if stop:
            payload["stop"] = stop
        return payload

    def _get_token(self) -> tuple[str, str]:
        path = _auth_path(self.auth_file)
        store = _read_auth_store(path)
        cred = store.get("credentials", {}).get("openai")
        if not cred:
            raise RuntimeError(f"no openai OAuth credential in {path}")

        if _needs_refresh(cred):
            cred = _refresh_credential(cred)
            store.setdefault("credentials", {})["openai"] = cred
            _write_auth_store(path, store)

        token = cred.get("access_token")
        if not token:
            raise RuntimeError(f"openai OAuth credential has no access_token in {path}")
        return token, cred.get("account_id", "")

    @staticmethod
    def _headers(token: str, account_id: str) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "originator": "codex_cli_rs",
            "OpenAI-Beta": "responses=experimental",
        }
        if account_id:
            headers["Chatgpt-Account-Id"] = account_id
        return headers

    @staticmethod
    def _chat_result(data: dict[str, Any]) -> ChatResult:
        text = _response_text(data)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def is_openai_codex_model(model: str | None) -> bool:
    if not model:
        return False
    lower = model.lower()
    return lower.startswith("openai-codex:") or lower.startswith("openai-codex/")


def create_chat_model(
    *,
    model: str,
    max_tokens: int | None = None,
    api_key: str | None = None,
    tags: list[str] | None = None,
) -> BaseChatModel:
    if is_openai_codex_model(model):
        return ChatOpenAICodex(model=model, max_tokens=max_tokens)

    from langchain.chat_models import init_chat_model

    return init_chat_model(
        model=model,
        max_tokens=max_tokens,
        api_key=api_key,
        tags=tags,
    )


def _auth_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_path = os.getenv("PICOCLAW_OPENAI_AUTH_FILE") or os.getenv("OPENAI_CODEX_AUTH_FILE")
    if env_path:
        return Path(env_path).expanduser()
    home = os.getenv("PICOCLAW_HOME")
    if home:
        return Path(home).expanduser() / "auth.json"
    return Path.home() / ".picoclaw" / "auth.json"


def _read_auth_store(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"auth file not found: {path}") from exc


def _write_auth_store(path: Path, store: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(path)


def _needs_refresh(cred: dict[str, Any]) -> bool:
    expires_at = cred.get("expires_at")
    if not expires_at:
        return False
    try:
        ts = str(expires_at).replace("Z", "+00:00")
        if "." in ts:
            head, tail = ts.split(".", 1)
            frac = ""
            suffix = ""
            for char in tail:
                if char.isdigit():
                    frac += char
                else:
                    suffix = tail[len(frac) :]
                    break
            ts = f"{head}.{frac[:6]}{suffix}"
        expires = datetime.fromisoformat(ts).timestamp()
    except Exception:
        return False
    return time.time() + 300 >= expires


def _refresh_credential(cred: dict[str, Any]) -> dict[str, Any]:
    refresh_token = cred.get("refresh_token")
    if not refresh_token:
        raise RuntimeError("openai OAuth credential needs refresh but has no refresh_token")

    response = httpx.post(
        OPENAI_OAUTH_TOKEN_URL,
        data={
            "client_id": OPENAI_CODEX_CLIENT_ID,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "scope": "openid profile email",
        },
        timeout=60,
    )
    _raise_for_status(response)
    data = response.json()

    refreshed = dict(cred)
    refreshed["access_token"] = data["access_token"]
    refreshed["refresh_token"] = data.get("refresh_token") or refresh_token
    if expires_in := data.get("expires_in"):
        refreshed["expires_at"] = _format_expires_at(int(expires_in))
    return refreshed


def _format_expires_at(expires_in: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=expires_in)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def _strip_openai_codex_prefix(model: str) -> str:
    if model.startswith("openai-codex/"):
        return model.split("/", 1)[1]
    if model.startswith("openai-codex:"):
        return model.split(":", 1)[1]
    return model


def _raise_for_status(response: httpx.Response) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        body = exc.response.text
        raise RuntimeError(
            f"openai-codex request failed: {exc.response.status_code} {body}"
        ) from exc


def _parse_sse_lines(lines: Any) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    for line in lines:
        if not line:
            continue
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        events.append(json.loads(payload))
    return _collapse_response_events(events)


async def _parse_async_sse_lines(lines: Any) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    async for line in lines:
        if not line:
            continue
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        events.append(json.loads(payload))
    return _collapse_response_events(events)


def _collapse_response_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    final_data: dict[str, Any] | None = None
    output_text_parts: list[str] = []

    for event in events:
        event_type = event.get("type")
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if delta:
                output_text_parts.append(delta)
        elif event_type == "response.completed":
            final_data = event.get("response") or {}
        elif event_type == "response.error":
            err = event.get("error") or event
            raise RuntimeError(f"openai-codex response error: {err}")

    if final_data is None:
        return {"output_text": "".join(output_text_parts)}

    if output_text_parts and not final_data.get("output_text"):
        final_data = dict(final_data)
        final_data["output_text"] = "".join(output_text_parts)
    return final_data


def _response_text(data: dict[str, Any]) -> str:
    if text := data.get("output_text"):
        return str(text)

    output = data.get("output")
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            content = item.get("content") if isinstance(item, dict) else None
            if not isinstance(content, list):
                continue
            for chunk in content:
                if isinstance(chunk, dict):
                    if chunk.get("type") == "output_text" and chunk.get("text"):
                        parts.append(str(chunk["text"]))
                    elif chunk.get("text"):
                        parts.append(str(chunk["text"]))
        if parts:
            return "".join(parts)
    return ""
