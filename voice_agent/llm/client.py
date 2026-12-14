"""Async client for the vLLM OpenAI-compatible chat endpoint.

One method, :meth:`VLMClient.generate`, yields text pieces as they arrive:

* ``stream=True``  - Server-Sent Events: one piece per few tokens, as generated;
* ``stream=False`` - a single piece with the full answer (baseline).

Cancellation: if the consuming task is cancelled, the ``async with`` block closes the
HTTP connection, and vLLM aborts the request (frees the GPU) when the client goes away.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

import aiohttp


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class Generation:
    """Filled in while :meth:`VLMClient.generate` runs."""

    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None


class VLMClient:
    def __init__(self, base_url: str, model: str, timeout_s: float = 30.0) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._session: aiohttp.ClientSession | None = None
        self._token_ids: dict[str, int] = {}  # token_ids(): asked once per text

    async def __aenter__(self) -> VLMClient:
        self._session = aiohttp.ClientSession(timeout=self.timeout)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._session is not None:
            await self._session.close()

    async def generate(
        self,
        messages: list[dict[str, Any]],
        gen: Generation,
        *,
        max_tokens: int,
        temperature: float,
        stream: bool,
        extra: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield the answer text, piece by piece (``extra``: more request fields)."""
        assert self._session is not None, "use `async with VLMClient(...)`"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        body.update(extra or {})

        async with self._session.post(self.url, json=body) as resp:
            if resp.status != 200:
                raise RuntimeError(f"VLM HTTP {resp.status}: {(await resp.text())[:500]}")
            if not stream:
                data = await resp.json()
                self._read_usage(data, gen)
                gen.finish_reason = data["choices"][0].get("finish_reason")
                yield data["choices"][0]["message"]["content"] or ""
                return
            async for raw in resp.content:  # one SSE line at a time
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                self._read_usage(chunk, gen)
                for choice in chunk.get("choices", []):
                    if choice.get("finish_reason"):
                        gen.finish_reason = choice["finish_reason"]
                    piece = choice.get("delta", {}).get("content")
                    if piece:
                        yield piece

    async def token_ids(self, texts: list[str]) -> list[int]:
        """The token id of each text, which must be a single token (vLLM's ``/tokenize``).
        Cached: the client is shared by every session, so each text is asked once."""
        assert self._session is not None, "use `async with VLMClient(...)`"
        url = self.url.rsplit("/v1/", 1)[0] + "/tokenize"
        ids = []
        for text in texts:
            if text in self._token_ids:
                ids.append(self._token_ids[text])
                continue
            body = {"model": self.model, "prompt": text, "add_special_tokens": False}
            async with self._session.post(url, json=body) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"tokenize HTTP {resp.status}: {(await resp.text())[:200]}")
                tokens = (await resp.json())["tokens"]
            if len(tokens) != 1:
                raise ValueError(f"{text!r} is {len(tokens)} tokens, not one")
            self._token_ids[text] = tokens[0]
            ids.append(tokens[0])
        return ids

    @staticmethod
    def _read_usage(data: dict[str, Any], gen: Generation) -> None:
        usage = data.get("usage")
        if usage:
            gen.usage = Usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
