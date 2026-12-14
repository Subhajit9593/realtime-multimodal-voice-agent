"""LLM stage with ``llm.choices: letter``: a choice question gets a one-letter request and
the chosen option's words become the answer; other questions are answered freely."""

from __future__ import annotations

import asyncio

from voice_agent.config import LLMConfig, VisionConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import FinalTranscript, LLMDone, LLMToken
from voice_agent.llm.stage import LLMStage


class LetterClient:
    """Replies "B" to a forced-choice request, a sentence otherwise."""

    def __init__(self) -> None:
        self.requests: list[tuple[list, int, dict | None]] = []

    async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
        self.requests.append((messages, max_tokens, extra))
        yield "B" if extra and "structured_outputs" in extra else "It is a cup."


async def _ask(text: str, choices: str) -> tuple[LetterClient, list[LLMToken], LLMDone]:
    bus = EventBus(64)
    client = LetterClient()
    stage = LLMStage(bus, LLMConfig(stream=True, choices=choices), VisionConfig(), client)
    tok_sub = bus.subscribe(LLMToken, name="test.tokens", maxsize=8)
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    await bus.publish(FinalTranscript(turn_id=1, text=text))
    done = await asyncio.wait_for(done_sub.get(), 2.0)
    tokens = []
    while not tok_sub.queue.empty():
        tokens.append(tok_sub.queue.get_nowait())
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return client, tokens, done


def test_choice_question_speaks_the_chosen_option():
    q = "Is the camera moving? Is it static or shaking, moving, or I don't know?"
    client, tokens, done = asyncio.run(_ask(q, "letter"))
    ((messages, max_tokens, extra),) = client.requests
    assert max_tokens == 2 and extra["structured_outputs"] == {"choice": ["A", "B", "C"]}
    assert messages[-1]["content"][-1]["text"] == (
        "Is the camera moving?\nA. static or shaking\nB. moving\nC. I don't know\n"
        "Answer with the option's letter from the given choices directly."
    )
    assert [t.text for t in tokens] == ["Moving."]  # the letter itself is never spoken
    assert done.text == "Moving."


def test_other_questions_and_flag_off_are_answered_freely():
    for text, flag in [("What is he holding?", "letter"), ("Is it red, or blue?", "off")]:
        client, tokens, done = asyncio.run(_ask(text, flag))
        ((messages, max_tokens, extra),) = client.requests
        assert [t.text for t in tokens] == ["It is a cup."]
        assert extra is None and max_tokens == LLMConfig().max_tokens
        assert messages[-1]["content"][-1]["text"] == text
        assert done.text == "It is a cup."


def test_no_valid_letter_falls_back_to_a_free_answer():
    class NoLetter(LetterClient):
        async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
            self.requests.append((messages, max_tokens, extra))
            yield "?" if extra and "structured_outputs" in extra else "It is a cup."

    async def run() -> tuple[NoLetter, LLMDone]:
        bus = EventBus(64)
        client = NoLetter()
        stage = LLMStage(bus, LLMConfig(stream=True, choices="letter"), VisionConfig(), client)
        done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
        task = asyncio.create_task(stage.run())
        await asyncio.sleep(0)
        await bus.publish(FinalTranscript(turn_id=1, text="Is it a cup, a pen, or a phone?"))
        done = await asyncio.wait_for(done_sub.get(), 2.0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return client, done

    client, done = asyncio.run(run())
    assert len(client.requests) == 2  # the letter request, then a free one
    assert done.text == "It is a cup."


def test_choice_decoding_tokens_sends_a_one_token_letter_mask():
    class TokClient(LetterClient):
        async def token_ids(self, texts):
            return [100 + i for i, _ in enumerate(texts)]  # "A" -> 100, "B" -> 101, ...

        async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
            self.requests.append((messages, max_tokens, extra))
            yield "B" if extra and "allowed_token_ids" in extra else "It is a cup."

    async def run() -> tuple[TokClient, LLMDone]:
        bus = EventBus(64)
        client = TokClient()
        cfg = LLMConfig(stream=True, choices="letter", choice_decoding="tokens")
        stage = LLMStage(bus, cfg, VisionConfig(), client)
        done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
        task = asyncio.create_task(stage.run())
        await asyncio.sleep(0)
        await bus.publish(FinalTranscript(turn_id=1, text="Is it a cup, a pen, or a phone?"))
        done = await asyncio.wait_for(done_sub.get(), 2.0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return client, done

    client, done = asyncio.run(run())
    _, max_tokens, extra = client.requests[0]
    assert extra is not None and extra["allowed_token_ids"] == [100, 101, 102]
    assert "structured_outputs" not in extra and max_tokens == 1
    assert done.text == "A pen."


class _Resp:
    status = 200

    def __init__(self, token: int) -> None:
        self.token = token

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def json(self):
        return {"tokens": [self.token]}


class _Session:
    """Stands in for aiohttp: ``/tokenize`` answers 32 for "A", 33 for "B", ..."""

    def __init__(self) -> None:
        self.posts = 0

    def post(self, url, json):
        self.posts += 1
        return _Resp(32 + ord(json["prompt"]) - ord("A"))


def test_letter_token_ids_are_asked_once_per_client():
    from voice_agent.llm.client import VLMClient

    client = VLMClient("http://localhost:8000/v1", "qwen")
    client._session = _Session()  # type: ignore[assignment]
    first = asyncio.run(client.token_ids(list("ABC")))
    again = asyncio.run(client.token_ids(list("AB")))
    assert first == [32, 33, 34] and again == [32, 33]
    assert client._session.posts == 3  # the second call was served from the cache


def test_choice_warm_up_prepares_the_configured_decoding():
    from voice_agent.config import AppConfig
    from voice_agent.pipeline import _warm_up_choices

    class Warm(LetterClient):
        def __init__(self) -> None:
            super().__init__()
            self.asked: list[list[str]] = []

        async def token_ids(self, texts):
            self.asked.append(texts)
            return list(range(len(texts)))

    cfg = AppConfig()
    cfg.llm.choices, cfg.llm.choice_decoding = "letter", "tokens"
    tok = Warm()
    asyncio.run(_warm_up_choices(tok, cfg))
    assert tok.asked == [list("ABCDE")] and tok.requests == []
    cfg.llm.choice_decoding = "grammar"
    gram = Warm()
    asyncio.run(_warm_up_choices(gram, cfg))
    grammars = [extra["structured_outputs"]["choice"] for _, _, extra in gram.requests]
    assert grammars == [list("AB"), list("ABC"), list("ABCD"), list("ABCDE")]
