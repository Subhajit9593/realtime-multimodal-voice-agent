"""Prompt layout with conversation memory: llm.video_first keeps the visual prefix stable."""

from __future__ import annotations

from voice_agent.llm.prompt import ConversationHistory, build_messages

IMG = "data:image/jpeg;base64,AAAA"


def _history(n: int) -> ConversationHistory:
    h = ConversationHistory(4)
    for i in range(n):
        h.add(f"question {i}?", f"answer {i}.", i)
    return h


def test_without_history_both_layouts_are_the_same():
    h = _history(0)
    assert build_messages("sys", h, [IMG], "Q?") == build_messages(
        "sys", h, [IMG], "Q?", video_first=True
    )


def test_video_first_puts_the_conversation_after_the_visual_input():
    msgs = build_messages("sys", _history(2), [IMG], "Q?", video_first=True)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    first = msgs[1]["content"]
    assert first[0]["image_url"]["url"] == IMG and first[1]["text"] == "question 0?"
    assert msgs[2]["content"] == "answer 0." and msgs[3]["content"] == "question 1?"
    assert msgs[-1]["content"] == [{"type": "text", "text": "Q?"}]
    # the default layout puts the history in front of the image
    old = build_messages("sys", _history(2), [IMG], "Q?")
    assert [m["role"] for m in old][:3] == ["system", "user", "assistant"]
    assert old[1]["content"] == "question 0?" and old[-1]["content"][0]["image_url"]["url"] == IMG


def test_video_first_keeps_the_visual_prefix_when_the_history_grows():
    # the visual part (system + first user message up to the image) is the same before and
    # after a new exchange; with the default layout the first user message changes
    before = build_messages("sys", _history(1), [IMG], "", video_first=True)
    after = build_messages("sys", _history(2), [IMG], "", video_first=True)
    assert before[:2] == after[:2]
    old_before = build_messages("sys", _history(1), [IMG], "")
    old_after = build_messages("sys", _history(2), [IMG], "")
    assert old_before[1] == old_after[1]  # "question 0?" ...
    assert len(old_after) > len(old_before)  # ... but more history before the image
    # prewarm ("" question) and answer share everything except the last message
    ans = build_messages("sys", _history(2), [IMG], "Q?", video_first=True)
    assert ans[:-1] == after[:-1]
