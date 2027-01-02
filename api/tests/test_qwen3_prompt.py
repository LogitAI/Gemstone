""" The system prompt of Qwen3: the short one while it thinks, the longer one while it does not (SPEC S1.7). """
import pytest

from api.src.main.harness import ChatHistory, Harness
from api.src.main.harness.profiles import system_prompt, system_prompt_without_thinking
from api.src.main.models.qwen3 import Qwen3Model


@pytest.mark.parametrize("said, prompt, settings, wanted", [
    ([], "Hi", {}, system_prompt),
    ([], "Hi", {"chat_template_kwargs": {"enable_thinking": True}}, system_prompt),
    ([], "Hi", {"chat_template_kwargs": {"enable_thinking": False}}, system_prompt_without_thinking),
    ([], "Hi /no_think", {}, system_prompt_without_thinking),
    (["Hi /no_think"], "And now?", {}, system_prompt_without_thinking),
    (["Hi /no_think"], "And now? /think", {}, system_prompt),
    ([], "Hi", {"system_prompt": "Mine."}, "Mine."),
    ([], "Hi", {"system_prompt": ""}, ""),
])
def test_the_prompt_follows_the_mode(said, prompt, settings, wanted):
    used = []

    def engine(messages, **kwargs):
        used.append("".join(m["content"] for m in messages[:-1] if m["role"] == "system" and "local time" not in m["content"]))
        yield "Hello"

    history = ChatHistory()
    history.extend([{"role": "user", "content": text} for text in said])
    list(Harness(Qwen3Model(engine=engine)).chat(history, prompt, **settings))
    assert used == [wanted]


def test_the_prompt_for_thinking_is_the_short_one():
    assert len(system_prompt) * 3 < len(system_prompt_without_thinking)
