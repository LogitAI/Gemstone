""" The system prompt of Qwen3: the short one while it thinks, the longer one while it does not (SPEC S1.7). """
import pytest

from api.src.main.models.base import BaseModel
from api.src.main.models.config import ChatHistory
from api.src.main.models.qwen3.model import Qwen3Model, system_prompt, system_prompt_without_thinking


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
def test_the_prompt_follows_the_mode(monkeypatch, said, prompt, settings, wanted):
    used = []
    monkeypatch.setattr(BaseModel, "chat", lambda self, **kw: used.append(kw["system_prompt"]))
    history = ChatHistory()
    history.extend([{"role": "user", "content": text} for text in said])
    Qwen3Model.chat(Qwen3Model.__new__(Qwen3Model), history, prompt, **settings)
    assert used == [wanted]


def test_the_prompt_for_thinking_is_the_short_one():
    assert len(system_prompt) * 3 < len(system_prompt_without_thinking)
