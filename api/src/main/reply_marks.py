"""
The marks of Gemma 4's replies in the form the rest of Gemstone reads (SPEC S1.10). Qwen3 writes `<think>` and
`<tool_call>` as text. Gemma 4 writes single special tokens, which decoding drops with the others: its thoughts ran into
the answer, and a call came out as `call:now{zone:Asia/Seoul}` without the quotes that say where a string ends.
"""
from typing import Any, Dict, List, Sequence, Union

QUOTE = '<|"|>'  # around a string in a call of Gemma 4
_MARKS = {"<|channel>": "<think>", "<channel|>": "</think>", "<|tool_call>": "<tool_call>", "<tool_call|>": "</tool_call>", QUOTE: QUOTE}
_CHANNEL = "thought"  # the name of the channel stands after `<|channel>`, on the same line


class ReplyMarks:
    """ What one tokenizer's special tokens stand for. Empty, and without effect, where it does not have all of them. """

    def __init__(self, tokenizer: Any):
        vocabulary = getattr(tokenizer, "added_tokens_encoder", None)
        complete = isinstance(vocabulary, dict) and all(token in vocabulary for token in _MARKS)
        self.by_id: Dict[int, str] = {vocabulary[token]: mark for token, mark in _MARKS.items()} if complete else {}

    def decode(self, decode, tokens: Union[int, Sequence[int]]) -> str:
        """ The text of `tokens` with the marks in it; `decode` is the tokenizer's own, for the tokens in between. """
        out, part, mark = [], [], ""
        if getattr(tokens, "ndim", None) == 0 or isinstance(tokens, int):  # one token, as the streamer of transformers 5.27 asks
            tokens = [int(tokens)]

        def close():
            text = decode(part, skip_special_tokens=True) if part else ""
            if mark == "<think>":
                text = text[len(_CHANNEL):] if text.startswith(_CHANNEL) else "" if _CHANNEL.startswith(text) else text
            out.append(text)

        for token in tokens:
            if (new := self.by_id.get(int(token))) is None:
                part.append(token)
                continue
            close()
            out.append(new)
            part, mark = [], new
        close()
        return "".join(out)

    def thinks_already(self, prompt: List[int]) -> bool:
        """ Whether the prompt ends inside a thought, as Gemma 4's does after a tool's result. """
        for token in reversed(prompt):
            if mark := self.by_id.get(token):
                return mark == "<think>"
        return False
