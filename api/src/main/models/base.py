from dataclasses import dataclass

from ..engine import Engine


@dataclass
class Tags:
    """
    Tags for the model, used for filtering and searching.
    """
    REASONING: str = "<think>"
    REASONING_END: str = "</think>"
    TOOLCALL: str = "<tool_call>"
    TOOLCALL_END: str = "</tool_call>"


class BaseModel:
    """
    What belongs to a model itself: its engine, its sampling defaults and the tags it writes. What the chat
    puts around it, instructions and tools, belongs to the harness (`harness/profiles.py`). The registry
    (`registry.py`, SPEC S1.14) creates one per loaded engine and owns its lifetime; a model class is not a
    singleton.
    """
    model_id = ""
    context_length = 0
    engine_options: dict = {}  # extra keyword arguments for Engine (dtype, device, quantization, ...)
    sampling: dict = dict(
        temperature=0.2, top_p=0.95, top_k=40, min_p=0.05, typical_p=1.0, repeat_penalty=1.0, max_new_tokens=1024,
    )
    special_tags = Tags()

    def __init__(self, engine: Engine | None = None):
        self.runtime = engine if engine is not None else self._create_engine()

    def _create_engine(self) -> Engine:
        from .. import settings
        return Engine(self.model_id, context_length=self.context_length or None,
                      **settings.engine_options(self.engine_options))
