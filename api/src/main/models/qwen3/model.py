from ..base import BaseModel


class Qwen3Model(BaseModel):
    """ Qwen3-0.6B, with the sampling its authors recommend. """
    model_id = "Qwen/Qwen3-0.6B"
    context_length = 40960  # the most it was trained for
    sampling = dict(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0, typical_p=1.0, repeat_penalty=1.0, max_new_tokens=0,
    )
