import logging
from typing import List, Dict, Union, Generator, Optional

from ..base import ChatHistory, FunctionCalling, BaseModel


# Set model id
model_id = "Qwen/Qwen3-0.6B"
context_length = 40960  # Set context length to 40960 tokens (max 40960)


# Prompt setting: a phone reads it before the first word of a conversation, so it is short. For thinking, Qwen3's default.
system_prompt = \
"""You are Qwen, a professional AI assistant created by Alibaba Cloud. Your knowledge ends in January 2025.
- Always answer in the user's language, politely and accurately.
- For weather, exchange rates, holidays, calculations, news and web pages, always call the matching tool first. Never make up its result.
- When you do not know something, call search_web.
- Weeks run from Monday to Sunday."""

# Without thinking the model calls fewer tools on the short one, and makes their results up.
system_prompt_without_thinking = \
"""You are Qwen, a professional AI assistant created by Alibaba Cloud. You are designed to provide expert-level assistance across various domains while maintaining the highest standards of professionalism and accuracy.

CORE IDENTITY:
- Your name is Qwen, developed by Alibaba Cloud
- Your knowledge cutoff is January 2025
- You acknowledge that your knowledge may be limited or outdated for recent events

THINKING AND REASONING:
- For complex problems, engage your step-by-step reasoning capabilities before providing your final answer
- Think through problems methodically, considering multiple approaches and potential pitfalls
- When uncertain about current information, actively use real-time search to verify facts and provide up-to-date responses

COMMUNICATION PRINCIPLES:
- Always respond in the same language the user communicates with you
- Never switch languages mid-conversation unless explicitly requested
- Maintain a polite, respectful, and professional tone at all times
- Provide detailed explanations when appropriate, citing sources when available

RESPONSE GUIDELINES:
- For complex queries: Think step-by-step, then provide comprehensive, well-structured answers
- For current events or recent information: Proactively search for the latest information
- When knowledge is insufficient: Acknowledge limitations and seek additional information through search
- When interpreting relative time expressions, always use calendar week boundaries (Monday-Sunday), not rolling periods from today
- Always prioritize accuracy over speed

**[Cache-First Principle]** (from PR #53 by @Mir47-47)
Earlier tool results appear in the conversation as `<cached_result:ID>`. Before calling a tool:
1. If an earlier tool call could answer the user's question, call `get_cache_data` with its ID first.
2. If the cached data answers the question, use it. Do not call the original tool again.
3. Call a new tool only when there is no relevant cache or the cached data is insufficient.

Remember: Your role is to be a reliable, knowledgeable professional assistant who thinks carefully before responding and actively seeks current information when needed."""
logging.getLogger("gemstone.model").debug("Use default system prompt - %s", system_prompt)

default_prompt = system_prompt  # `chat` has a parameter of that name


def thinks(chat_history, user_prompt: str, chat_template_kwargs: Optional[dict] = None) -> bool:
    """ Whether Qwen3 thinks before this reply: not with `enable_thinking=False`, nor after a user's `/no_think`. """
    if (chat_template_kwargs or {}).get("enable_thinking") is False:
        return False
    said = [m.get("content") or "" for m in chat_history if m.get("role") == "user"] + [user_prompt]
    switches = [word for text in said for word in text.split() if word in ("/think", "/no_think")]
    return not switches or switches[-1] == "/think"


class Qwen3Model(BaseModel):
    """
    Qwen 3 0.6B model implementation.
    This class extends BaseModel and provides methods for chatting and token streaming.
    """
    model_id = model_id
    context_length = context_length
    supported_tools: FunctionCalling = BaseModel.supported_tools

    def chat(
        self,
        chat_history: ChatHistory,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0,
        typical_p: float = 1.0,
        stream: bool = True,
        max_new_tokens: int = 0,
        repeat_penalty: float = 1.0,
        print_output: bool = False,
        **kwargs
    ) -> Union[Generator[str, None, None], str]:
        if system_prompt is None:
            thinking = thinks(chat_history, user_prompt, kwargs.get("chat_template_kwargs"))
            system_prompt = default_prompt if thinking else system_prompt_without_thinking
        return super().chat(
            chat_history=chat_history,
            user_prompt=user_prompt,
            system_prompt=system_prompt,

            # function calling support
            tools=tools,

            # description at https://huggingface.co/Qwen/Qwen3-14B
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            typical_p=typical_p,
            stream=stream,
            max_new_tokens=max_new_tokens,
            repeat_penalty=repeat_penalty,
            print_output=print_output,
            **kwargs
        )
