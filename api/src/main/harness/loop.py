"""
The loop of Gemstone's own harness: ask the model, run the tools it calls, ask again (SPEC S1.4, S1.6).

It asks the engine as the OpenAI and Ollama routes do, with messages and tools in and text out. What it puts
around the user's messages comes from the model's profile (`profiles.py`).
"""
import logging
import re
from re import finditer, DOTALL
from typing import Generator, Optional, List, Dict, Union

from ..engine import ModelBusy, PromptTooLong
from .calls import FunctionCallResult
from .history import ChatHistory
from .profiles import Profile, profile_for
from .results import show_results

log = logging.getLogger("gemstone.harness")


class Harness:
    """ One for each reply; it holds nothing between them. """

    def __init__(self, model, profile: Optional[Profile] = None):
        self.model = model
        self.profile = profile if profile is not None else profile_for(model.model_id)
        self.special_tags = model.special_tags

    def parse_tool_calling(
        self,
        outputs,
        chat_history: ChatHistory,
        tools: List[Dict[str, str]],
        stream: bool = True,
        print_output: bool = False,
        tool_call_caches: Optional[dict] = None
    ) -> Union[Generator[str, None, None], str]:
        """ Parse tool calling from the model's output """
        result_obj = FunctionCallResult()
        result_obj.register_tools(tools, self.profile.tools.implementations)

        if stream:
            started = False
            buffer = ""
            for word in outputs:
                if self.special_tags.TOOLCALL in word:  # Start of a tool call
                    started = True
                    if buffer:
                        buffer = ""
                elif self.special_tags.TOOLCALL_END in word:  # End of a tool call
                    if buffer:
                        result_obj.stage(
                            buffer,
                            (self.special_tags.TOOLCALL, self.special_tags.TOOLCALL_END),
                            tool_call_caches
                        )
                        state = result_obj.state
                        if state is not None:
                            yield state
                    buffer = ""
                    started = False
                else:
                    if started:
                        buffer += word
                        state = result_obj.state
                        if state is not None:
                            yield state
                    else:
                        yield word
        else:
            original_outputs = outputs
            outputs = outputs.replace(self.special_tags.TOOLCALL, "").replace(self.special_tags.TOOLCALL_END, "")

            for match in finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", original_outputs, DOTALL):
                json_string = match.group(1)  # Extract the JSON string from the match
                outputs.replace(json_string, "")  # Remove the tool call from the output
                result_obj.stage(
                    json_string,
                    (self.special_tags.TOOLCALL, self.special_tags.TOOLCALL_END),
                    tool_call_caches
                )

        # Finalize the tool calls
        waiting = False
        while True:
            queued = len(result_obj.job_list)
            final_result = result_obj.finalize(
                chat_history,
                (self.special_tags.TOOLCALL, self.special_tags.TOOLCALL_END)
            )
            if queued > 0 and final_result is False and not waiting:
                waiting = True
                log.debug("Waiting for %d tool call(s) to finish", queued)
            if final_result is False:
                result_obj.wait(0.1)  # sleeps until a tool finishes
                continue
            if queued > 0:
                log.debug("Tool calls are finalized")

            if stream:
                yield final_result
                break
            else:
                return outputs + final_result

    def chat(
        self,
        chat_history: ChatHistory,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, str]]] = None,
        stream: bool = True,
        tool_call_caches: Optional[dict] = None,
        tool_result_views: Optional[dict] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """ The reply to `user_prompt`, piece by piece.

        Args:
            chat_history (ChatHistory): What was said before; the prompt and the tools' messages are added to it.
            user_prompt (str): User prompt
            system_prompt (str, optional): In place of the instructions of the model's profile.
            tools (Optional[List[Dict[str, str]]], optional): In place of the profile's. An empty list means none.
            stream (bool, optional): Stream. Defaults to True.
            tool_call_caches (dict, optional): The session's tool-result cache (call id -> result).
            tool_result_views (dict, optional): What the session's prompts show of each stored result (`results.py`).
            **kwargs: Settings of the engine, in place of the model's sampling defaults. Prompts and answers are
                logged at DEBUG (GEMSTONE_LOG_LEVEL=DEBUG).
        """
        if system_prompt is None:
            system_prompt = self.profile.instructions(chat_history, user_prompt, kwargs.get("chat_template_kwargs"))
        if tool_result_views is None:
            tool_result_views = {}  # for the rounds of this reply

        def adaptive_special_tag_buffering(outs, wait_tokens_for=6):
            """
            Adaptive buffering for special tags in the output stream.
            Needed for models that uses fine-grained tokenizer which can produce special tags separately.
            """
            buffer = ""
            patient = wait_tokens_for
            for wd in outs:
                if "<" in wd or buffer:  # Start of special tag
                    patient -= 1
                    buffer += wd
                    if ">" in buffer or patient == 0:  # Incomplete tag
                        yield buffer
                        buffer = ""
                        patient = wait_tokens_for
                else:
                    yield wd

        tag_pattern = re.compile("(" + "|".join(re.escape(t) for t in (
            self.special_tags.REASONING, self.special_tags.REASONING_END,
            self.special_tags.TOOLCALL, self.special_tags.TOOLCALL_END,
        )) + ")")

        def split_special_tags(outs):
            """
            Give every special tag a frame of its own. The app matches `<think>`/`</think>` exactly, and a
            streamer that emits at word boundaries glues tags to whitespace or text (`'<think>\\n'`).
            """
            for wd in outs:
                for piece in tag_pattern.split(wd):
                    if piece:
                        yield piece

        initial_operation = True
        function_called = True
        while function_called:
            function_called = False

            prompt = chat_history.create_prompt(system_prompt, user_prompt)
            if user_prompt is not None:
                chat_history.append("user", user_prompt)
            else:
                prompt = prompt[:-1]  # Remove the last user prompt if it's None
            user_prompt = None  # Reset user prompt to None after appending

            if initial_operation and log.isEnabledFor(logging.DEBUG):
                log.debug("PROMPT:\n%s", "\n".join(str(line) for line in prompt))
            if initial_operation:
                initial_operation = False
                # TODO: Add kv cache control for tool-calling here

            tools = tools if tools is not None else self.profile.tools.schemas

            generation_kwargs = dict(
                self.model.sampling,
                messages=prompt,
                tools=tools if tools else None,
                stream=stream,
            )
            generation_kwargs.update(kwargs)
            generation_kwargs["messages"] = show_results(
                prompt, tool_call_caches, tool_result_views, self.model.runtime, tools=generation_kwargs["tools"],
                answer=generation_kwargs.get("max_new_tokens") or 0, template_kwargs=kwargs.get("chat_template_kwargs"),
                memory_room=getattr(kwargs.get("session_kv"), "room", None))
            outputs = self.parse_tool_calling(
                split_special_tags(adaptive_special_tag_buffering(self.model.runtime(**generation_kwargs))),
                chat_history=chat_history,
                tools=tools,
                stream=stream,
                tool_call_caches=tool_call_caches
            )

            if stream:
                answer = []
                try:
                    for word in outputs:
                        if word:
                            if self.special_tags.TOOLCALL in word and self.special_tags.TOOLCALL_END in word:
                                function_called = True  # flag on
                            answer.append(word)
                            yield word
                except PromptTooLong as e:
                    log.warning("Chat refused: %s", e)
                    message = f"\n\nERROR: {e} Please shorten your message, or start a new chat."
                    answer.append(message)
                    yield message
                except ModelBusy:
                    raise  # the server maps it to 503 / WebSocket close 1013, so it must not become text
                except Exception as e:  # never let a failure kill the stream without a message
                    log.exception("Chat failed")
                    message = f"\n\nERROR: {type(e).__name__} - Something went wrong while processing the chat.\n{e}"
                    answer.append(message)
                    yield message
                finally:
                    if log.isEnabledFor(logging.DEBUG):
                        log.debug("ANSWER:\n%s", "".join(answer))
            else:
                if self.special_tags.TOOLCALL in outputs and self.special_tags.TOOLCALL_END in outputs:
                    function_called = True  # flag on
                log.debug("ANSWER:\n%s", outputs)
