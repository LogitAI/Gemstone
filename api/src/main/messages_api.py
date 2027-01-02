"""
Anthropic-compatible API (SPEC S1.19): `POST /v1/messages` and `/v1/messages/count_tokens`, so that Claude Code and other clients of that API can use
a local model. The subset is Ollama's: text, tools, `tool_use` and `tool_result` blocks, thinking, streaming events.

Like the other public routes it is serving only: no prompt, no tool and no change of ours, and no tool is ever run
here. What a block cannot be turned into for the model is refused with its reason, not left out.
"""
from typing import Any, Dict, List, Optional, Tuple, Union
import asyncio
import json
import logging
import uuid

import anyio
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel as Schema, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool

from . import registry as registry_module
from . import security
from .leases import LeasedStreamingResponse, acquire, once
from .openai_api import SAMPLING_PARAMETERS, Generation, _model_defaults, count_prompt
from .registry import ModelBusy, ModelUnavailable, PromptTooLong, in_catalogue, parse_keep_alive, unknown_model_message

logger = logging.getLogger("gemstone.api")


router = APIRouter(prefix="/v1")

PING_EVERY = 10.0  # seconds without an event, while a long prompt is read or a call is written
ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error",
               503: "overloaded_error", 529: "overloaded_error"}


class MessagesError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.body = dict(type="error", error=dict(type=ERROR_TYPES.get(status, "api_error"), message=message),
                         request_id=f"req_{uuid.uuid4().hex[:24]}")

    def response(self) -> JSONResponse:
        return JSONResponse(status_code=self.status, content=self.body)


class MessagesRequest(Schema):
    model_config = ConfigDict(extra="allow")

    model: str
    max_tokens: int
    messages: List[Dict[str, Any]]
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Dict[str, Any]] = None
    thinking: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    stream: bool = False


class CountRequest(MessagesRequest):
    max_tokens: int = 1  # a count has none


# --- request ------------------------------------------------------------------------------------

def _refuse(model: str, kind: Any, where: str) -> MessagesError:
    return MessagesError(400, f"{where}: the model '{model}' reads text only here, so it cannot take a block of type {kind!r}.")


def _text(content: Any, model: str, where: str) -> str:
    """ The text of a string or of a list of text blocks, one after the other as they are. """
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise MessagesError(400, f"{where}: must be a string or a list of blocks.")
    for at, block in enumerate(content):
        if not isinstance(block, dict) or block.get("type") != "text":
            raise _refuse(model, block.get("type") if isinstance(block, dict) else type(block).__name__, f"{where}.{at}")
    return "".join(block.get("text") or "" for block in content)


def _function(tool: Dict[str, Any]) -> Dict[str, Any]:
    return dict(type="function", function=dict(name=tool["name"], description=tool.get("description") or "",
                                               parameters=tool.get("input_schema") or dict(type="object", properties={})))


def _result(block: Dict[str, Any], model: str, where: str, tools: Dict[str, Any], loaded: set) -> Dict[str, Any]:
    """ A `tool_result` block as a `tool` message. A `tool_reference` in it stands for that tool's definition. """
    content = block.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "tool_reference":
                name = part.get("tool_name")
                if name not in tools:
                    raise MessagesError(400, f"{where}: tool_reference names an unknown tool: {name!r}.")
                loaded.add(name)
                parts.append(dict(type="text", text=json.dumps(_function(tools[name])["function"], ensure_ascii=False) + "\n"))
            else:
                parts.append(part)
        content = parts
    text = _text(content, model, f"{where}.content")
    if block.get("is_error") and not text:
        text = "Error"
    return dict(role="tool", tool_call_id=block.get("tool_use_id"), content=text)


def engine_messages(req: MessagesRequest) -> Tuple[List[Dict[str, Any]], set]:
    """ The chat-template messages of a request, and the names of the deferred tools it has loaded. """
    known = {tool.get("name"): tool for tool in req.tools or ()}
    loaded: set = set()
    out = []
    if system := _text(req.system, req.model, "system"):
        out.append(dict(role="system", content=system))
    for i, message in enumerate(req.messages):
        role, content, where = message.get("role"), message.get("content"), f"messages.{i}"
        if role not in ("user", "assistant", "system"):
            raise MessagesError(400, f"{where}.role: must be 'user', 'assistant' or 'system', not {role!r}.")
        if not isinstance(content, list):
            out.append(dict(role=role, content=_text(content, req.model, f"{where}.content")))
            continue
        texts, thoughts, calls = [], [], []
        for at, block in enumerate(content):
            kind, place = block.get("type") if isinstance(block, dict) else type(block).__name__, f"{where}.content.{at}"
            if kind == "text":
                texts.append(block)
            elif kind == "tool_result" and role == "user":
                if texts:  # the blocks stay in the order the client gave
                    out.append(dict(role=role, content=_text(texts, req.model, place)))
                    texts = []
                out.append(_result(block, req.model, place, known, loaded))
            elif kind == "thinking" and role == "assistant":
                thoughts.append(block.get("thinking") or "")
            elif kind == "tool_use" and role == "assistant":
                if not block.get("id") or not block.get("name"):
                    raise MessagesError(400, f"{place}: a tool_use block needs an id and a name.")
                loaded.add(block["name"])
                calls.append(dict(id=block["id"], type="function",
                                  function=dict(name=block["name"], arguments=block.get("input") or {})))
            else:
                raise _refuse(req.model, kind, place)
        if texts or thoughts or calls:
            one = dict(role=role, content=_text(texts, req.model, where))
            if any(thoughts):
                one["reasoning_content"] = "".join(thoughts)
            if calls:
                one["tool_calls"] = calls
            out.append(one)
    return out, loaded


def engine_tools(req: MessagesRequest, loaded: set) -> Optional[List[Dict[str, Any]]]:
    """ The tools for the template. One with `defer_loading` is left to the client's tool search until it is loaded. """
    choice = (req.tool_choice or {}).get("type", "auto")
    if choice not in ("auto", "none"):
        raise MessagesError(400, f"tool_choice: {choice!r} is not supported, because nothing here can force a model to call a tool. "
                                 "Use 'auto' or 'none'.")
    out = []
    for i, tool in enumerate(req.tools or ()):
        if tool.get("type") not in (None, "custom"):
            raise MessagesError(400, f"tools.{i}: {tool['type']!r} runs on Anthropic's servers and does not exist here.")
        if not tool.get("name"):
            raise MessagesError(400, f"tools.{i}.name: is missing.")
        if not tool.get("defer_loading") or tool["name"] in loaded:
            out.append(_function(tool))
    return out if out and choice == "auto" else None


def _template_kwargs(req: MessagesRequest) -> Dict[str, Any]:
    """ `thinking` as the template's switch. Left out, the template's own default holds, as with Ollama. """
    kind = (req.thinking or {}).get("type")
    return {} if kind is None else dict(enable_thinking=kind != "disabled")


# --- reply --------------------------------------------------------------------------------------

def _error(e: Exception) -> MessagesError:
    if isinstance(e, PromptTooLong):  # Claude Code reads this sentence, and then shortens its history
        most = e.context_length - 1 if e.prompt_tokens == e.context_length else e.context_length
        return MessagesError(400, f"prompt is too long: {e.prompt_tokens} tokens > {most} maximum")
    if isinstance(e, ModelBusy):
        return MessagesError(503, str(e))
    logger.error("Generation failed", exc_info=e)
    return MessagesError(500, f"Generation failed: {e}")


def _tool_use(call: Dict[str, str]) -> Dict[str, Any]:
    return dict(type="tool_use", id=f"toolu_{uuid.uuid4().hex[:24]}", name=call["name"], input=json.loads(call["arguments"]))


def _stopped(generation: Generation, max_tokens: int) -> Dict[str, Any]:
    reason = generation.finish_reason
    if reason == "tool_calls":
        return dict(stop_reason="tool_use", stop_sequence=None)
    if reason == "length":
        full = generation.settled.get("max_new_tokens", max_tokens) < max_tokens
        return dict(stop_reason="model_context_window_exceeded" if full else "max_tokens", stop_sequence=None)
    if generation.stopper.hit is not None:
        return dict(stop_reason="stop_sequence", stop_sequence=generation.stopper.hit)
    return dict(stop_reason="end_turn", stop_sequence=None)


class Blocks:
    """ Turns the parsed output into content blocks, and into the events that announce them. """

    def __init__(self):
        self.content: List[Dict[str, Any]] = []
        self.open = False

    def feed(self, kind: str, value: Any) -> List[Dict[str, Any]]:
        if kind == "tool_call":
            events = self.close()
            block = _tool_use(value)
            self.content.append(block)
            at = len(self.content) - 1
            return events + [
                dict(type="content_block_start", index=at, content_block=dict(block, input={})),
                dict(type="content_block_delta", index=at,
                     delta=dict(type="input_json_delta", partial_json=json.dumps(block["input"], ensure_ascii=False))),
                dict(type="content_block_stop", index=at)]
        name, empty, delta = (("text", dict(type="text", text=""), "text_delta") if kind == "content" else
                              ("thinking", dict(type="thinking", thinking="", signature=""), "thinking_delta"))
        events = []
        if not self.open or self.content[-1]["type"] != name:
            events = self.close()
            self.content.append(dict(empty))
            self.open = True
            events.append(dict(type="content_block_start", index=len(self.content) - 1, content_block=empty))
        self.content[-1][name] += value
        return events + [dict(type="content_block_delta", index=len(self.content) - 1, delta={"type": delta, name: value})]

    def close(self) -> List[Dict[str, Any]]:
        if not self.open:
            return []
        self.open = False
        return [dict(type="content_block_stop", index=len(self.content) - 1)]


def _sse(event: Dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


# --- route --------------------------------------------------------------------------------------

@router.post("/messages")
async def messages(request: Request):
    try:
        return await _messages(request)
    except MessagesError as e:
        return e.response()


@router.post("/messages/count_tokens")
async def count_tokens(request: Request):
    """ The `input_tokens` that the same request to `/v1/messages` has. Nothing is generated. """
    try:
        req, prompt, tools, _, release, lease = await _read(request, CountRequest)
        try:
            return dict(input_tokens=await run_in_threadpool(count_prompt, lease.engine, prompt, tools, _template_kwargs(req)))
        except Exception as e:
            raise _error(e)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(release)
    except MessagesError as e:
        return e.response()


async def _read(request: Request, schema):
    """ A request checked and turned into a prompt, and its model held: the caller must call `release`. """
    try:
        body = await request.json()
    except ValueError:
        raise MessagesError(400, "The request body is not valid JSON.")
    try:
        req = schema.model_validate(body)
    except ValidationError as e:
        first = e.errors()[0]
        raise MessagesError(400, f"{'.'.join(map(str, first['loc']))}: {first['msg']}")
    if req.max_tokens < 1:
        raise MessagesError(400, "max_tokens: must be at least 1.")
    try:
        keep_alive = parse_keep_alive(body.get("keep_alive"))  # extension, as in Ollama
    except ValueError as e:
        raise MessagesError(400, str(e))
    registry = registry_module.registry
    try:
        hf_id = registry.resolve(req.model)
    except LookupError:
        raise MessagesError(404, f"The {unknown_model_message(req.model)}")
    derived = registry.derived(req.model) or {}
    prompt, loaded = engine_messages(req)
    tools = engine_tools(req, loaded)
    if derived.get("system") and not any(m["role"] == "system" for m in prompt):
        prompt.insert(0, dict(role="system", content=derived["system"]))

    try:
        # a count must not start a download of some gigabytes
        lease = await acquire(registry, hf_id, keep_alive, schema is MessagesRequest and in_catalogue(req.model))
    except LookupError:
        raise MessagesError(404, f"The model '{req.model}' does not exist locally; pull it first.")
    except ModelUnavailable as e:  # offline or a failed download. Clients repeat a 503 for minutes and hide its reason
        raise MessagesError(404, str(e))
    except ModelBusy as e:
        raise MessagesError(503, str(e))
    return req, prompt, tools, derived, once(lambda: registry.release(lease)), lease


async def _messages(request: Request):
    req, prompt, tools, derived, release, lease = await _read(request, MessagesRequest)
    try:
        options = derived.get("parameters") or {}
        parameters = _model_defaults(lease.model)
        parameters.update({k: v for k, v in options.items() if k in SAMPLING_PARAMETERS or k == "seed"})
        parameters.update({k: getattr(req, k) for k in ("temperature", "top_p", "top_k") if getattr(req, k) is not None})
        parameters["max_new_tokens"] = req.max_tokens
        generation = Generation(lease.engine, prompt, tools, parameters, list(req.stop_sequences or options.get("stop") or []),
                                _template_kwargs(req), security.owner_of(request.headers))
    except BaseException:
        release()
        raise

    def finish():
        try:
            generation.close()
        finally:
            release()
    finish = once(finish)

    try:
        return await _respond(req, generation, finish)
    except BaseException:
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(finish)
        raise


async def _respond(req: MessagesRequest, generation: Generation, finish):
    reply = dict(id=f"msg_{uuid.uuid4().hex[:24]}", type="message", role="assistant", model=req.model)
    blocks = Blocks()

    if not req.stream:
        try:
            events = await run_in_threadpool(generation.run)
        except Exception as e:
            raise _error(e)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(finish)
        for kind, value in events:
            blocks.feed(kind, value)
        return dict(reply, content=blocks.content, **_stopped(generation, req.max_tokens),
                    usage=dict(input_tokens=generation.usage["prompt_tokens"], output_tokens=generation.usage["completion_tokens"]))

    # The stream starts with the first output, so that a prompt that is too long is still an HTTP error, or after
    # `PING_EVERY` seconds: a client must not take a long prompt that is being read for a dead server.
    step = asyncio.ensure_future(run_in_threadpool(generation.step))
    try:
        await asyncio.wait({step}, timeout=PING_EVERY)
        if step.done() and step.exception() is not None:
            raise _error(step.exception())
    except BaseException:
        step.add_done_callback(lambda done: done.cancelled() or done.exception())  # it was looked at
        raise

    async def stream():
        running = step
        try:
            tokens = await run_in_threadpool(generation.prompt_tokens)
            yield _sse(dict(type="message_start", message=dict(
                reply, content=[], stop_reason=None, stop_sequence=None, usage=dict(input_tokens=tokens, output_tokens=0))))
            while True:
                while not (await asyncio.wait({running}, timeout=PING_EVERY))[0]:
                    yield _sse(dict(type="ping"))
                events = running.result()
                if events is None:
                    break
                for kind, value in events:
                    for event in blocks.feed(kind, value):
                        yield _sse(event)
                running = asyncio.ensure_future(run_in_threadpool(generation.step))
            for event in blocks.close():
                yield _sse(event)
            yield _sse(dict(type="message_delta", delta=_stopped(generation, req.max_tokens), usage=dict(
                input_tokens=tokens, output_tokens=generation.usage["completion_tokens"])))
            yield _sse(dict(type="message_stop"))
        except Exception as e:  # after the stream has started an error is an event
            yield _sse(_error(e).body)
        finally:
            running.add_done_callback(lambda done: done.cancelled() or done.exception())
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(finish)

    return LeasedStreamingResponse(stream(), finish, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
