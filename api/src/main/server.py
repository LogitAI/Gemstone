from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import RedirectResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
import anyio
import uvicorn

import contextlib
import logging
import threading
import json
import os

from .prompt_disk import delete_all
from .settings import STATIC_DIR, WEBPACK_DIR, Session, configure_logging, keep_prompts, prompt_disk, prompt_disk_state
from . import registry as registry_module
from .leases import acquire
from .registry import DEFAULT_KEEP_ALIVE, ModelBusy, ModelUnavailable, in_catalogue
from .harness import ChatHistory, Harness, time_prefix
from .messages_api import router as messages_router
from .openai_api import router as openai_router
from .ollama_api import router as ollama_router
from . import security


configure_logging()  # GEMSTONE_LOG_LEVEL
log = logging.getLogger("gemstone.server")


@contextlib.asynccontextmanager
async def lifespan(_app):
    """ On shutdown close every loaded engine (stops the batching loops, frees the memory). """
    if os.environ.get("GEMSTONE_PROMPT_DISK", "").strip() and not prompt_disk():
        await run_in_threadpool(delete_all, registry_module.prompts_dir())  # turned off: nothing stays (SPEC S1.12)
    yield
    log.info("Shutting down: unloading models")
    try:
        # Read the module attribute at call time: the registry may be replaced (tests).
        await run_in_threadpool(registry_module.registry.unload)
    except Exception:
        log.exception("Unloading models on shutdown failed")


app = FastAPI(lifespan=lifespan)
security.install(app)  # Origin policy and the optional API key (SPEC S1.1)
app.include_router(ollama_router)  # Ollama-compatible API (SPEC S1.15), including POST /api/chat
app.mount("/static", StaticFiles(directory=STATIC_DIR, html=True), name="static")
app.mount("/webpack", StaticFiles(directory=WEBPACK_DIR, html=True), name="webpack")
app.include_router(openai_router)  # /v1/*: OpenAI-compatible API (SPEC S1.10)
app.include_router(messages_router)  # /v1/messages: Anthropic-compatible API (SPEC S1.19)


def _reason(text: str) -> str:
    """ A close-frame reason: at most 123 bytes of UTF-8 (the frame's limit), cut on a character. """
    return text.encode()[:123].decode(errors="ignore")


@app.get("/")
def root():
    """ Redirect to the chat page """
    #return RedirectResponse(url="/chat")
    return FileResponse(os.path.join(WEBPACK_DIR, "gemstone.html"))


@app.head("/")
def root_head():
    """ Health check, as Ollama answers `HEAD /` (SPEC S1.15): 200 with no body and no key. """
    return Response(status_code=200, media_type="text/plain")


@app.get("/composeResources/{path:path}")
def resource(path: str):
    """ Redirect to the chat page """
    return RedirectResponse(
        url=f"/webpack/composeResources/{path}",
        status_code=301
    )


@app.get("/chat")
def index():
    """ Serve the main HTML page """
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/models")
def models():
    """
    List the models the registry knows (SPEC S1.2): {id: {model_name, model_description, downloaded}}, and
    `assistants` and `speculation` for a model that others can draft for (SPEC S1.18).
    """
    registry = registry_module.registry
    listed = {}
    for m in registry.models():
        listed[m["id"]] = {key: m[key] for key in ("model_name", "model_description", "downloaded") if key in m}
        assistants = registry.assistants(m["hf_id"])
        if assistants:
            listed[m["id"]].update(assistants=assistants, speculation=registry.speculation)
    return listed


@app.get("/api/offers")
def offers():
    """ The models the app proposes for a download, with what they need and whether this machine has it (SPEC S2.5). """
    return registry_module.registry.offers()


@app.get("/api/prompts")
def kept_prompts():
    """ Whether the fixed beginnings of prompts are kept on disk, and how much there is (SPEC S1.12). """
    return prompt_disk_state()


class KeepPrompts(BaseModel):
    on: bool


@app.put("/api/prompts")
def switch_kept_prompts(switch: KeepPrompts):
    """ Keep them or not. Off deletes what is there. """
    keep_prompts(switch.on)
    return prompt_disk_state()


@app.delete("/api/prompts")
def delete_kept_prompts():
    """ Delete what is there. """
    delete_all(registry_module.prompts_dir())
    return prompt_disk_state()


@app.post("/api/models/{model_id:path}/sessions/")  # `path`: a Hugging Face id contains a "/"
@app.post("/api/sessions/")
def create_session(model_id: str = "default"):
    """ Create a new session for the specified model; 404 if the model is unknown (SPEC S1.3) """
    try:
        registry_module.registry.check_known(model_id)  # resolves the name; loads and fetches nothing
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]) if e.args else "Model not found.")
    session = Session(model_id=model_id)

    return dict(model_id=model_id, session_id=session.session_id, message="A session is created successfully.")


@app.delete("/api/sessions/{session_id:path}")  # `path`: the id of a Hugging Face model holds a "/"
@app.post("/api/sessions/{session_id:path}")
def delete_session(session_id: str):
    """ Delete a session by its ID; 404 if there is no such session """
    try:
        Session.close(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="The session is not found.")

    return dict(message="Session deleted successfully")


@app.websocket("/api/chat/streaming")
async def chat_with_streaming(websocket: WebSocket):
    """ Chat via Websocket endpoint """
    await websocket.accept()

    try:
        session_id = json.loads(await websocket.receive_text()).get("session_id")
        session = Session(session_id=session_id)
        hf_id = registry_module.registry.resolve(session.model_id)  # derived models too
    except Exception:
        log.exception("WebSocket chat failed")
        await websocket.close(code=1008, reason="Invalid session ID or model not found.")
        return

    chat_history = ChatHistory(time_prefix=time_prefix(session.created))
    chat_history.extend(json.loads(await websocket.receive_text()))
    user_prompt = await websocket.receive_text()

    # The registry owns the model (SPEC S1.14): the lease keeps it resident until this generation
    # ends, then the default keep_alive applies. A catalogue model missing from the cache is
    # fetched on first use, as the app always did.
    registry = registry_module.registry
    try:
        lease = await acquire(registry, hf_id, DEFAULT_KEEP_ALIVE, in_catalogue(session.model_id))
    except ModelBusy as e:  # every resident model stayed busy (SPEC S1.14): 1013 "try again later"
        await websocket.close(code=1013, reason=str(e)[:120])
        return
    except ModelUnavailable as e:  # offline or a failed download (#114): 1011, not the "busy" 1013
        await websocket.close(code=1011, reason=_reason(e.reason))
        return
    except Exception:
        log.exception("Loading the model failed")
        await websocket.close(code=1008, reason="Model not found or failed to load.")
        return

    # Generation runs on worker threads so the event loop stays free; a client that goes away
    # sets `cancel`, which stops generation and frees the model for the next request. Everything
    # after the lease is granted runs inside the `try`, so the lease is released however it ends.
    cancel = threading.Event()
    tokens = None
    done = object()
    try:
        tokens = Harness(lease.model).chat(  # a generator: nothing runs until the first `next`
            chat_history, user_prompt, cancel=cancel,
            tool_call_caches=session.tool_call_caches, tool_result_views=session.tool_result_views,
            session_kv=session.kv_cache,
        )
        while (token := await run_in_threadpool(next, tokens, done)) is not done:
            await websocket.send_text(token)
        await websocket.send_text("<EOS>")  # EOS token to signal the end of the conversation
        await websocket.close()
    except WebSocketDisconnect:
        pass  # the client went away mid-stream
    except ModelBusy as e:  # waited past the queue timeout for the model (SPEC S1.11): 1013 "try again later"
        await websocket.close(code=1013, reason=str(e)[:120])
    finally:
        cancel.set()
        try:
            if tokens is not None:
                with anyio.CancelScope(shield=True):
                    await run_in_threadpool(tokens.close)
        finally:
            registry.release(lease)


if __name__ == '__main__':
    import sys
    config = security.resolve_server_config(["run", "server", *sys.argv[1:]])
    security.warn_if_open(config.host)
    security.note_bind(config.host)
    uvicorn.run(
        "server:app", host=config.host, port=config.port, reload=config.reload,
        ws_ping_interval=300, ws_ping_timeout=300, ws_per_message_deflate=False
    )
