# Gemstone: Specification

What Gemstone does: the behavioural contract between the client (`app/`), the model-serving API
(`api/`) and the user. Every item serves a goal in [`INTENT.md`](INTENT.md) (`G1`–`G9`) and carries
a status:

| Status | Meaning |
|---|---|
| `implemented` | The behaviour exists in code that was read for this document. |
| `partial` | Some of it exists, or it exists but reading the code shows a defect. |
| `planned` | Stated as a goal; no code yet on `develop`. |
| `removed` | Existed, and was removed on purpose; the item records what replaced it. |

**Evidence.** Each item names the code it was read from and its test. Python tests live in
`api/tests/` (pytest) and cover the engine (S1.11), the WebSocket stream (S1.4), the
OpenAI-compatible API (S1.10), the Ollama-compatible API with its model management (S1.14,
S1.15), the residency shared by all three, with several resident models and derived models
(S1.14, `test_multi_resident.py`), the tool-result cache (S1.6) and the backend
removal (S1.8), plus batching, queue limits, first-use download, errors, tool robustness, security
and client compatibility (each item names its module). Real-model tests (marker `real_model`) run in
CI. Kotlin tests in `app/src/commonTest` cover the network layer (`ModelCatalogTest`,
`ServerAddressTest`, `ChatCloseEventTest`); the UI has none. `implemented` without a named test means
*read in code*, never *verified by a test*.

Status was first established by reading `develop` at commit `2be0e37` (2026-10-02) and is updated
with every change since. S1.11–S1.16 and S3.4 also record the maintainer's decisions of that day ([`serving/engine.md`](serving/engine.md)).

---

## 1. Model-serving API (`api/`)

### S1.1 Server process: `implemented` · G5

- `uv run --extra torch python -m api run server [host] [port] [--reload]` starts a uvicorn server on `127.0.0.1:23100` by
  default, with a 300 s WebSocket ping interval and timeout. `GEMSTONE_HOST=host[:port]` overrides the
  default (arguments win over it). Auto-reload only with `--reload` or `GEMSTONE_DEV=1` (#116).
- CORS and the WebSocket accept localhost, `127.0.0.1`, `[::1]` origins (any port) and the server's own
  origin; `GEMSTONE_ORIGINS` (comma-separated, `*` allowed) adds more. A request without an `Origin`
  header always passes. A foreign Origin gets no CORS headers, a state-changing request from it is 403,
  and its WebSocket is refused before accept.
- `GEMSTONE_API_KEY`, when set, requires `Authorization: Bearer <key>` (or `x-api-key: <key>`, S1.19) on every HTTP route and on the
  WebSocket (header or `?api_key=`), except the web assets (`/`, `/chat`, `/static`, `/webpack`,
  `/composeResources`), `HEAD /` and `GET /api/version`. When unset on a non-loopback bind, one
  start-up warning is logged; the server is never blocked (Ollama compatibility).
- Code: `api/__main__.py`, `api/src/main/security.py`, `api/src/main/server.py`.
  Test: `api/tests/test_main_args.py`, `api/tests/test_security.py`.
- Note: `python -m api` without `run server` prints a usage line and exits (`api/__main__.py`,
  since #116). No test covers that path.

### S1.2 Model catalogue: `implemented` · G5

- `GET /api/models` returns the models the registry (S1.14) knows, keyed by id, each with
  `model_name`, `model_description`, `downloaded` (its weights are in the local store; absent for a derived model) (and `assistants` where S1.18 names some): Gemstone's catalogue, `qwen3` and `default` (an alias of
  `qwen3`), then every other causal-LM model in the local store under its Hugging Face id (S1.14:
  bert, vision and other non-causal repos in the cache are not listed, #119; Gemma 4 is, for its text), and the derived models
  of listed ones. `GET /v1/models` lists the same ids (S1.10). (`llama3` was removed with the GGUF
  backend, #84.)
- Code: `api/src/main/registry.py` (`CATALOGUE`, `Registry.models`), `api/src/main/server.py`
  (`models`). Test: `api/tests/test_residency.py` (`test_api_models_lists_the_registry_models_in_the_app_shape`,
  `test_v1_models_lists_the_same_models`).

### S1.3 Sessions: `implemented` · G5

- `POST /api/models/{model_id}/sessions/` and `POST /api/sessions/` (model `default`) create a
  session and return `{model_id, session_id, message}`. The session id is
  `<model_id>_<YYYYmmddHHMMSS>_<8 hex>`, unique even within one second.
- `DELETE /api/sessions/{session_id}` (also accepted as `POST`) closes a session and drops its
  tool-result cache and its KV cache (S1.4). It does not unload the model: the registry's keep_alive does (S1.14).
- A session idle longer than `GEMSTONE_SESSION_TTL` seconds (default 86400, one day; `0` never
  expires) is dropped with its tool-result cache and its KV cache. The sweep runs whenever a session is created or
  looked up, so an expired id is an unknown session (`404`, WebSocket `1008`).
- A session holds a model name, never an engine (#89). Creating one loads nothing; the first
  WebSocket chat (S1.4) loads the model through the registry, so sessions on one model, the
  OpenAI API and the Ollama API share one loaded engine. Model classes are not singletons; the
  registry creates one model-class instance per loaded engine.
- Creating a session for an unknown model is `404` with a JSON `detail`: the name must resolve
  and be a catalogue name (fetched on first use, so not yet downloaded is fine) or a model in the
  local store (`Registry.check_known`, which loads and fetches nothing). `{model_id}` may hold a
  "/" (a Hugging Face id). Such an id is also part of the session id, so `{session_id}` of
  `DELETE`/`POST /api/sessions/{session_id}` is a path parameter and may hold "/" too (#117); ids
  are unchanged, so the WebSocket and clients need no change. Deleting an unknown session is `404`. Errors are raised, never returned,
  so every error response has a non-2xx status and a JSON `detail`.
- Sessions are created, looked up, expired and closed from several threads at once (the HTTP
  routes run on worker threads, the WebSocket on the event loop), with or without the GIL (#180).
  The session map is changed only under one lock: an expiry sweep never fails because another
  thread created a session, and two concurrent closes of one session close it once; the other
  is the `404` of an unknown session.
- Code: `api/src/main/server.py`, `api/src/main/settings.py` (`Session`). Tests: the session-id
  format and its uniqueness within one second, the 404s, the `detail` bodies, the create, chat,
  delete flow, deleting a Hugging Face id's session, and concurrent sweep and close
  (`api/tests/test_sessions.py`); sessions share the registry's engine and closing one keeps the
  model (`api/tests/test_residency.py`); idle expiry, `0` and the one-day default
  (`api/tests/test_ops_quickstart.py`).

### S1.4 Streaming chat over WebSocket: `implemented` · G4

`WS /api/chat/streaming`. After the server accepts, the client sends exactly three text frames:

1. `{"session_id": "<id>"}`
2. the chat history as a JSON array of messages (`role`, `content`, optional `tool_calls`,
   `tool_call_id`)
3. the user prompt as plain text

The server then sends one text frame per generated chunk, then `<EOS>`, then closes. An unknown
session closes the socket with code `1008`. Reasoning arrives between `<think>` and `</think>`
frames; tool activity arrives as `<tool_call> … </tool_call>` frames (S1.6). Each tag is a frame of its own,
even when the model's streamer emits it glued to whitespace or text (#112). Generation runs off
the event loop; if the client disconnects mid-stream, generation stops and the model is free for
the next request (#35).

The model comes from the registry (S1.14): the chat holds a lease on it for the whole reply
(tool-call rounds included), then the default keep_alive (5 minutes) applies. The harness (S1.6) puts
its instructions and tools around the messages, and the model class gives the sampling defaults. A catalogue model missing
from the local cache is downloaded on first use; any other model must be pulled first
(`POST /api/pull`), otherwise the socket closes with code `1008`.

Per-session prefix KV reuse (#211): a WebSocket chat (which carries a `session_id`) keeps the
`past_key_values` (a `DynamicCache`, or the compiled model's `StaticCache`, S1.11) and the token sequence returned by `generate` on the session
(`Session.kv_cache`). On the next turn (and across tool-call rounds within a turn), the newly
rendered prompt tokens are compared with the cached token sequence up to their longest common
prefix (at most `len(input_ids) - 1`, so at least one token is always prefilled), `cache.crop()`
removes the trailing tokens beyond that prefix, and `generate` prefills only the remaining suffix.
When a chat template renders an earlier turn differently (for example, Qwen3 dropping earlier
`<think>` blocks), the common prefix is shorter and accuracy is preserved. The time a
conversation began is a system message of its own after the model's system prompt, so that this and the tools,
which a template writes at its end, are the same tokens in every conversation; it is fixed when the session is created so that the leading tokens stay identical
across turns of the same session. A session's KV cache is freed when the session closes or expires
(S1.3), when its model is unloaded or evicted (S1.14), and from the least recently used session
first when the total bytes of all sessions' KV caches exceed `GEMSTONE_MAX_SESSION_KV_MEMORY`
(default `512MB`; `0` disables the cap). The session just used is not dropped: if its cache alone is larger, it keeps
the first tokens that fit, which the next prompt begins with, the system prompt and the tools first.
A cache whose sliding window is full cannot be cut and stays whole.

A model that must be fetched but cannot be (the machine is offline, or the download fails) closes
the socket with code `1011` and a reason of at most 123 bytes that names the model, says whether
it is offline or the download failed, and what to do (connect once, or pull again) (#114). `1011`
(server error) is chosen over `1013` (busy, try again later), which keeps meaning "every resident
model is busy": a retry at once does not help when offline. Close codes the app reads: `1000`
completes the reply, anything else is an error whose reason it shows (S2.3). No frame announces a
running first-time download; that needs a client change (follow-up).

- Code: `api/src/main/server.py` (`chat_with_streaming`), `api/src/main/harness/loop.py`.
  Tests: `api/tests/test_server.py` (real model), `api/tests/test_residency.py` (fake engine).

### S1.5 Non-streaming chat: `removed` · G5

The session-based `POST /api/chat?user_prompt=…` (session id in the `Authorization` header) and
`GET /api/hello` were removed (decided 2026-10-03). Both were broken: `BaseModel.chat` is always a
generator, so `stream=False` returned a generator object that could not be serialised. No client
called them. `POST /api/chat` is now Ollama's chat endpoint (S1.15); the chat app keeps the
WebSocket of S1.4.
Test: `api/tests/test_ollama_api.py` (`test_legacy_chat_and_hello_routes_are_gone`, and
`test_no_client_or_document_uses_the_legacy_routes`, which scans `app/src`, the READMEs and
`docs/guide/` for callers or descriptions of the old form).

### S1.6 Gemstone's own harness and its tools: `implemented` · G6

The harness is a layer of its own above serving (`INTENT.md` 4.1), in `api/src/main/harness/`:

| Module | What it holds |
|---|---|
| `loop.py` | `Harness.chat`: asks the engine, runs the tools the model calls, asks again |
| `history.py` | the chat history and the time line (S1.4) |
| `calls.py` | running the calls of one round, and the stored results |
| `profiles.py` | what a model gets: Qwen3 its instructions (S1.7) and the tools, any other model neither |
| `tools/` | the tools |

- **It asks the engine as the public routes do**, with messages and tools in and text out. The chat's
  WebSocket (S1.4) and the in-app chat (S3.1) go through it. The OpenAI and Ollama routes (S1.10, S1.15)
  never do: their client is a harness, or has one.
- **Serving does not know it.** The engine, the registry, the model store and the public routes reach
  nothing of `harness/`, directly or through another module (`api/tests/test_layers.py`). A model class
  holds what belongs to the model: its id, context length, engine options, sampling defaults and tags.
- **What the engine is given is recorded.** `api/tests/test_harness_prompts.py` compares each call,
  through every door, with a record made before the harness was split off.

The tools:

- Models that support tools receive a schema list; when the model emits
  `<tool_call>{"name": …, "arguments": …}</tool_call>`, the server runs the tool on a thread pool,
  appends the result to the history as a `tool` message, and generates again until no more tools
  are called.
- The client sees, as `<tool_call>` frames: a `call` record, a `result` record whose content is the
  placeholder `<cached_result:<call id>>`, and finally a `history` record carrying the assistant and
  tool messages to append to its history.
- Default tools: `get_weather`, `get_weather_forecast` (Open-Meteo), `get_calendar_events`,
  `get_upcoming_holidays` (Nager.Date), `get_exchange_rate` (exchangerate-api.com), `calculate`
  (local), `search_web`, `search_website`, `fetch_webpage` (SerpApi with `SERPAPI_KEY`, Bing
  scraping fallback), `get_cache_data` (local).
- Tool-result cache (#82; idea and first implementation from PR #53 by @Mir47-47): each `Session`
  holds `tool_call_caches` (call id -> full result). The server stores every tool result there when
  the tool finishes; the client's history keeps only the `<cached_result:<call id>>` placeholder.
  `get_cache_data(tool_call_cache_id)` (default tool, `harness/tools/stored.py`) returns the cached result,
  or `Cache '<id>' not found`. The Qwen3 system prompt for replies without thinking tells the model to
  look at the earlier results first. The cache
  is passed to `Harness.chat(tool_call_caches=…)` by `chat_with_streaming` and is emptied when the
  session closes. It lives in memory only and is not shared between sessions.
- **What later prompts show of a result (#358, `harness/results.py`; the owner agreed to 1,024 tokens).**
  Given only the placeholder, Qwen3-0.6B fetched the result in none of 12 talks. So the harness
  puts the stored result in the place of its placeholder. This is the built-in harness only: the
  public routes change no message (S1.12).
  - In the turn of the call the model reads the whole result. Later, up to 1,024 tokens of the model's
    tokenizer stand as they did, so the session's KV cache goes on past them; 512 on Android and iOS for
    now, because of memory. A longer result shows its beginning, cut at the end of a line or a word, and
    one line that names `get_cache_data` and the ID.
  - When the prompt and its answer (`max_new_tokens`, or without a limit 1,024 tokens, at most a quarter
    of the context) do not fit the context, results shrink to their first line, at most 40 tokens, and the
    ID: the oldest first, those of the last two questions last, until a quarter of the context is free. So
    the prompt is read again once in many turns. On Android and iOS the tokens that
    `GEMSTONE_MAX_SESSION_KV_MEMORY` holds are a second limit. If all this is not enough, the talk is too long (S1.12).
  - What was chosen for a result stays for the session, so a text that was sent never changes back.
  - After a restart, or with an ID the session does not know, the placeholder stays.
  - **Text from the web stays in the prompt longer.** A page that tries to give the model orders does so
    in every later turn that shows it, not only in the turn that fetched it. It stands in the `tool` role
    as before; nothing filters it.
- Call ids are `call_<YYYYmmddHHMMSS>_<8 hex>`, unique even within one second (the former
  one-second-resolution id made same-second calls share an id and would have overwritten each
  other's cache entry). Session ids are unique too (S1.3), so sessions never share a cache.
- Robustness (#113): a malformed tool call (invalid JSON, not an object, no `name`, non-object
  `arguments`) does not raise; it becomes a `tool` result starting `Error: …` that the model sees on
  its next turn. Each tool has a deadline, `GEMSTONE_TOOL_TIMEOUT` seconds (default 30); past it the
  result is `Error: tool '<name>' timed out after <n> seconds.` and the chat goes on (the stuck
  tool's daemon thread is abandoned, its late result ignored). Waiting for tools blocks on a
  condition variable, not a spin loop. `calculate` parses with `ast` (numbers, `+ - * / // **`,
  parentheses, `pi`, `e`, `abs round pow sqrt sin cos tan log log10 exp`), caps expressions at 1000
  characters and integer results at 100 000 bits, so `9**9**9**9` returns `Error: Result too large`
  at once. `Harness.chat` ends a failing stream with an `ERROR:` message instead of dying;
  for a chat that is too long it says so and suggests a new one.
- Code: `api/src/main/harness/`.
  Tests: `api/tests/test_tool_cache.py` (cache), `api/tests/test_tool_results.py` (later prompts), `api/tests/test_tool_robustness.py` (#113).

### S1.7 Models: `implemented` · G5

| Id | Weights | Context | Tools |
|---|---|---|---|
| `qwen3` (default) | `Qwen/Qwen3-0.6B` (Hugging Face, safetensors) | 40 960 | yes |

Each model carries its own sampling defaults and runs on the engine of S1.11. Its instructions and
tools in Gemstone's own chat come from the harness (S1.6). Qwen3 has two sets of instructions: a short one for thinking, its default, and a longer one for `enable_thinking=False` or a user's `/no_think`.
The registry maps a Hugging Face id to its model class (`registry.model_class_for`): a catalogue
model's weights get its Gemstone class; any other Hugging Face id gets a plain `BaseModel` subclass
with the base sampling defaults, and the harness gives it no instructions and no tools.
Code: `api/src/main/models/qwen3/model.py`, `api/src/main/harness/profiles.py`, `api/src/main/registry.py`. Test: none for the Qwen3 checkpoint itself (it needs
a download; tests use SmolLM2-135M through the same model layer, `api/tests/test_server.py`).

### S1.8 Inference backends: `removed` · G5

The GGUF (`llama-cpp-python`), BIN (`transformers` + `bitsandbytes`) and GPTQ backends, the
`CoreRuntime` registry and `BackendType` were removed in #84, along with the `llama3` model and the
unused `utils/embedding.py`. The engine of S1.11 replaces them.
Test: `api/tests/test_backends_removed.py`.

### S1.9 Bundled web clients: `implemented` · G1

- `GET /` serves the prebuilt Wasm client (`api/src/main/webpack/gemstone.html`); `/webpack/*` and
  `/composeResources/*` serve its assets. The bundle is committed, so a git clone serves it without
  a JDK; develop CI rebuilds it from `app/` and commits it when it differs (#197).
- `GET /chat` serves a minimal Brython test page (`api/src/main/static/`).
- Code: `api/src/main/server.py`. Test: `api/tests/test_web_assets.py`.

### S1.10 OpenAI-compatible API: `partial` · G5

This API is how external clients attach to Gemstone, including agent harnesses (`INTENT.md` § 4).

**Tool calls pass through (decided 2026-10-03).** When the request carries `tools` and the model
emits a tool call, the response returns it as `tool_calls`. Streaming returns it as tool-call
deltas. Gemstone does not execute it. The client runs the tool and sends the result back as a
`tool` message in its next request, as with the OpenAI and Ollama APIs. A harness's tools (file
edits, shell) live on the client's machine, so a provider that executed tool calls itself could
not serve it.

This differs on purpose from the chat app's WebSocket (S1.4, S1.6), where the server executes
Gemstone's built-in tools and streams the results. Both stay.

Implemented (#65), `api/src/main/openai_api.py`:

- `GET /v1/models` lists the registry's models (S1.2) in OpenAI's list format (`object: "list"`,
  entries with `id`, `object: "model"`, `created`, `owned_by: "gemstone"`).
- `model` is any name the registry resolves (S1.14). The engine is leased from the registry for
  the whole reply, so it is the one the WebSocket and the Ollama API use. The lease is released
  once the reply ends, also when a stream's client is gone before the response starts (S1.14). A catalogue model missing
  from the cache is downloaded on first use; another model that is not pulled is a 404. When that
  download cannot happen (offline, or it fails) the answer is 503 in OpenAI's error shape with
  `type: "server_error"`, `code: "model_unavailable"` and a message naming the model and saying
  "offline" or that the download failed (#114). The
  extension `keep_alive` (as in Ollama, default 5 minutes) sets how long the model stays loaded.
- `POST /v1/chat/completions` accepts `model`, `messages` (`system`, `user`, `assistant` with
  optional `tool_calls`, `tool` with `tool_call_id`; content as a string or a list of text parts; any
  other part, an image for example, is a 400 that names the model and the reason),
  `tools`, `tool_choice` (`auto`, `none`, `required`, or one named function), `temperature`,
  `top_p`, `max_tokens` / `max_completion_tokens`, `seed`, `stop`, `stream` and
  `stream_options.include_usage`. The messages go to the model's engine as they are: the model's
  own system prompt and Gemstone's built-in tools are not added. Unset sampling parameters take the
  model's defaults; an unset token limit means "up to the context length".
- Non-streaming returns a `chat.completion`; streaming returns server-sent events, one
  `chat.completion.chunk` per `data:` line (the first carries `role: "assistant"`), ending with
  `data: [DONE]`. With `include_usage`, a last chunk with empty `choices` carries `usage`.
- The model's `<tool_call>{"name": …, "arguments": …}</tool_call>` blocks become `tool_calls`
  (`id` `call_<24 hex>`, `type: "function"`, `function.arguments` a JSON string); streaming sends
  each as one tool-call delta carrying the whole call. Tags split across engine chunks are
  recognised. `finish_reason` is `tool_calls` when any call was returned, else `length` when the
  token limit, or the end of the context, was reached, else `stop`. With `tool_choice: "none"` the tools are not sent and no
  output is parsed as a call. A block that is not valid JSON is returned as content.
- `reasoning_effort` switches thinking: `none` or `minimal` passes `enable_thinking=False` to the
  chat template (Qwen3 then skips its reasoning), any other value passes `True`. The vLLM extension
  `chat_template_kwargs` (an object) is passed to the template as well and wins over
  `reasoning_effort`. Neither set: nothing is passed and the template's default applies (Qwen3
  thinks). The engine takes these as `chat_template_kwargs=`; unlike other extra keywords they do
  not make a request exclusive (S1.12). An unknown model's 404 message lists the names that exist
  and says Hugging Face ids can be pulled (S1.15).
- Reasoning between `<think>` and `</think>` is removed from `content` and returned as
  `reasoning_content` (message field, or delta field when streaming), the extension used by
  DeepSeek, vLLM and others. Leading and trailing whitespace around content and reasoning is
  dropped.
- `stop` (a string or a list) ends the reply at the first match in the raw model output,
  best effort; the match is not returned.
- A streaming client that disconnects stops its generation (the engine's `cancel` is set and its
  stream closed), as on the WebSocket (#35).
- Errors use OpenAI's shape `{"error": {"message", "type", "param", "code"}}`: an unknown model is
  HTTP 404 (`model_not_found`), a malformed request HTTP 400 (`invalid_request_error`), a prompt that
  leaves no room for an answer HTTP 400 (`context_length_exceeded`, before anything is generated, #357), an
  engine failure before streaming starts HTTP 500.

Not yet: `n` > 1, `logprobs`, `response_format`, `/v1/completions`, `/v1/embeddings`.
`usage` counts tokens by re-tokenising with the engine's tokenizer. Concurrent requests from
several clients share the model's engine, which batches them (S1.12).

Test: `api/tests/test_openai_api.py` (a scripted fake engine, plus one SmolLM2-135M test that
streams a greedy completion and compares it with the engine's own output).

### S1.11 torchnative serving engine: `partial` · G5

One serving system built on torchnative replaces S1.8. The goal is local, private LLM serving: an
Ollama replacement.

Decided (2026-10-02):

- One engine. `CoreRuntime`, `BackendType` and the GGUF / BIN / GPTQ runtimes are removed, along
  with `llama-cpp-python` and `bitsandbytes`.
- Models load through `transformers` (`from_pretrained`) on torchnative.
- The Python requirement is `>=3.13` (torchnative's floor). The standard interpreter is
  free-threaded CPython 3.15t on torchnative (decided 2026-10-17, #177); torchnative ships cp315t
  wheels from 0.1.0b6, and `--extra torchnative` installs its pre-release from PyPI. The upstream
  PyTorch comparison stayed on 3.13 while torch had no 3.15 wheels on macOS (2026-10-17). torch 2.15.0
  ships cp315t wheels for macOS arm64, Linux and Windows (in `uv.lock`), and from 2026-12-01 the
  `torch` and `cuda` extras run on 3.15t as well (team leader, #178). The four
  native dependencies without cp315t wheels (`psutil` as a direct dependency; `safetensors`,
  `tokenizers` and `hf-xet` as transitive dependencies of `transformers` and `huggingface-hub`;
  `hf-xet` was dropped from direct dependencies in #242; `pyyaml` has cp315t wheels from 6.0.4) are
  tracked in #178, and only `test-torchnative.yml` builds them from source and caches the built wheels.
- vLLM is not a dependency: a consequence of the torchnative decision, because vLLM assumes the
  CUDA PyTorch runtime and cannot run on torchnative.

Implemented (#84), `api/src/main/engine.py`:

- `Engine(model_id, dtype=, device=, quantization=, chat_template=, ...)` loads a causal LM with
  `from_pretrained`. `quantization="q8_0"` goes through torchnative's `TorchnativeConfig`; this is the
  November weight format; `test_quantization.py`, including q8_0 under continuous batching, passes on
  torchnative 0.1.0b10 and 0.1.0b11 (runs 44828289290, 44877496387).
- Calling it with chat messages streams the reply as text chunks. Temperature 0 is greedy and
  equals `transformers` `generate` (for a prompt read in parts, S1.12: over the same parts); `seed` makes sampling reproducible. Both paths sample with
  the per-request sampler of S1.12 (on the exclusive path `generate` runs greedily and the sampler
  is its logits processor), so a seed gives the same tokens batched or exclusive, and no path seeds
  or draws from torch's process-wide RNG, which concurrent requests on other engines would share
  (#182, FT7 of `serving/free-threading.md`). The exclusive path also applies `typical_p` there,
  after `min_p`, with transformers' `TypicalLogitsWarper` rule; `repeat_penalty` stays
  transformers' own processor and runs first.
- **Changed before the first release:** before #182 the exclusive path seeded `torch.manual_seed` and sampled
  with `generate`'s own warpers, so a seeded reply on that path (a request with `typical_p` or
  `repeat_penalty` set, extra `generate` arguments, batching off, or a budget larger than the KV
  cache) differs once from what the same seed gave on `develop` before #182. Seeded batched replies are unchanged.
- On torchnative and the CPU a Gemma 4 QAT checkpoint, whose weights stay packed, computes in float32 unless `dtype` says
  otherwise. In the bfloat16 its config names, torchnative (0.1.0b12) does not compile it.
- Concurrent callers are batched, one caller alone is not (S1.12). A request the batch cannot serve takes the exclusive
  path, where one `generate` runs at a time and concurrent callers wait and get the same output as
  sequential calls (#36). The exclusive path is used when batching is off (`batching=False`) or
  unavailable (`Engine.batching_unavailable` gives the reason: the model has no
  continuous-batching support, cannot switch to paged attention, or `psutil` is missing on CPU),
  or when the request uses `typical_p != 1`, `repeat_penalty != 1`, extra `generate` keyword
  arguments, or more tokens (prompt + `max_new_tokens`) than the paged KV cache holds.
- On torchnative and the CPU the exclusive path runs a model that is compiled in the background
  (`torchnative.compile.in_background`, torchnative#582; `Engine(compiled=False)` turns it off). It
  shares the weights. Until all of its graphs are there the engine answers with its own model and a
  growing cache, so no request waits for a compile, and the replies are the same before, during and
  after it; a session's KV moves to the other kind of cache at its first request after that. The
  compile rests while any request runs, batched ones included, for at most a minute in all. The
  compiled model's requests and sessions keep their KV in a preallocated `StaticCache` with room for the prompt and
  `max_new_tokens`; only the part in use is backed by memory. It is torchnative's own `static_cache` where there
  is one, which grows with the tokens and takes sliding-window layers too (Gemma 4). A prompt that starts an
  empty cache of a model whose layers share keys and values is read with its first token in a call of its
  own, which spares those layers the rest of the prompt. A request with extra `generate`
  arguments (drafting), an architecture without a plain static cache for every layer (Mamba,
  and sliding windows on a torchnative without `static_cache`) and a torchnative without `in_background` run uncompiled as before. PyTorch and
  the batched path are not affected.
- On a computer the compiled model's cache is float32, as the other two paths' is, so its replies are theirs. torchnative
  0.1.0b14 would keep float16 on a 64-bit ARM processor; Gemstone sets `TORCHNATIVE_KV_FLOAT16=0` unless the variable is
  set. The phone app keeps float16 for the memory and the speed. **There a sampled reply may be another one once the graphs are
  ready.** SmolLM2-135M, 24 sampled tokens, float16 against float32: in `q8_0` the logits differ by up to 0.43 (they go up to 21) and the
  text from the third token on, in `q4_0` by 0.62 and from the fifth; in float32 weights by 0.014, with the same text.
  With a float32 cache all three are equal, bit for bit.
- The compiled graphs are kept in `$HF_HOME/gemstone/graphs` (the app: the same place in its own models
  directory), so the next load of a model reads them instead of compiling, where torchnative can (torchnative#639).
  They are made again when the model, the drafter, torchnative, transformers or the number of threads is another,
  and when the file is damaged; the replies are the same. `Engine(graphs_dir=None)`, the default, keeps none.
  The first reply after a load waits until kept graphs are read, at most 20 seconds, because a reply that starts
  without them stays uncompiled to its end. It does not wait for a compile, the one after kept graphs that do not
  hold included.
- A request that sets no limit (`max_new_tokens <= 0`, the default of the app, Ollama and OpenAI
  entry points) means "as many as fit". When it can batch, its budget is
  `min(context length, kv_cache_tokens) - prompt length`, so default requests batch (#111) instead
  of asking for the whole context (40 960 tokens for Qwen3), which the cache (8192) never holds.
  A prompt that already fills the cache, a request the batch cannot serve, and an engine without
  batching still get the whole context, on the exclusive path. An explicit `max_new_tokens` larger
  than the cache stays exclusive: nothing is capped silently.
- **The context is the end.** A prompt that leaves no room for an answer raises `PromptTooLong`, with a
  limit or without. A limit larger than the room the prompt leaves ends at that room, and the caller
  learns the limit in force (`settled`), so that the APIs answer `length` (#357).
- A request waits at most `queue_timeout` for the model (`Engine(queue_timeout=)`, else
  `GEMSTONE_QUEUE_TIMEOUT` in seconds or as a duration such as `5m`, default 300 s, 0 or negative
  for no limit): an exclusive request behind running batched ones or another exclusive one, and a
  batched request behind an exclusive one. Then it raises `ModelBusy` (the error of the registry's
  load timeout, S1.14), which the Ollama and OpenAI endpoints answer as HTTP 503 and the chat
  WebSocket as close code 1013. The HTTP streaming endpoints decide before the response starts.
- A generation stops when its `cancel` event is set or its stream is closed; the WebSocket
  endpoint does both when the client disconnects (#35).
- The substrate is chosen at install time: `uv sync --extra torch` (upstream PyTorch) or
  `--extra torchnative`.

Capability-based skips: the CI job `.github/workflows/test-torchnative.yml` (manual dispatch with torchnative version and Python inputs; with no inputs it installs `uv.lock` on 3.15t, and a release needs it green along with `test.yml`, owner 2026-11-21; schedule triggers were removed from development workflows on develop and main via #239 / #240) runs `api/tests` on torchnative. `conftest.py`
detects the substrate (torchnative and its version, or upstream PyTorch). On torchnative only,
`needs_batching` skips when `engine.batching` is False (reason: `engine.batching_unavailable` and the
torchnative version; all of `test_batching.py` and the concurrent q8_0 test) and `needs_quantization`
skips when `torchnative.quant` has no `TorchnativeConfig` or q8_0 (`test_quantization.py`, which is
`torchnative_only`: not collected on upstream). On upstream PyTorch nothing skips for a capability
(`test_substrate.py` guards it); every other failure is loud.

Tests: `api/tests/test_queue_budget.py` (fake tokenizer and batcher: the budget rule, the queue
timeout and its 503 / 1013 mapping), `api/tests/test_engine.py`, `api/tests/test_server.py`, on upstream PyTorch with
SmolLM2-135M. Still open for M1: the same tests on torchnative (cpu, mps) once torchnative TN-M1
lands (2026-10-24). On torchnative 0.1.0b6 (run 39023653125), 412 tests passed, 19 failed (`triu_`, `nansum`,
`Generator.get_state`), and `import torch` re-enabled the GIL.
On torchnative 0.1.0b8 (free-threaded 3.15.2t, runs 43279615254 and 43290335531),
`sys._is_gil_enabled()` is `False` and exclusive generation works; all three `0.1.0b6` shim gaps
(`triu_`/`tril_`, `nansum`/`nanmean`, `Generator.get_state`/`set_state`; `thisisthepy/torchnative#115`)
were fixed in `thisisthepy/torchnative#117` (`58bd28a7`) and shipped in `0.1.0b7` and `0.1.0b8`, while continuous
batching timed out at 45 min because in-place `index_copy_` into a slice view of transformers'
shared KV buffer cost `O(base buffer)` (444 ms per call vs 0.002 ms on upstream PyTorch, ~27 s/token).
That bottleneck was fixed in `thisisthepy/torchnative#254` (PR #338), released in `torchnative 0.1.0b9`.
On torchnative 0.1.0b10 and 0.1.0b11 (free-threaded 3.15.2t, GIL off) every test passes and nothing skips: 453 passed in runs 44828289290 (0.1.0b10) and 44877496387 (0.1.0b11), including all of `test_batching.py` and `test_quantization.py`. The torchnative floor is `>=0.1.0b11` and `uv.lock` holds 0.1.0b11.

The 2026-10-02 proposal (agent proposal, not confirmed by the owner), now implemented (#85, #91) and verified on torchnative 0.1.0b10 and 0.1.0b11 (runs above): the engine is transformers 5.x continuous batching with a paged KV
cache, kernels live in torchnative, and the engine uses only the public `torch` / `transformers`
API so a GPU server can run the same code on upstream PyTorch. Constraint: custom kernels cannot be
registered from Gemstone, because `torch.library` registrations are no-ops on torchnative. They
must be torchnative operators. See [`serving/engine.md`](serving/engine.md).

### S1.12 Continuous batching: `partial` · G5

Concurrent requests to a loaded model are scheduled into one running batch. A request joins and
leaves the batch between decode steps, and its tokens stream back on its own connection. Part of
S1.11. The rules are the same in and outside the batch: a request's sampling
depends on its own `seed` only, because the OpenAI- and Ollama-compatible APIs (S1.10, S1.15) accept one.

**Alone first (#358).** A request that finds the model free runs alone on the exclusive path, because one user's
speed counts most. When a second one comes that the batch can serve, both go on in the batch.

- The second one waits for the end of the token, or of the 512 tokens of a prompt, that are being computed, and not for the
  first one's reply. Of two that come together one runs alone, and hands over at once.
- What was sent never changes: the batch goes on after the first one's tokens. It reads the prompt and those
  tokens again, so the first one pauses for that long.
- The batch reads one prompt after the other. When a request moves in, the shorter of the two is read first: a short
  question does not wait until the long prompt before it was read again. The long one waits for the short one then.
- **A greedy or seeded answer may differ when somebody else asks at the same time.** Both ways compute the same numbers
  with other roundings. In float32 the tests get equal answers; with `q8_0` the texts of Qwen3-0.6B differed. An
  answer still never depends on earlier requests.
- **In a batch every request attends to its own keys only** (#365, `api/src/main/batch_attention.py`). transformers lays
  the requests behind each other and hides them from each other with a mask, so that each reads the keys of all. Here
  the attention is computed request by request, which is less work, and its sums do not depend on who else is there. The
  keys and values of a request lie in one piece that grows with it, up to a quarter more than it holds, and are freed
  when it or the batch ends. transformers keeps them in pages and copies all of them together for each layer in each
  step; its pages are only counted now, not written. Not so with `eager_paged` and in the layers with a sliding window.
  Where transformers' cache is not as expected (checked when the model is loaded) or layers share their keys, its own
  attention stays, with a line in the log. When the pages run out, transformers starts a request anew, as before. Three
  requests of about 1,520 tokens: a step takes 68 ms instead of 219, two 59 instead of 146, one 45 instead of 90
  ([`serving/engine.md`](serving/engine.md) §7.2.2).
- A request that joins a running batch stays in it, also when it is the last one.
- `Engine.alone_first = False` sends every request the batch can serve to the batch (benchmarks, tests).
- Measured once each (Mac mini M1, 4 threads, torchnative 0.1.0b13 candidate, Qwen3-0.6B `q8_0`, compiled), alone first
  against always in the batch. One request with a short prompt: 37 against 26 tokens/s. A second one in the middle of
  the answer: its first token after 0.35 s against 0.11 s, and the first one paused for 0.3 s. A short second one while a
  prompt of about 2,500 tokens is read: its first token after 1.2 s against 6.6 s, and that of the long one after 10.4 s
  against 7.6 s. A second one that is longer than the first still waits until the first was read again.

Implemented (#63), `api/src/main/engine.py`:

- One transformers `ContinuousBatchingManager` per engine (`_Batcher`). Its loop runs while
  batched requests are in flight and stops when the last one leaves, keeping its KV cache; the
  model's own attention is restored then, so `model.generate` works between batches.
- Cancelling (`cancel` event) or closing one stream cancels that request in the manager; the other
  requests continue.
- Sampling is per request: `temperature`, `top_k`, `top_p`, `min_p` and `seed`. transformers'
  own batched sampler cannot do this: it draws all rows with one `torch.multinomial` on the global
  RNG, seeded once per manager (`generation/continuous_batching/model_runner.py`,
  `ModelRunner._sample`; `distributed.py`, `set_tp_seed`), so a sample depends on the other
  requests in the batch. The engine runs the manager greedily and samples in its own per-request
  logits processors instead: the last one draws each row's token from that request's own
  random stream (`random.Random(seed)`, plain Python, so no torch RNG is needed: torchnative has
  no `torch.Generator` yet), so the draw sequence of a request depends only on its seed. The
  exclusive path uses the same filters and draw (S1.11), so a seed gives the same tokens on both.
  Tests: `api/tests/test_sampler_rng.py` (draws, request ids, `typical_p` against transformers);
  `api/tests/test_batching.py` (`test_same_seed_sample_is_identical_batched_or_exclusive`);
  `api/tests/test_engine.py` (`test_seeded_exclusive_sample_reproduces_without_the_global_rng`).
- A filter whose argument is neutral for every row it would process (temperature 1, `top_k` 0,
  `top_p` 1, `min_p` 0, no seed: a greedy request) is an identity and is skipped, on both paths,
  and the `top_k` threshold comes from a partial selection of the batch's largest k
  (`torch.topk`) instead of a sort of the whole vocabulary. Neither changes a token: the filter
  at its neutral value returns the scores unchanged, ties and `-inf` included, and the k-th
  largest value is the same from a selection or a sort (`api/tests/test_sampler_rng.py`). #74: on
  torchnative each skipped filter saved a sort, a softmax or a cumulative sum over the vocabulary
  per decode step, see `serving/engine.md` §7.2.
- When every request that draws has `top_k`, `top_p` or `min_p`, its filters and draw run on the most
  likely tokens only, not on a sort of the vocabulary: `top_k` + 1 of them, or without `top_k` 64,
  and eight times as many until the last one taken is filtered out. The batch and the exclusive path
  use the same function (`_sample`), so a seed gives the same token on both. The token is the one the
  filters give in turn on the whole row, except where a probability sum is within float32 rounding of
  `top_p`, `min_p` or the drawn number, or where equal tokens lie across the edge of `top_p` (which of
  them stay is the sort's order). `typical_p` and a request without any filter keep the whole row.
  Tests: `api/tests/test_sampler_rng.py`.
- Each batched request gets a request id unique across engines (the sampler state is keyed by
  it), drawn under a lock so concurrent requests never share one without the GIL either (#180).
- Requests the batch does not serve take the exclusive path to their end (S1.11).
- A request must fit the cache on its own (prompt + new tokens <= `kv_cache_tokens`). transformers
  cannot serve a lone request that outgrows the cache: when the cache is full and nothing else can
  be evicted, `ContinuousBatchingManager` raises "No requests can be scheduled and no requests can
  be offloaded" (`continuous_api.py`, `_generation_loop_body`), the loop treats it as critical, and
  every request in flight fails. Several requests that fit alone but not together are handled by
  transformers: the newest are evicted (copied to a CPU pool if `cpu_offload_space` is set, else
  soft-reset and requeued with their tokens so far folded into the prompt,
  `offloading_manager.py`, `offload_requests`) and resume later; the engine's sampler counts for
  that fold.
- No CUDA graphs, CUDA streams, async batching or `torch.compile` are used (all turned off in the
  `ContinuousBatchingConfig`), so the same code is meant to run on torchnative.

**What an earlier request already read (#358).** A harness sends its whole sequence again with every
request. An answer never depends on earlier requests; the time it takes may.

- On the exclusive path a prompt of more than 512 tokens is read in parts of 512, whether or not
  an earlier one is there, and its keys and values stay in the engine afterwards (`api/src/main/prefix_cache.py`).
  The next request whose tokens begin the same goes on from the end of the last part that is equal.
- **The parts are a tree** (maintainer, 2027-01-02, INTENT G5). A node is one part: its 512 tokens and the keys and values of every
  layer for them. Conversations with the same instructions have those nodes in common, once in memory, and branch
  where they differ. A request takes nothing away: two can go on from the same beginning, also at the same time.
- A conversation that only goes on stays in its whole cache, and its nodes are pieces of that, so nothing is copied
  for it. When another prompt branches off, the pieces that leave the cache are copied out and those it needs are
  copied in. The copies hold the same bits.
  Every part is computed with the same tokens together as from an empty cache, so the answer is the
  same bit for bit. The tokens of an answer were computed one by one, so they are read again.
- **A drafting request (S1.18) does the same**: it takes what an earlier request read, with or without a drafter, and leaves its
  prompt for the next one. The parts hold the same bits either way. An autoregressive drafter with a cache of its own reads
  the prompt itself each time; Gemma 4's own drafters have none. With a DFlash drafter the prompt is read whole and
  not kept, as it drafts from what the target made of every token.
- Only tokens are compared: serving does not know which harness sent them. Clients need no setting.
- **Only between requests with the same API key** (its SHA-256 is compared, the key is not kept).
  Otherwise a client could tell from the time what another one had sent. Requests without a key
  share one another's; on a server open to a network, set `GEMSTONE_API_KEY`.
- A cache that no longer has every token in every layer (a sliding window that dropped some) cannot be taken apart and is not kept. A prompt of
  which nothing may be kept, and that cannot move to the batch, is read in one go: a limit is 0, or a sliding window would drop some of it (upstream
  PyTorch, or no room as in the next point).
- **Before the graphs are there**, a model with a sliding window (Gemma 4) reads a prompt longer than the window into the
  compiled model's cache, which keeps every position. Otherwise each question of a first start would read the whole
  talk again. It takes more memory (E4B: 1.3 instead of 0.4 GB at 11,700 tokens), so only where the prompt's keys and
  values fit `GEMSTONE_PREFIX_KV_MEMORY` and 1 GB stays free beside them (this number: agent proposal, not confirmed). The graphs go
  on from it when they come, with the same bits.
- The only limit is the memory: `GEMSTONE_PREFIX_KV_MEMORY` bytes for all trees of an engine; default an eighth of the
  machine's memory, at most 2 GB. The ends of the branches make room, the one used longest ago first, and never one that a request
  is using. So a prompt larger than the limit keeps its beginning. 0 keeps nothing. `GEMSTONE_PREFIX_CACHES`, which counted whole
  caches, no longer counts anything; its 0 still turns the reuse off. Unloading the model frees everything.
- On a phone: at most 256 MB, nothing while less than 1 GB is available (this number: agent proposal,
  not confirmed), and all are dropped when the system reports low memory, also while a model answers.
- A client that leaves while its prompt is read stops it at the end of the part.
- **The fixed beginning stays on disk over a start** (owner, 2027-01-02; `api/src/main/prompt_disk.py`, [`serving/prompt-on-disk.md`](serving/prompt-on-disk.md)).
  - Only the whole parts of what comes before the talk, the instructions and the tools: what the prompt has in common with two
    others that differ in the first question. Never what the user typed. And only once two talks of the same client with different
    first questions had it. Without instructions and tools nothing is written.
  - The file holds keys and values, no text and no tokens. With the model much of the text could be worked out from them, so they are
    treated like the text: `$HF_HOME/gemstone/prompts/<model>`, readable by the user only (0700, 0600).
  - Of a layer with a sliding window only the last whole parts that the window can reach from the end are in the file (Gemma 4: one part). A talk
    that goes on from the end, or after it, has the bits of reading everything. A prompt that parts from the file before its end reads from the
    start, as without it, and what it reads fills the gap in memory.
  - On for a server that only this computer can reach. Off for one open to the network, on phones, and when the server was started in a way that
    does not say where it listens. Only for models on the CPU.
  - At most `GEMSTONE_PROMPT_DISK` bytes for all models (default 1 GB; the longest unused go first; 0 turns it off and deletes what is
    there at the next start). Nothing is written when less than 10 GB would stay free (1 and 10 GB: agent proposal, not confirmed).
    What nobody used for 30 days is deleted when a model loads, and a model's files with the model.
  - A file is found by a SHA-256 over the tokens, the client's key, the model's files, the type, the quantisation and the versions. One that does not
    fit is not found; a damaged one is deleted and the prompt read as without it. The bits and the answer are the same.
  - Measured (Mac mini M1, Gemma 4 E4B, 5,632 tokens of instructions): first text after a start in 4.2 to 4.3 s instead of 45.7 s, the same
    answer; a file of 226 MB, written in 0.5 s.
  - `GET /api/prompts` says `on`, `available` (whether the switch can turn it on) and `bytes`; `PUT` with `{"on": false}` turns it off, also for the next
    starts, and deletes the files; `DELETE` only deletes them. The app has both in its settings (S2.7).
- Not covered: a request that goes to the batch because another one is there (how many tokens of a prompt a batch reads together
  depends on who else is in it, so whole parts cannot be promised there and `allow_block_sharing` stays off), a request that drafts, and the chat app, whose session has a cache of its own (S1.4).
- Reading in parts can change the last bits, and so an answer, against versions before this one.
  Measured on a Mac mini (M1, 4 threads, torchnative after 0.1.0b12, Qwen3-0.6B in `q8_0`, compiled): 24 tokens'
  logits after 2,100 were bit-equal with and without a kept cache, and reading in parts took 5 %
  longer (4.6 s against 4.4 s). First token of the second question, three runs each, same answer: a
  talk of 1,560 tokens 1.2 to 1.5 s instead of 2.9 to 3.2 s, one of 3,840 tokens 1.0 to 1.1 s instead of 9.1 s.
- The tree against the whole caches before it, measured on the same Mac (2027-01-02, Gemma 4 E4B for mobile, compiled, torchnative 0.1.0b13,
  instructions of 3,000 tokens, greedy; time to the first text, one run each). All 13 answers were the same.

  | | before | with the tree |
  |---|---|---|
  | one talk, first question | 27.5 s | 27.1 s |
  | the same talk, questions 2, 3, 4 (each about 400 new tokens) | 7.0, 7.1, 6.2 s | 6.8, 6.6, 6.2 s |
  | three talks in turn, first questions | 27.3, 8.7, 7.8 s | 29.7, 8.3, 7.8 s |
  | three talks in turn, second questions | 8.1, 8.7, 8.2 s | 4.1, 1.0, 4.1 s |
  | kept after one talk, after three | 557, 419 MB | 557, 653 MB |

  Before, only one of the three talks was held, so each question read everything after the instructions again. For the
  third questions the version before was disturbed by other work (12 to 14 s); with the tree they took 0.8 to 1.1 s.

Tests: `api/tests/test_alone_first.py` (a second request during the prompt, in the middle of the answer and at the same time);
`api/tests/test_prefix_cache.py` (bits, branches, requests at once, owners, memory, cancelling); `api/tests/test_prompt_disk.py` (the files: bits after a start, what is written and
when, rights, limits, damage, the switch); `api/tests/test_batching.py` (two and four concurrent greedy requests equal sequential
ones; a request in a batch attends to its own keys only; requests overlap in time, also with no `max_new_tokens`; a seeded sample is the same batched or alone, next to a greedy
neighbour; cancelling or closing one stream leaves the others correct).
Benchmarks: `benchmarks/batching_throughput.py` (1 versus N concurrent requests; measured on CI run
44592107867, [`serving/engine.md`](serving/engine.md) §7.1) and `benchmarks/batching_breakdown.py` (#74:
where one decode step's time goes, measured in one process as the raw model forward, transformers'
`ContinuousBatchingManager` driven step by step, and the full engine, with the ten most expensive
operators of one decode step; in the engine the model forward, each logits processor and the
sampling are timed inside the step as well, one step's logits processing is profiled by
operator, and the engine runs greedy and with the API's default sampling; method and the first
run in `serving/engine.md` §7.2). Both take `--dtype` (default float32) and print it; before #280 the
throughput script ran the checkpoint's bfloat16 while the breakdown ran float32, and the measure run now times
the throughput in float32 and bfloat16. Both run in
`.github/workflows/test-torchnative.yml` with `measure=true`, torchnative and upstream PyTorch on the
same runner, and their JSON is uploaded as one artifact. Test of the parts that need no model:
`api/tests/test_benchmarks.py`.

Unverified:

- Bit-level batch invariance of the forward pass. Batched and sequential runs push the same rows
  through matrix products of different shapes, and torch does not promise the same rounding for
  them. The sampler itself is row-independent; the tests check that results agree on SmolLM2-135M
  **in float32**, not that they always will. In bfloat16 (SmolLM2's checkpoint dtype) the top two
  logits tie exactly often enough that a one-ulp difference between batch shapes flips the token:
  CI saw a greedy reply diverge at a step where both candidates scored exactly 21.375. The
  equality criteria are therefore stated for float32; upstream PyTorch is not self-consistent in
  bfloat16 either.
  On macOS arm64 even float32 is not batch-invariant: `F.linear` rows differ by 1e-5 to 2e-4 with the
  batch size (upstream torch 2.15 and torchnative 0.1.0b11 alike), and the float32 `lm_head` of a q8_0
  model flips a near-tie token, so `test_q8_0_concurrent_greedy_requests_equal_sequential` fails there.
  S1.11 is kept (team leader decision, 2026-11-30); the fix is a batch-invariant arm64 decode GEMM in
  torchnative ([thisisthepy/torchnative#464](https://github.com/thisisthepy/torchnative/issues/464)),
  and the test stays red until it ships. torchnative 0.1.0b12 (the new floor) brings both fixes this
  test needed: arm64 decode `F.linear` (#464, PR #465) and CPU SDPA batch invariance
  ([thisisthepy/torchnative#466](https://github.com/thisisthepy/torchnative/issues/466), PR #467), and the
  decode-shaped CPU SDPA kernel (#424); with it the test passes on macOS arm64
  (run 48651201501, `pytest-macos-315t`: 558 passed).
- torchnative: `test_batching.py` passes on torchnative 0.1.0b10, 0.1.0b11 and 0.1.0b12 (runs 44828289290,
  44877496387, 48662241626); throughput against upstream PyTorch is recorded in [`serving/engine.md`](serving/engine.md) §7.1 and #74.
- Prefix sharing in continuous batching (`allow_block_sharing`) stays off: its blocks may come from
  another grouping of tokens, so an answer could depend on earlier requests. What the exclusive path
  reuses instead is described above. The chat app's stateful WebSocket sessions reuse
  their own prefix KV through a per-session `DynamicCache` on the exclusive `generate` path instead
  (S1.4, #211; [`serving/prefix-reuse.md`](serving/prefix-reuse.md)).

### S1.13 Paged attention (paged KV cache): `partial` · G5

The KV cache is allocated in fixed-size blocks shared by all requests of a model, so memory is held
per token in use, not per maximum context. Part of S1.11.

Implemented (#64), `api/src/main/engine.py`: batched requests run on transformers'
`PagedAttentionCache` with `paged|sdpa` attention (`Engine(attn_implementation="sdpa_paged")`,
the default) or `paged|eager` (`"eager_paged"`). From transformers 5.19 `paged|sdpa` is plain
`sdpa` (transformers drops the prefix and serves the paged cache with it), and 5.23 deprecates the
prefixed name with a FutureWarning, so the engine requests plain `sdpa` and requires
transformers >= 5.19 (#164 device run, 2026-11-30); pytest turns that warning into an error. `pyproject.toml`
allows `>=5.22,<5.28`, the range the tests have passed with (2026-12-26). It has an upper end because a minor release
can change a reply without an error: 5.24 renamed `past_key_values` to `cache` (`kv_cache.cache_argument`), and 5.25
turned on kernels, layers whose code comes from the Hub, which the engine turns off (`use_kernels=False`). The engine takes the
implementation transformers settles on when it is the prefixless name of the requested one (#184,
`api/tests/test_attention_switch.py`). Both are plain torch ops (gather, matmul or
`scaled_dot_product_attention`, softmax). The cache holds `kv_cache_tokens` tokens (default 8192)
in pages of `page_size` tokens (default 64); one forward pass takes at most `max_batch_tokens`
tokens (default 256; longer prompts are prefilled in chunks) and `max_batch_requests` requests
(default 16). On CPU transformers sizes the cache with `psutil`, which is therefore a dependency.

Tests: `api/tests/test_batching.py` runs on `sdpa_paged`. `eager_paged` has no test on the real
model. A torchnative paged-attention kernel for speed is `planned` (#74).

### S1.14 Model management: `partial` · G5

Follows from *Ollama replacement*. Served through the Ollama-compatible API (S1.15); the local
model store is the Hugging Face cache (`HF_HOME`).

Implemented (M3 scope, #66; several resident models and derived models, #75),
`api/src/main/registry.py`:

- **Names.** A request names a model by Gemstone id, Ollama name or Hugging Face id:

  | Name | Hugging Face id |
  |---|---|
  | `qwen3`, `default`, `qwen3:0.6b`, `qwen3:latest` | `Qwen/Qwen3-0.6B` |
  | `smollm2:135m` | `HuggingFaceTB/SmolLM2-135M-Instruct` |
  | `<org>/<repo>` (optional `:latest`) | itself |

  Any other name, or another tag on a Hugging Face id (`…:q4_K_M`), is unknown (404).
- **Pull** (`POST /api/pull`) downloads the repository's safetensors weights, config, tokenizer and
  chat template files into the cache, one file at a time, reporting the bytes so far twice a second, each at the
  revision `main`: huggingface_hub then writes `refs/main`, which an offline load of the default
  revision (`local_files_only=True`) resolves through. A model fetched on first use (a catalogue
  name over the WebSocket or the OpenAI API, or `acquire(fetch=True)`) takes the same path.
  A pull whose missing files do not fit on the disk is refused before the first one (#328): `registry.NotEnoughSpace`,
  answered like a failed download, with a text that has both sizes. `GET /api/pull?model=` (Gemstone's own, not Ollama's)
  tells it beforehand: `model` (the Hugging Face id), `size`, `download_size` (what is not in the store) and `free_space` in bytes, and `downloaded`.
  A repository whose Hub file list has no `*.safetensors` (only `.bin`, GGUF, ...) is refused
  **before anything is downloaded** (#119): `registry.UnsupportedModel`, answered as an Ollama
  stream line `{"error": ...}` or, with `stream: false`, HTTP 400 `{"error": ...}`.
- **Present means complete (#110).** The store treats a cached model as present, and lists it,
  only when its snapshot holds `config.json` and every weight file: each shard that
  `model.safetensors.index.json` names, or else at least one `*.safetensors`. A copy left partial
  by an interrupted pull is absent: the next pull or fetching `acquire` downloads it again (files
  already complete are reused by the cache), and `DELETE /api/delete` still removes it.
- **Only causal LMs are listed (#119).** `HFStore.list` (so `GET /api/tags`, `/api/models`,
  `/v1/models` and the app sidebar) keeps a complete cached repo only if its snapshot's
  `config.json` describes a causal LM (`is_causal_lm`): `architectures` has an entry ending in
  `ForCausalLM` or `LMHeadModel`; with no `architectures`, `model_type` must be in transformers'
  `AutoModelForCausalLM` mapping, which is read from transformers' file where it can be, so that the
  first list does not wait for an import of torch. This reads files only (no network, no model load). Limits:
  it does not check for a chat template (a base model such as `gpt2` is listed), and an
  `architectures` list is trusted over `model_type`. `show` and loading by explicit name are not
  filtered. Safetensors headers are read once per snapshot and cached, not on every call.
- **List** (`GET /api/tags`) and **show** (`POST /api/show`) read the cache: size on disk, revision
  hash as `digest`, `model_type` as family, `max_position_embeddings` as context length, and the
  chat template (capabilities `tools` / `thinking` are inferred from it).
- **Remove** (`DELETE /api/delete`) unloads the model if resident and deletes its cached revisions.
- **Residency (#75).** Several models are resident at once, bounded by a count and an optional
  memory budget:

  | Setting | Default | Meaning |
  |---|---|---|
  | `GEMSTONE_MAX_LOADED_MODELS` | `3` | Most resident models (minimum 1), as Ollama's `OLLAMA_MAX_LOADED_MODELS`. |
  | `GEMSTONE_MAX_MODEL_MEMORY` | unset (no budget) | Total memory of the resident models: bytes, or a number with a unit (`8GB` = 8e9, `8GiB` = 2^33). |
  | `GEMSTONE_LOAD_TIMEOUT` | `5m` | How long a load waits for room (seconds or a Go duration), as `OLLAMA_LOAD_TIMEOUT`. |

  A bad value fails at start-up naming the variable. The same limits are the `Registry`
  constructor's `max_loaded`, `max_memory` and `load_timeout`.

  - **Eviction.** Loading a model that does not fit the count or the budget evicts idle models,
    least recently used first (last acquire or release), until it fits. A model with an active
    lease (a generation in flight, a WebSocket chat, an open stream) is **never** evicted. A model
    alone is never refused for being over the budget: it loads once the others are gone.
  - **Waiting.** When room can only come from busy models, the load waits for one to become idle,
    for at most `GEMSTONE_LOAD_TIMEOUT`. It then fails with `registry.ModelBusy` (a
    `TimeoutError`), which the APIs report as: Ollama HTTP 503 `{"error": ...}`, OpenAI HTTP 503
    (`type: server_error`, `code: server_busy`), the chat WebSocket close code 1013 (try again
    later). Loads are one at a time.
  - **Memory.** Before loading, a model's footprint is estimated from its safetensors headers
    (else its size on disk). After loading, the figure the engine reports replaces it:
    `Engine.memory_bytes` (function `engine.memory_bytes`), the parameters and buffers at their
    element size plus the paged KV cache (keys and values, every layer) when batching is on.
    Activations and allocator overhead are not counted, so the budget is an estimate, not a
    guarantee.
  - **Keep-alive.** A model is loaded only from the cache (no implicit download; a model that is
    not there is a 404 asking to pull it first), except a catalogue model, fetched on first use.
    Each model has its own `keep_alive` (seconds or a Go duration such as `5m`; default 5
    minutes; `0` unloads that model at once, the others stay; negative keeps it until it is
    evicted). An idle model is never unloaded mid-generation. `GET /api/ps` lists every resident
    model, latest expiry first, with `size` (the memory figure above) and `expires_at`
    (`9999-12-31T23:59:59Z` when it never expires; `size_vram` is always 0).
- **Derived models: copy and create (#75).** A derived model is a name for a local model with
  its own `system` prompt and `parameters`; it shares the weights, so it costs no memory beyond
  the base model (a derived and a base name are the same resident model). Records live in one
  JSON file, `$HF_HOME/gemstone/aliases.json` (`GEMSTONE_ALIASES` overrides the path): next to the
  cache so they move with `HF_HOME`, outside `hub/` which `scan_cache_dir` expects to hold only
  repositories. Names are `name[:tag]` (lower case, letters, digits, `.`, `_`, `-`, no `/`;
  `name` means `name:latest`) and never a built-in name (`qwen3`, `smollm2:135m`, ...). A request
  to any API names a derived model like any other; its `system` is added when the request has no
  system message and its `parameters` are defaults under the request's own options (Ollama
  API, OpenAI API for the sampling ones, `num_predict` and `stop`). `/api/tags` lists a derived
  model after the local models when its weights are in the store; `/api/delete` on a derived
  name removes only the record, never the weights.
- **One owner for every entry point (#89).** The registry is the only place engines are loaded.
  The chat app's WebSocket (S1.4), the OpenAI API (S1.10) and the Ollama API (S1.15) all lease
  the model from it, so at most one engine exists, one model is loaded once whichever API asks
  first, `GET /api/ps` reports what is really in memory, and a model switch from any API waits for
  the generations of every other API on the resident model. keep_alive (default 5 minutes)
  applies to all three. Each loaded engine is wrapped in its model class (S1.7), which the
  WebSocket uses for its system prompt, defaults and tools; the two compatible APIs use the
  engine directly. Sessions (S1.3) hold only a model name.
- **Every lease is released exactly once (#93).** A request's lease ends when its reply ends,
  however it ends: completed, failed, cancelled, or the client gone. A streaming reply (OpenAI
  S1.10, Ollama S1.15) leases the model before its response starts; the response releases the
  lease (and stops the generation) when it has been sent, when it ends without its body being read
  (the client disconnected before the response started), or when it is discarded unsent, so a
  later model switch never waits on a reply nobody receives. A request cancelled while it waits
  for the model (behind a switch, say) releases the lease it is granted afterwards. Code:
  `api/src/main/leases.py` (`acquire`, `LeasedStreamingResponse`).
- **Catalogue.** `registry.CATALOGUE` holds Gemstone's models (`qwen3`, `default`) with their
  display names and model class; it replaces `settings.MODEL_LIST`. `Registry.models()` lists it
  plus the other local models, for `GET /api/models` and `GET /v1/models` (S1.2).

Not yet: memory accounting beyond weights and KV cache (activations, allocator overhead), GPU
placement beyond `size_vram` (S1.17), GGUF.

Tests: `api/tests/test_multi_resident.py` (fake engine and store: two models resident and
serving, count and memory eviction in least-recently-used order, the engine-reported footprint,
a model over the budget loading alone, a busy model never evicted, waiting then proceeding on
release, the timeout error, per-model keep_alive, `/api/ps`, the environment variables, byte-size
parsing, aliases and their JSON file, the alias file's default under `HF_HOME`, the memory
estimate of an engine); `api/tests/test_ollama_api.py` (fake engine and fake store; nothing is loaded or
downloaded); `api/tests/test_residency.py` (one engine for WebSocket, OpenAI and Ollama; switches
wait for another API's generation; `/api/ps` after WebSocket and OpenAI loads; the catalogue
listings; model-class mapping); `api/tests/test_lease_release.py` (the ASGI app driven by hand: a
client gone before a stream starts, a stream dropped unsent, finished replies, and a
cancelled acquire each release exactly once, and a switch to another model then completes).

### S1.15 Ollama-compatible API: `partial` · G5

Follows from *Ollama replacement*, so existing Ollama clients can use Gemstone. Served next to the
OpenAI-compatible API (S1.10). Code: `api/src/main/ollama_api.py` (an `APIRouter` included by
`server.py`).

Implemented (M3 scope, #66; the rest of the commands, #75):

- `POST /api/chat`, `POST /api/generate`, `GET /api/tags`, `POST /api/show`, `POST /api/pull`,
  `DELETE /api/delete`, `GET /api/ps`, `GET /api/version` (below).
  `GET /api/ps` shows every resident model whichever API loaded it (S1.14).
- `POST /api/copy`, `POST /api/create`, `POST /api/embed`, `POST /api/embeddings` and
  `POST /api/push` (below).
- Streaming is NDJSON by default; `"stream": false` returns one JSON object. Errors are
  `{"error": "..."}`: 400 for a malformed request, 404 for an unknown or not-pulled model, 501 for what Gemstone does
  not offer, 503 when a load timed out waiting for room (S1.14) or a model cannot be downloaded because the
  machine is offline or the download failed (the message names the model, #114; `/api/pull` too), 500 for a pull of an unknown repository. An error after streaming has started arrives as a final `{"error": ...}` line.
  A stream whose client is gone before it starts still releases the model (S1.14).
- **Health and version (#118).** `HEAD /` answers 200 with no body and needs no API key, as Ollama's
  does; `GET /` keeps serving the bundled web client. `HEAD` and `GET /api/version` return
  `{"version": "<Gemstone version>"}`, the single constant `VERSION` in `api/src/main/version.py`
  (equal to `pyproject.toml`, checked by a test; the project is not installed, so
  `importlib.metadata` cannot be used). It is a plain `MAJOR.MINOR.PATCH` string, which is what Ollama
  clients compare as semver; Gemstone's `1.x` is above every Ollama `0.x`, so a "requires Ollama >=
  0.x" gate passes.
- **Names (#118).** The names that resolve to the catalogue model (`Qwen/Qwen3-0.6B`) are `qwen3`,
  `qwen3:latest`, `qwen3:0.6b`, `qwen3:0.6b-fp16` and `default` (case-insensitive); `smollm2:135m` maps
  to `HuggingFaceTB/SmolLM2-135M-Instruct`; `Org/Model[:latest]` is a Hugging Face id. Nothing else
  is mapped: Ollama library names such as `llama3.2` are not available. Such a name is a 404
  whose message lists the names above and says a Hugging Face id (`Org/Model`) can be pulled. The
  same text is used for `/api/pull`, `/api/show` and the OpenAI API.
- **First use (#118).** `/api/chat`, `/api/generate` (also load-only) and `/api/embed`/`/api/embeddings`
  download a catalogue model that is not in the cache (`qwen3` and the Ollama names that map to it),
  as the app and the OpenAI API do, so `ollama run qwen3` works on a fresh install. Any other model
  that is not pulled stays a 404; an offline or failed download is a 503 (#114).
- **Chat.** `messages` (`role`, `content`, `tool_calls`, `tool_name`); a
  message with `images` is a 400 that names the model and the reason (text only). `thinking` of an
  earlier message goes to the chat template as `reasoning_content`; the template decides whether the
  model reads it. `tools` go to the chat template; a `<tool_call>{json}</tool_call>` block the
  model emits becomes `message.tool_calls: [{function: {name, arguments}}]` and is never executed
  (pass-through, S1.10). A block that is not valid JSON stays in the content as text.
- **Thinking (#118).** `think: false` passes `enable_thinking=False` to the chat template, so a
  Qwen3-style model skips its reasoning, and drops any `<think>` block from the reply; `think: true`
  (or a level string such as `"high"`) passes `enable_thinking=True` and returns the block as
  `message.thinking`; unset passes nothing: the template's default applies (Qwen3 thinks), and a
  `<think>` block the model writes is returned as `message.thinking` (`thinking` on `/api/generate`),
  never in `content`, as Ollama does ("The reasoning output and answer use separate fields",
  docs.ollama.com/capabilities/thinking; #270). `/api/chat` and `/api/generate` behave alike.
- **Options.** `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty` and `seed`
  go to the engine unchanged; `num_predict` becomes `max_new_tokens` (unset or ≤ 0 means up to the
  context length); `stop` cuts the output at the first stop string and stops generation (best
  effort, on the raw text). `num_ctx` and the other Ollama options are accepted and ignored. Unset
  options keep the engine's defaults, not Ollama's.
- **Load / unload.** A chat with no messages (or a generate with no prompt) only loads the model
  (`done_reason: "load"`), or with `keep_alive: 0` unloads it (`"unload"`).
- **Generate.** `prompt` and `system` become a system and a user message through the chat
  template. `raw: true` is refused (400): the engine always applies the chat template.
  `suffix`, `template`, `context` and `format` are ignored; `images` are a 400, as in a chat.
- **Too long is an error, which differs from Ollama (#357).** A prompt that leaves no room for an
  answer in the model's context is a 400 before anything is generated, also for `"stream": true`.
  Ollama drops old messages without a word unless `truncate: false` is sent. Gemstone does so only
  for a client that sends `truncate: true` itself: the oldest messages go until the prompt fits, the
  system messages and the last message stay, and when those alone are too long it is a 400 too.
  Nothing of a sequence is cut in silence, because a harness builds it (`INTENT.md` 4.1).
- **Final fields.** `done_reason` is `stop`, or `length` when `eval_count` reaches the limit in force:
  `num_predict`, or the room the prompt leaves in the context or the KV cache (S1.12) when that is smaller.
  `prompt_eval_count` is the templated prompt's token count; `eval_count` re-tokenises the
  generated text (it can differ from the generated token count by a token or two, and excludes the
  end-of-sequence token). Durations are wall-clock nanoseconds: `load_duration` is the load done
  for this request (0 when already resident), `prompt_eval_duration` runs to the first chunk,
  `eval_duration` from the first chunk to the end. Counts are omitted when the engine has no
  tokenizer.

- **Copy** (`POST /api/copy`, `source`, `destination`) names a local model, or a derived model
  (it inherits its system and parameters), anew; 200 with an empty body. 404 when `source` is not
  in the local store; 400 when `destination` is not a valid name or is a built-in name. An
  existing derived `destination` is replaced.
- **Create** (`POST /api/create`) makes a derived model (S1.14) `from` a local model (or a derived
  one, whose settings it inherits) with an optional `system` string and a `parameters` object
  (`temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `seed`, `num_predict`,
  `stop`, `num_ctx`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`; another name or a
  mistyped value is 400). It streams `using <id>`, `writing manifest`, `success`, or with
  `"stream": false` `{"status": "success"}`. **Out of scope, 501:** `template` (Ollama's are Go
  templates; Gemstone always formats prompts with the model's Hugging Face Jinja chat template),
  `files`, `adapters`, `quantize`, `modelfile` (send `from`, `system` and `parameters` instead)
  and `messages`; each answers with a message saying why. No weights are created or converted.
- **Embeddings** (`POST /api/embed`: `input` a string or list, `truncate` default true, `keep_alive`;
  response `embeddings`, `total_duration`, `load_duration`, `prompt_eval_count`). The legacy
  `POST /api/embeddings` takes one `prompt` and returns `embedding`. A vector is the mean of the
  model's last hidden state over the text's tokens, scaled to unit length (`Engine.embed`). It is
  usable for similarity but weaker than a dedicated embedding model's. A text over the context
  length is cut to it, or with `truncate: false` is a 400; an empty input is a 400; an engine
  without `embed` is 501. It runs on the engine's exclusive path, so it waits for a batched
  generation to end (S1.12) and loads the model like any request.
- **Push** (`POST /api/push`) is **501**, always: Gemstone's models come from the Hugging Face
  Hub, not an Ollama registry, so there is nowhere to push to; the error says to upload with
  `hf upload`.
- **Pull** streams one `pulling <file>` event per file with `digest`, `total` and `completed`
  (before and after the file, from the Hub's file sizes; not per byte), then `success`.
- **Show** also returns `modelfile` (read-only, a description: `FROM`, `SYSTEM`, `PARAMETER`),
  `parameters`, `system` (derived models) and `general.parameter_count` (from the safetensors
  headers); a derived model's `details.parent_model` is its base. **Delete** of a derived name
  removes the record only.

Status `partial` stays. Not yet: `format` (JSON / schema output), blobs (`/api/blobs`), Modelfile
text and templates, adapters, quantizing, `logprobs` and image input. Concurrent requests on one
model share its engine, which batches them (S1.12).

Tests: `api/tests/test_ollama_api.py`: on a fake engine (streaming and non-streaming chat and
generate, tool-call pass-through, option forwarding, stop, think, tags / show / ps, keep_alive,
model switching and the no-unload-mid-generation rule, delete, pull with a mocked downloader, error
format), and one test on the real engine (SmolLM2-135M, `test_chat_on_the_real_engine`);
`api/tests/test_multi_resident.py`: copy, create (and what it refuses), derived models in the
Ollama and OpenAI APIs, show, embed and the legacy embeddings, push 501, pull progress.

### S1.16 4-bit quantised weights: `partial` · G5

An Ollama replacement has to run models at roughly 4-bit quality (#67; in 1.0, owner 2026-11-21).
torchnative's `TorchnativeConfig` quantises the weights as they load, through transformers'
`HfQuantizer` slot. torchnative 0.1.0b11 lists its formats in `torchnative.quant.FORMATS()` (GGUF
spelling: `q8_0`, `q4_0`, `q4_1`, `q4_k`, `q5_k`, `q6_k`, ...).

- `GEMSTONE_QUANTIZATION` (S1.17) loads every model the server serves with one of those formats.
  Unset or empty means the checkpoint's own weights. A value not in `FORMATS()`, or any value on
  upstream PyTorch, makes the model fail to load with a message naming the value and the accepted
  formats (or `uv sync --extra torchnative`); the server reports it as any other load failure (S1.14).
- `q4_k` is the 4-bit format. torchnative's figures are weight errors on random Gaussian
  matrices (Q4K 7.5% relative RMS, Q4_0 8.5%; torchnative `docs/graph/QUANT.md` §7), not model
  quality; on SmolLM2-135M `q4_0` put the logits 29.5% off and generation diverged at the 7th token
  (`docs/graph/QUANT2.md`). Q4K packs 256 weights per block, so a model whose linear layers are not
  multiples of 256 wide (SmolLM2-135M: 576) cannot take it; torchnative refuses by name. `lm_head`
  stays dense (torchnative's default for a tied output embedding).
- Quality bound (agent proposal, not confirmed): on Qwen3-0.6B in float32, over the four test
  prompts, `q4_k`'s most likely next token agrees with the unquantised model's on at least 3 of 4,
  and it is not further from the unquantised model than `q4_0`, measured in the same run on the same
  model: over the first 256 tokens of `README.md` (the passage of fable-tn's reference measurement; run
  44990742713 scored 23 prompt positions, too few for a standard error), the paired difference KL(`q4_k`) minus KL(`q4_0`) has a
  mean no larger than two standard errors; `q4_k`'s top-1 agreement over those positions is at least 0.75;
  and `q8_0`'s mean KL is below a quarter of the smaller 4-bit one (each fails on a broken Q4_K; fable-tn
  measured the two 4-bit formats equal at model level with llama.cpp's reference arithmetic, 2026-11-22). A fixed logit-RMS bound (15%) was dropped: it had no
  derivation, and run 44912298139 measured 27.2% for `q4_k` with all 4 next tokens agreeing. A
  comparison of four last-position KL values (run 44946628389: `q4_k` 0.237, `q4_0` 0.107) was dropped
  too: four samples cannot order two formats, and torchnative's `q4_k` equals llama.cpp's reference
  (fable-tn, 2026-11-22). The test also
  records `q8_0`, logit relative RMS and the greedy 16-token prefix that matches, in the CI job
  summary: `api/tests/test_quantization.py::test_q4_k_stays_within_the_stated_bound_of_the_float_model`
  on torchnative (`torchnative_only`).

Not yet: GGUF checkpoints (torchnative reads them, S2.5 there; Gemstone does not offer them), a
per-model format (Ollama `create`'s `quantize` stays 501, S1.15).

### S1.17 Serving device and weight format: `partial` · G5

Two server settings apply to every engine the registry loads (S1.14), from the environment:

- `GEMSTONE_DEVICE` (default `cpu`): `cpu`, `cuda`, `cuda:<index>` or `mps`. A malformed value is
  refused when the server starts, naming the accepted ones. A device the installed torch cannot
  use (no CUDA build, no GPU, no MPS) makes the load fail with a message naming the device and,
  for CUDA, `uv sync --extra cuda`.
- `GEMSTONE_QUANTIZATION` (default none): S1.16.

A model class's own `engine_options` (S1.7) win over both. `GET /api/ps` reports where each resident
model runs: `size_vram` is its `size` when its engine is on `cuda` or `mps` (0 on the CPU), and
`details.quantization_level` is the format in upper case (`Q4_K`) when it was loaded quantised. Every load logs
one INFO line on `gemstone.engine` naming the model, the device its weights are on, the dtype, the
quantization and whether batching is on (#282), then the load's total seconds and the seconds of each
phase: importing torch and transformers, the tokenizer, reading the weights, the move to the device (which
creates the CUDA context on a first CUDA load) and setting up batching (#284).

**CUDA (#164; in 1.0, owner 2026-11-21).** `uv sync --python 3.15t --extra cuda` installs PyTorch's
CUDA 13.2 wheels from `https://download.pytorch.org/whl/cu132` on Linux and Windows; the extra
conflicts with `torch` and `torchnative`, and on macOS it resolves to PyPI's torch, which has no
CUDA. With `GEMSTONE_DEVICE=cuda` the engine, continuous batching and the paged KV cache run on the
GPU through the same public torch / transformers API (no CUDA graphs, S1.12).

Tests: `api/tests/test_serving_options.py` (parsing, refusals, precedence, that the registry passes
the settings to every engine, the unavailable-device message, and that `uv.lock` resolves the
`cuda` extra to CUDA wheels), in CI. The GPU check is the owner's manual run, not CI (owner,
2026-11-21: "그건 내가 테스트 해줄테니까 ci로 안할거야"): on a machine with an NVIDIA GPU,
`uv sync --locked --python 3.15t --extra cuda`, then
`GEMSTONE_TEST_DEVICE=cuda uv run --extra cuda pytest -m real_model -v`, then the server with
`GEMSTONE_DEVICE=cuda uv run --extra cuda python -m api run server` and one chat. `partial` until that
run passes and is recorded on #164.

### S1.18 Speculative decoding: `partial` · G5

A small drafter proposes a block of tokens, the target checks them in one forward pass and keeps the
ones it would have picked itself (#307, owner request of 2026-12-26). Agreed so far (design comment on
#307, accepted by the team leader on 2026-12-26): the first release drafts only for a request that runs
alone (stage A); drafting inside the batch is decided after measuring.

- `Engine(assistant_model=, num_assistant_tokens=)`, named as in transformers' `generate`, loads an
  autoregressive drafter next to the target, in the
  target's dtype and on its device. With torchnative on the CPU in float32, the table of Gemma 4's drafter stays in its file in bfloat16, and only the rows a call reads are converted (`torchnative.compile.drafter.table_in_file`). `num_assistant_tokens` (default 4) is the fixed length of a block.
- When the config of `assistant_model` names the architecture `DFlashDraftModel`, it is a block-diffusion drafter
  (DFlash, arXiv 2602.06036; first model `z-lab/Qwen3-4B-DFlash-b16`), read by our own module
  `api/src/main/models/qwen3_assistant/` for Qwen3 targets (`Qwen3AssistantModel`, `Qwen3AssistantConfig`; the
  names follow transformers' `muse_glimmer_assistant`, and the checkpoint's own names are mapped when it is
  read). That module is written from the paper, the config and the tensor
  names; no Python file of a model repository is downloaded or run. One forward pass of the drafter proposes
  a whole block from the target's hidden states and shares the target's embedding and output head.
  `num_assistant_tokens` defaults to the block size it was trained with minus one, and may be smaller, not larger.
- A DFlash drafter is refused with a `ValueError` when its hidden size, vocabulary size or number of target
  layers differs from the target's, when its config lacks a needed entry or has a layer without full
  attention, or when its tensors do not match.
- Gemma 4's own drafters (`google/gemma-4-*-it-assistant`, `model_type` `gemma4_assistant`) are transformers'
  `Gemma4AssistantForCausalLM`, drafted with by transformers' own loop. Such a drafter has no keys and values
  itself: it reads those of the target's last full and last sliding-window layer, and starts from the target's
  last hidden state, so it reads no prompt. `num_assistant_tokens` defaults to 2 on a CPU, where a
  drafted token costs about a quarter of a pass, right or wrong (E4B on an M1, torchnative#623), to 1 on a phone
  (below), and elsewhere to the checkpoint's
  `generation_config.json` (6 for E2B and E4B). It is refused with a `ValueError` for a target that is not a Gemma
  4 model or has another hidden size. `api/src/main/models/gemma4_assistant.py` holds what transformers lacks:
  - 5.23.0 cannot build these drafters ("The set of layer types producing a cache is different ..."), and gives them
    nothing from a target without shared layers. Repaired when a model is loaded; 5.24.0 repaired it upstream.
  - In every release up to 5.27.1, after a block is rejected in part the drafter reads the keys and values of
    one rejected token, and of all rejected ones once the sliding window (512 tokens) is full. The reply is right
    all the same. The engine gives it the accepted tokens only, in the request's own thread: the compile in the background (S1.11)
    drafts with the same drafter and is not disturbed. What this gains in accepted tokens is not measured.
  Tested with transformers 5.22.0, 5.23.0, 5.24.1 and 5.27.1; the drafting loop of 5.19.0 fails with this drafter.
- **On phones** only E4B drafts, with its own drafter and one token at a time (`AssistantEntry.phones`; team leader and
  the on-device session, 2026-12-28). Measured on a Galaxy Z Flip4 in the third of three answers of 300 tokens, when it
  is hot: code 7.7 tokens a second against 5.8 without a drafter, prose 6.6 against 5.7. In another run two drafts gave
  6.1 and 4.8 where one gave 7.7 and 6.7. Another pair needs its own measurement. Under `auto` a reply that is slower goes on without it.
- A drafter that is missing or refused leaves the model without one when the engine's `speculation` is `on` or `auto`,
  with a line in the log. With `off` it raises: then somebody named it for `draft=True`.
- A drafter is refused with a `ValueError` when its tokenizer maps any token to a different id than the
  target's, or when it can propose an id the target has no embedding for.
- `engine(messages, draft=True)` drafts for that request, on the exclusive path (S1.11). Without
  a drafter it is a `ValueError`. `draft=False` does not draft, and `draft=None` (default) follows the engine's
  `speculation`:
  - `off` (default): never.
  - `on`: a request that finds the model free drafts. A request that finds the model busy joins the
    batch as before, and ends the drafting of the one that runs (hand-over, below).
  - `auto`: as `on`, but only where drafting is the faster way. The engine times a reply without the drafter first,
    from its first chunk to its last, one that had the model to itself and is at least 16 tokens long. From then on
    every request drafts, and one that is slower than that over at least 16 tokens goes on without the drafter, on
    the same cache, to its end: how many tokens are accepted depends on the text. After two such replies in a row
    the next 2 requests do not draft, after three 6, after more 14; a reply that drafts to its end resets that.
    Every 16th request runs without the drafter, to time it again, and the times start anew when the compiled
    model takes over (S1.11). transformers' `num_assistant_tokens_schedule` cannot do this: it never goes below
    one drafted token, and Gemma 4's drafting does not read it. `on` and `draft=True` always draft to the end.
- **With the compiled model.** Where torchnative can compile the check of the drafted tokens
  (`in_background(model, assistant_model=)`, torchnative#623), a drafting request takes the compiled model once it is
  ready, as other requests do (S1.11). A DFlash drafter, and an older torchnative, draft on the uncompiled model.
- **Hand-over.** When a request waits to join the batch while another one drafts, the drafting one stops at the
  end of its block, joins the batch with the tokens accepted so far and goes on there, without its drafter, to
  its end. The second request waits for one block and not for a whole reply. The first keeps the model through
  the change: it does not queue again and cannot fail with `ModelBusy` in the middle of a reply. Its next token
  takes the draw of its seed that follows the ones used, and the text goes on where it ended, a character
  whose bytes fall on both sides included. The batch computes the prompt and the accepted tokens again.
  What the batch cannot serve (S1.12: `typical_p`, `repeat_penalty`, options for `generate`, a session cache, a
  request larger than the paged KV cache, batching off) drafts to its end, and the others wait. So does a
  drafting request when the one that waits needs the model alone (`draft=True`, an embedding).
- A drafting request without a token limit gets the limit it would have without the drafter (S1.11).
- **Settings.** `GEMSTONE_SPECULATION` (`off`, `on`, `auto`; a malformed value is refused when the server starts)
  is the `speculation` of every engine the registry loads (S1.14), `inapp.configure(speculation=)` that of the
  in-app engine (S3.1). The registry's `ASSISTANTS` names the drafters of a target, the preferred one first:
  for `Qwen/Qwen3-4B` `Qwen/Qwen3-0.6B`, then the diffusion drafter `z-lab/Qwen3-4B-DFlash-b16`, which had fewer
  tokens accepted per pass in the measurement on #309, above all in Korean. For `google/gemma-4-E2B-it` and
  `google/gemma-4-E4B-it` it is the drafter made for each, also for their phone checkpoints
  (`...-qat-mobile-transformers`), which have none of their own; how many tokens those accept is not measured. The drafters are not listed as models to chat with.
- **Download and memory.** A drafter is used only when it is in the local store. Nothing downloads it but a
  pull by its own name, and on a phone the download of its target in the app (S3.1): loading a target without one logs its name and size. `GET /api/models` lists a target's
  `assistants` with `hf_id`, `kind`, `download_size` (bytes of all files a pull fetches) and `downloaded`, and its
  `speculation`, the mode of the engine. When a drafter is pulled or deleted while the mode is not `off`, a resident
  target of it is unloaded after its replies, and loads with or without it for the next request. A drafter that will be loaded counts
  in the target's memory estimate (S1.14), and in the `size` that `GET /api/ps` reports once it is loaded;
  `details.speculation` there is the mode when it is not `off`.
- **A drafter does not choose the reply.** At each position the target's own sampler (S1.12) picks the
  token, from the request's seed and the position alone, and a drafted token is kept only when it is that
  token. This covers greedy and sampled requests, `typical_p` and `repeat_penalty`. On PyTorch a block pass
  and one-token passes round differently, so a reply can part from the undrafted one where the choice is a near
  tie. In bf16 the rounding is large enough to see: up to 0.44 in a logit with `Qwen/Qwen3-0.6B`, and most seeded
  replies of 48 tokens parted at some token. For each of the 14 compared, both runs had the same random number, and
  the rounding had moved the edge between two tokens across it. In float32 12 of 12 replies were equal. A test
  accepts a different token only where it is shown to be a near tie; on torchnative's CPU path the replies have to be equal, except with a checkpoint that rounds its
  activations to 8 bits, such as Google's `...-qat-mobile-transformers`. There the smallest difference can move an
  activation by a whole step, so a drafted and a plain greedy reply may differ where two tokens are practically tied.
- A Gemma 4 checkpoint with vision and audio towers (`model_type` `gemma4`: E2B, E4B) loads as its language model
  alone (`Gemma4ForCausalLM`), and its memory estimate (S1.14) leaves the towers out: 0.95 GB in bf16, with what
  joins them to the language model. A pull still downloads them, as the checkpoint is one file. So does Google's
  own quantised checkpoint (`quant_method` `gemma`, `...-qat-mobile-transformers`; its towers take 349 MB for E4B, #332), with its
  settings by the names of the language model. `gemma4_unified` models and checkpoints quantised another way load whole.
- That checkpoint runs from its packed integers on torchnative (`torchnative.quant.hf`, torchnative#596), without a setting.
  PyTorch, and a torchnative without that module, run transformers' own layers, which unpack each weight in every forward.
- A model with sliding-window layers (Gemma 4) keeps in its session cache only the last tokens of those
  layers. Once the window is full, tokens cannot be taken back: a turn whose prompt does not go on exactly where the
  cache ends reads the whole prompt again (`kv_cache.can_rewind`). Before, such a turn failed.
- With a session cache (S1.4) only the target's cache is kept, cropped to the accepted tokens. The
  drafter reads the prompt again on every turn. transformers 5.23 passes the whole prompt in the first
  drafted forward even when the cache holds part of it; the engine trims that input. A DFlash drafter needs the
  target's hidden states, which the session cache does not keep, so in a later turn it sees only the tokens that
  are new in that turn. Its drafts can be worse there; the target still picks every token.
- `Engine.memory_bytes` includes the drafter's weights.

Not implemented yet: stopping in the middle of a reply that loses by drafting, measurements on torchnative, and
measurements on a GPU.

Measured once with the real checkpoints for `Qwen/Qwen3-4B` (#309, 2026-12-26; M1, PyTorch, CPU, bf16, seven
replies of 48 tokens): 3.0 tokens per target pass with the DFlash drafter, 3.4 with `Qwen/Qwen3-0.6B`, and no
overall gain in speed with either on that CPU (4.4 tok/s without a drafter, 1.7 and 4.4 with them).

Gemma 4's drafter has run with tiny random models only, on PyTorch; its speed and acceptance are not measured.

Tests: `api/tests/test_speculative.py`, `api/tests/test_dflash.py`, `api/tests/test_gemma4_assistant.py`, `api/tests/test_speculation_settings.py`,
`api/tests/test_hand_over.py`.

---

### S1.19 Anthropic-compatible API: `partial` · G5

`POST /v1/messages` (#358, `api/src/main/messages_api.py`) lets Claude Code and other clients of Anthropic's
Messages API use a local model. The subset is the one Ollama has served since 0.14.0. It is serving only
(S1.6): the client's system prompt, tools and history reach the chat template as they are, no tool runs here,
and the built-in harness is not involved.

    ANTHROPIC_BASE_URL=http://127.0.0.1:23100 ANTHROPIC_AUTH_TOKEN=<key, or any word> claude --model qwen3

- **Request.** `model`, `max_tokens` (needed), `messages`, `system` (string or text blocks), `tools`, `thinking`,
  `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream`, and Ollama's `keep_alive`. Fields the model has no use
  for (`metadata`, `cache_control`, `output_config`, `context_management`) are accepted and have no effect.
  - Text blocks beside each other are joined as they are. Blocks keep their order: a `tool_result` is a `tool`
    message, a `tool_use` a call of the assistant, `thinking` its `reasoning_content` for the template.
  - `thinking`: `disabled` switches it off, `enabled` and `adaptive` on; left out, the template's default holds
    (Qwen3 thinks). A thinking budget is not kept.
  - A tool with `defer_loading` stays out of the prompt until the talk has a `tool_reference` to it or a call of it.
    The reference then stands for the tool's definition.
- **Refused with 400 and the reason**, never left out in silence: images, documents and other blocks a text model
  cannot read, `redacted_thinking`, tools that run on Anthropic's servers, and a `tool_choice` other than `auto`
  and `none`, since nothing here can force a call.
- **Reply.** `text`, `thinking` (with an empty `signature`) and `tool_use` blocks. `stop_reason` is `tool_use`,
  `max_tokens`, `model_context_window_exceeded` when the context ended the answer before `max_tokens`,
  `stop_sequence`, or `end_turn`. A stream sends `message_start`, `content_block_start`, `content_block_delta`,
  `content_block_stop`, `message_delta` and `message_stop`; a call comes whole, in one delta. While nothing else can
  be sent, for example because a long prompt is read, a `ping` goes out every 10 seconds.
- **Errors** have Anthropic's shape, `{"type": "error", "error": {"type", "message"}, "request_id"}`. A prompt that is too
  long is a 400 with `prompt is too long: <n> tokens > <m> maximum`, by which Claude Code shortens its history. A
  server that is busy is a 503 `overloaded_error`, which clients repeat. A model that is not here and cannot be
  downloaded is a 404 with the reason, unlike the 503 of S1.10: Claude Code repeats a 503 for minutes without showing it. After a stream has started an error is an `error` event.
- **Count.** `POST /v1/messages/count_tokens` takes the same request without `max_tokens` and answers `{"input_tokens": n}`, the
  number a reply to it reports: the prompt goes through the same template and nothing is generated. What the other route
  refuses is refused here too. The model is loaded for it, but never downloaded: one that is not here is a 404.
- The API key may come in `x-api-key` as well as in `Authorization: Bearer`, on every route (S1.1).
- **Forms of a call** (`api/src/main/tool_calls.py`, for all three public APIs). Between `<tool_call>` and `</tool_call>` a
  model writes JSON (Qwen3), tags (`<function=…><parameter=…>`, Qwen3-Coder and Qwen3.5) or Gemma 4's own form
  (`call:NAME{key:<|"|>text<|"|>}`). The text says which; for tags the tool's schema says which values are not text. A
  block that is none of them is returned as text.
- **Gemma 4's marks** (`api/src/main/reply_marks.py`). It marks thoughts and calls with special tokens, which decoding
  drops. The engine gives them out as `<think>` and `<tool_call>`, so that the app and every API read one form. After a
  tool's result its prompt opens the thought itself; the reply then starts with `<think>`.
- **A reply that fails** (error 500, or an error in the stream) leaves its cause in the server's log on every route, with the
  place in the code and without the prompt.
- **A shorter prompt for Claude Code.** Most of its prompt are its tools. With `--tools "Bash,Read,Edit,Write"` Gemma 4 E4B
  has 6,306 tokens to read instead of 11,692. That it also takes about half the time is an estimate, not measured.
- **Prefix reuse with Claude Code.** Its first system block can carry a line `x-anthropic-billing-header`. If that line
  differs between requests, the prompts have no common beginning, and each is read whole (S1.12). Serving does not
  remove it; `CLAUDE_CODE_ATTRIBUTION_HEADER=0` in the client's environment does.

Not yet: images, `tool_choice` `any` and `tool`, and message batches.

Checked by hand with Claude Code 2.1.357 (its own system prompt and 12 tools, 12,160 tokens). With a scripted engine
behind the real server it ran two tool calls, one in each form, and sent the results back. The connection works, but Qwen3-0.6B is too small for
Claude Code: of 16 plain requests, thinking on and off, 8 called the right tool with the arguments it needs, and one wrote a
call that is not valid JSON, which came back as text. That was so in `q8_0` (wheel of torchnative 0.1.0b13, Mac mini M1) and in
`bfloat16` (a build before it). Asked by Claude Code itself to run one command, it called a tool that does not exist. In
`q8_0` the first of the 16 took 64 s to its first output, later ones 27 to 41 s.

Gemma 4 E4B (`google/gemma-4-E4B-it-qat-mobile-transformers`) can do small work there, slowly. Checked on 2027-01-02 on the same Mac,
one try each. Asked to run a command, it ran it and explained the failure rightly (314 s). Given a file of two functions with a
bug in each and a failing test, it read both files, repaired both bugs, left the test alone and showed that it passes (11 requests,
535 s; about 3 minutes to the first step, then 13 to 67 s a step). It then tried a `git commit` that nobody had asked for, first with a
tool that does not exist; Claude Code refused it. The server took at most 5.3 GB.

Tests: `api/tests/test_gemma4_calls.py`, `api/tests/test_messages_api.py` (a scripted engine).

## 2. Client (`app/`)

### S2.1 Targets: `partial` · G1

| Target | Source set | Status |
|---|---|---|
| Android (min SDK 24) | `androidMain` | `implemented` |
| Desktop JVM (Jewel decorated window; Dmg, Msi, Deb installers) | `desktopMain` | `implemented` |
| Web (Kotlin/Wasm) | `wasmJsMain` | `implemented` |
| iOS (static framework `Gemstone` for arm64 and simulator arm64) | `iosMain` | `partial` |

The Compose Multiplatform plugin is `org.thisisthepy.compose:1.11.1-ext.3` (together with
`org.thisisthepy.kotlin.native.desktop:1.11.1-ext.3`), and the Compose and JetBrains AndroidX
libraries resolve from `org.thisisthepy.compose.*:1.11.1-ext.6` (#215; ext.5 since #41 for the fork's IME fix, ext.6 since #265, team leader decision 2026-11-25). The desktop window module (`compose.desktop.currentOs`, which the plugin names at ext.2) is resolved at that same version. Modules not published by
the fork on Maven Central stay on their upstream coordinates (`org.jetbrains.compose.material:material-icons-extended:1.7.3`,
`org.jetbrains.compose.components:components-resources:1.11.1` and
`org.jetbrains.compose.components:components-ui-tooling-preview:1.11.1`), with their transitive
`org.jetbrains.compose.*` dependencies excluded so only one Compose copy enters the classpath. The
desktop UI test library (`org.thisisthepy.compose.ui:ui-test-junit4`) is pinned to the version the
desktop resolves (`compose-ui-resolved` in `gradle/libs.versions.toml`), because a mismatch fails
every UI test with a `NoSuchFieldError`.

iOS: the Xcode project builds for the simulator (`xcodebuild -sdk iphonesimulator`, checked on
2026-10-04, #165). Its build phase runs `./gradlew :app:embedAndSignAppleFrameworkForXcode` from the
repository root; `cioMain` (the Ktor CIO code shared by Android, desktop and iOS) is a group of the
Kotlin hierarchy template, because explicit `dependsOn()` calls had switched the template off and
left `iosMain` out of every iOS compilation; the app's module name is `iosApp` so that
`import Gemstone` resolves to the Kotlin framework. Not yet run on a simulator or a device.

Code: `app/build.gradle.kts`, `app/src/iosMain/swift/iosApp.xcodeproj/project.pbxproj`. Test: none.

### S2.2 Server address: `implemented` · G5

- Android, iOS and desktop default to `127.0.0.1:23100`, overridable through
  `GEMSTONE_SERVER_HOST` and `GEMSTONE_SERVER_PORT` (JVM system property or environment variable).
- `ServerAddress` parses the host: `host`, `host:port`, `[ipv6]:port` or a full `http(s)://host[:port]`
  URL (path, query and fragment ignored). The port may be written with or without a leading colon
  (`23100`, `:23100`) and an explicit port wins over one in the host. A bare host without a port
  uses 23100; a URL without a port uses the scheme's (80 or 443). `http`/`ws` and `https`/`wss`
  follow the scheme, so an `https` address chats over `wss`. A malformed address is an
  `IllegalArgumentException`.
- `GEMSTONE_API_KEY` (same sources), when set, is sent as `Authorization: Bearer <key>` on every
  HTTP and WebSocket request. A browser cannot set headers on a WebSocket, so the web client sends
  no key. The server side is S1.1.
- Desktop command line: `--server/-s <address>` (anything above), `--host/-h`, `--port/-p`, `--help`.
- Web uses the protocol, host and port of the page (`window.location.origin`; default ports 80/443
  when it omits them), so the web client must be served by the API (S1.9).
- The settings dialog (S2.7) sets the address and the key on Android, iOS and desktop, and keeps
  them; a value set at launch wins for that run. A server on the same machine as an Android
  emulator or a USB device is also reached with `adb reverse tcp:23100 tcp:23100`. Serving a LAN
  means `GEMSTONE_HOST=0.0.0.0` plus `GEMSTONE_API_KEY` on the server.
- Code: `app/src/commonMain/.../network/ServerAddress.kt`, `app/src/cioMain/.../HttpClientFactory.cio.kt`,
  `app/src/wasmJsMain/.../HttpClientFactory.js.kt`, `app/src/desktopMain/kotlin/gemstone/Main.desktop.kt`.
  Test: `app/src/commonTest/.../network/ServerAddressTest.kt`.

### S2.3 Chat screen: `implemented` · G4, G6

- Sends the prompt over the WebSocket protocol of S1.4 and renders the reply as it streams, with
  incremental Markdown (#204): headings (`#`–`######`), unordered (`-`, `*`, `+`) and ordered (`1.`)
  lists, links (`[label](url)` with a clickable `LinkAnnotation.Url`), inline styles (`**bold**`,
  `*italic*`, `` `code` ``), fenced code blocks (`` ``` ``) and pipe tables (`| col |`). A streamed
  reply that ends mid-construct (an unclosed inline marker, link, code fence or table row) renders
  its text without errors. Test: `app/src/commonTest/.../ui/compose/screen/chat/MarkdownParserTest.kt`.
- Shows the model's reasoning as a collapsible block with elapsed seconds.
- Nothing is lost when a part of a reply, the end of the connection and the user's typing come at the
  same moment: each changes the state of the screen in one step (#390). Before, a finished reply could
  disappear and the chat waited for ever. Test: `InAppChatTest` (typing during a reply, many short replies).
- The text of a prompt, a reply and the reasoning can be selected and copied (#202): with the mouse
  on desktop and web, with a long press on Android and iOS. Styled Markdown copies as its text,
  without the markers. A message bubble is therefore a plain surface, not a button: a press on it
  starts a selection. Test: `app/src/desktopTest/.../ui/MessageSelectionTest.kt` (drag across a
  prompt, a reply and a styled reply, then copy).
- Shows each tool call as a chip labelled `<function>(): <call id>`, and appends the server's
  `history` record to the local chat history so the next prompt carries the tool results.
- Defect found by reading: a chip's completion flag is created as `false` and never set to
  `true`: the `result` record has the same key as the `call` record and is ignored.
- Code: `app/src/commonMain/kotlin/gemstone/framework/network/websocket/ChatWebSocketClient.kt`,
  `.../ui/viewmodel/ChatViewModel.kt`, `.../ui/compose/screen/chat/ChatScreen.kt`.
  Test: `app/src/commonTest/.../network/ChatCloseEventTest.kt` (close code to event),
  `app/src/commonTest/.../ui/viewmodel/ChatFailureTest.kt` (failed turn, retry, dismiss). The
  error banner itself has no UI test.
- A server close with a code other than 1000 (or none) is an error, not a finished reply (S1.4:
  1008, 1011, 1013; #114). An empty reply is an error too.
- A failed turn (#39): the server cannot be reached, the prompt cannot be sent, the server closes
  with an error, or the reply is empty. The chat screen then shows the error above the input with
  two actions. **Retry** sends the same prompt again. **Dismiss** hides the error and puts the
  prompt back in the input (unless something new was typed), so it is never lost. The failed
  turn leaves nothing behind: its bubble, any partial reply and every chat-history record it
  added (the prompt, tool records) are removed, so the next request carries no unanswered
  prompt. An error after a turn has completed removes nothing.
- There is no "disconnected" notice. The client opens one WebSocket per prompt and closes it
  after the reply, so being disconnected between prompts is normal; an unreachable server shows
  up as the next prompt's failed turn.
- A tool-call record the client cannot parse is skipped with a warning; it does not fail the turn,
  because the reply itself continues.
- Text input (#41). Typing after moving the cursor with the arrow keys inserts at the new cursor,
  also when the screen recomposes before the typed text flows back through the view model's state.
  Test: `app/src/desktopTest/.../ui/ChatInputCursorTest.kt` (desktop, Compose UI test). The Korean
  IME defects reported in 2025-08, on Compose Multiplatform 1.8.1, are upstream and fixed upstream
  in 1.9.0-beta02: on the desktop, characters duplicated or inserted at the old cursor when the
  cursor moved during composition ([CMP-8200](https://youtrack.jetbrains.com/issue/CMP-8200)); on
  the web, the character before the caret was removed when IME input began
  ([CMP-8607](https://youtrack.jetbrains.com/issue/CMP-8607); also
  [CMP-8751](https://youtrack.jetbrains.com/issue/CMP-8751)). Gemstone resolves the fork's
  1.11.1-ext.6 on every target (S2.1). Still open upstream: IME input on Firefox with Wasm
  ([CMP-8872](https://youtrack.jetbrains.com/issue/CMP-8872)). On the web in Chromium,
  `tools/web_ime_check.py` drives a Korean composition through Chrome DevTools' IME input (with the
  `Process` key a real IME sends) and reads the field back: `abc` + 한글 gives `abc한글`, and after
  two Left arrows 다 lands at the caret (`abc다한글`). It runs by hand, not in CI (team leader,
  2026-12-11); on a Compose 1.8.1 bundle it fails (`ab글`, CMP-8607), on the ext.6 bundle of test.yml
  run 48651201501 it passes. Firefox, Safari and a real OS IME on the desktop and the web are checked
  by hand only.

### S2.4 Layout and navigation: `implemented` · G1

In landscape the sidebar sits next to the chat; in portrait the sidebar is a start screen that
navigates to the chat, with a swipe-back gesture to return: a drag that starts within 150 dp of the left
edge and ends past 40 % of the width pops back to the sidebar (`SwipeBackNavHost`, the owner's code of
73f3670; wired into MainScreen by #263, leader decision 2026-11-25), and a shorter drag or one that starts
away from the edge does not. A tap and Android's system back keep MainScreen's slide transitions. Code:
`.../screen/chat/MainScreen.kt`, `.../navigation/AppNavigation.kt`. Test:
`app/src/desktopTest/kotlin/gemstone/framework/ui/LayoutTest.kt` (landscape shows the sidebar beside the
chat; portrait starts on the sidebar, with no chat input, "New Chat" navigates to the chat, and the swipe
cases above).

### S2.5 Model selection: `implemented` · G5

The sidebar lists the models the server offers and selecting one opens a new server session for
it, using the server id (`/api/models/{id}/sessions/`, lowercase, e.g. `qwen3`). The list is read
from `GET /api/models` (`{id: {model_name, model_description}}`) when the sidebar appears; the
sidebar shows `model_name`. The server's `default` alias is hidden from the list; it only picks the
default model (the entry with the same `model_name`, else the first), which the "All" entry uses.
If the server is unreachable the list is empty, "All" still works (it sends the `default` alias)
and a "Server unreachable - retry" button re-fetches the list (`AIModelViewModel.refreshAIModels`).
Code: `.../network/ModelCatalog.kt` (pure parsing), `.../network/http/ModelsApi.kt`,
`.../ui/viewmodel/AIModelViewModel.kt`, `.../screen/chat/SideScreen.kt`. A chat after a model
selection gets its reply: the chat view model collects the client's events from its first use, not
from the first prompt sent without a session (#233).

**Helper model (#307).** When the selected model has a drafter (S1.18) and the engine's `speculation` is `on` or
`auto`, the sidebar shows one row for it: a button with the size of the download, then the progress of the download, then
a line that it is ready, with a button to remove it. Removing asks first and names the model, because it can also be
one to chat with. The sizes and names come from the model list. With the server's `speculation` `off`
(its default) there is no row: the server would not use the drafter. The in-app engine is configured with `auto`
(S3.1). A download goes on when another model is selected. Cancelling it, with the button next to the
progress, stops it and removes the files it had. Closing the connection of a `POST /api/pull` stops that download too (with Xet only when no
other download runs in the process, because Xet can end all of them or none); the
files that were complete stay for a later pull, and the one that was not starts anew.

**Downloading a chat model (#328).** The button next to the title "Models" shows a field for a model name (a Hugging Face
id or a catalogue name). Checking it shows the size of the download and the free space where the models are stored; only
then a button downloads it. A model that does not fit gets a text with both numbers and no button, and one that is there is
said to be. Progress and cancelling work as for the helper model. Above, the models the
app proposes (`registry.OFFERS`; `GET /api/offers`, `inapp.offers()`), today Gemma 4 E4B in Google's checkpoint for mobile
devices: a button with the size of the download and the memory it needs, which only fills in and checks the name, and
under it what the model is good for (`model_description`, there "recommended for Korean"). Where the
device that would run it has less memory there is a text instead. It is never the default, no first use downloads it, and it goes
from the list when it is there. On phones too its drafter is offered below it, as the helper model (S1.18). Below, each downloaded model has a button to
remove it, which asks first; a derived model is not listed there. An update of a downloaded model is not offered: remove
it and download it again. Code: `ModelManagement.kt`, `DownloadPlan` in `ModelCatalog.kt`. Test: `ModelManagementTest`.

Code: `AssistantStatus` and `PullProgress` in `ModelCatalog.kt`, `AIModelViewModel`, `SideScreen.kt`. Tests:
`AssistantStatusTest` (commonTest), `InAppPullTest`, `ModelsApiTest` (desktopTest).

Test: `ModelCatalogTest` (commonTest); `ChatReplyListenerTest` (desktopTest: the events are
collected before any prompt); the `native-desktop` CI job (select a model, send, reply saved).

### S2.6 Chat list and history: `implemented` · G4

Chats are kept on the client (#43). The server keeps none: each prompt carries the chat's history
(S1.4).

- A chat is saved after each completed reply. A failed turn (S2.3) saves nothing. Its title is the
  first line of its first prompt, cut to 40 characters.
- The sidebar's "Recent Chats" lists the saved chats, most recently updated first. Selecting one
  shows its turns and continues it: the next prompt carries its saved history. "New Chat" starts
  an empty chat, which is saved once its first reply completes.
- The search button next to "Recent Chats" opens a search field (#203). The list then shows only
  the chats whose title, prompts or replies contain the query, ignoring case, in the same order.
  A blank query shows every chat; closing the field clears it.
- **Where.** One file, `chats.json`, in storage that belongs to the user and the app:
  - Android: the app's private files directory (`Context.filesDir`).
  - iOS: the app's Application Support directory.
  - Desktop: `~/Library/Application Support/Gemstone` on macOS, `%APPDATA%\Gemstone` on Windows,
    `$XDG_DATA_HOME/gemstone` (default `~/.local/share/gemstone`) on Linux. On macOS and Linux the
    file is readable and writable by its owner only.
  - Web: the browser's `localStorage` for the server's origin, key `gemstone.chats`.
- **Not encrypted.** Chats are stored as plain JSON. They are protected only by the platform: the
  app sandbox on Android and iOS, the user's account and the file's owner-only permissions on the
  desktop, the browser profile on the web. Anyone who can read that storage can read the chats.
  (The API key is encrypted, S2.7; chats are not.)
- **Deleting.** Each chat in the sidebar has a delete button, and the settings dialog (S2.7) has
  "Delete all chats". Both ask for confirmation and remove the data from the file at once.
  Removing the app's data (or the file) deletes everything.
- **Versioned format.** The file is `{"version": 1, "chats": [...]}`. A chat holds its `id`,
  `title`, `createdAt` and `updatedAt` (epoch milliseconds), its displayed turns and its history
  records (S1.4 messages).
  - A file with a newer version is left untouched. Saving is disabled for that run, so an older
    app never overwrites a newer format.
  - A file that cannot be read is renamed to `chats.unreadable.json` (on the web, copied to the
    key `gemstone.chats.unreadable`), so nothing is lost, and the list starts empty.
  - Unknown fields are ignored, so a later version can add fields without a migration.
- Code: `app/src/commonMain/.../storage/ChatArchive.kt` and the platform files
  (`.../storage/ChatFile.*.kt`), `.../ui/viewmodel/ChatViewModel.kt`,
  `.../ui/compose/screen/chat/SideScreen.kt`. Test: `app/src/commonTest/.../storage/ChatArchiveTest.kt`
  (saving, loading, ordering, titles, deleting, the version rules) with an in-memory file;
  `app/src/commonTest/.../storage/ChatSearchTest.kt` (the search filter);
  `app/src/desktopTest/.../storage/DiskChatFileTest.kt` (the desktop file: replacing it in one
  step, owner-only permissions, keeping an unreadable file aside). The Android, iOS and web files
  and the sidebar have no automated test.

### S2.7 Settings: `implemented` · G1 (assumed), G5

The server address and the API key can be set in the app (#166).

- The user button in the sidebar opens the settings dialog. It has two fields, the server address
  (any form `ServerAddress` accepts, S2.2) and the API key (masked), and Save and Cancel.
- Save validates the address first. A malformed address shows the parser's message and saves
  nothing. An empty address means the default (`127.0.0.1:23100`); an empty key means no key.
- A value set at launch wins for that run: `GEMSTONE_SERVER_HOST` / `GEMSTONE_SERVER_PORT` and the
  desktop `--server`, `--host`, `--port` for the address, `GEMSTONE_API_KEY` for the key. The dialog
  shows such a field read-only, marked "set at launch". Otherwise the saved value applies, and
  without one the default.
- A saved change applies at once: the next request uses the new address and key, the chat session
  of the old server is dropped, and the model list is reloaded.
- **The API key is never stored in plain text.** It is kept in the platform's secure storage:
  - Android: encrypted with AES-GCM under a non-exportable Android Keystore key; only the
    ciphertext is written to the app's preferences.
  - iOS: the Keychain (a generic password, readable after first unlock, on this device only).
  - Desktop macOS: the login Keychain.
  - Desktop Windows: DPAPI for the current user; only the ciphertext is written to the
    preferences.
  - Desktop Linux: the Secret Service through `secret-tool` (libsecret). Without `secret-tool` the
    key is kept for this run only, and the dialog says so.
  The address is not a secret and is kept in the platform's preferences (Android
  `SharedPreferences`, iOS `NSUserDefaults`, desktop `java.util.prefs`).
- Web: the address is the page's origin (S2.2) and is shown read-only. There is no key field,
  because the web client sends no key (S2.2).
- Theme (#205): mode (System by default, following the platform's light or dark setting; Light;
  Dark) and color set (`Black` by default, `Blue`, `Orange`), applied at once and kept in the
  platform's preferences (`theme_mode` and `theme_color_set`; on the web, `localStorage` keys
  `gemstone.theme_mode` and `gemstone.theme_color_set`). An unknown stored mode means System; an
  unknown stored color set means `Black`. Every `(ColorSet, isDark)` pair has its own light or dark
  palette (`theme/Color.kt`). Test: `app/src/commonTest/.../ui/compose/theme/ThemeSettingsTest.kt`.
- Code: `app/src/commonMain/.../network/ServerSettings.kt` and the platform stores
  (`.../network/settings/`), `.../ui/compose/screen/settings/SettingsScreen.kt`,
  `.../ui/viewmodel/SettingsViewModel.kt`.
  Test: `app/src/commonTest/.../network/ServerSettingsTest.kt` (precedence, validation, saving, no
  plain-text key in the preferences) with in-memory stores. The platform secure stores have no
  automated test: CI runs on Linux without a Secret Service, and the Android, iOS, macOS and
  Windows stores need their platform.
- A server that can keep the instructions of prompts on its disk (S1.12) shows a switch for that, and how much there is with a button that
  deletes it. Both apply at once. Not with the engine in the app, nor with a server that is open to the network.
  Test: `app/src/desktopTest/.../network/ModelsApiTest.kt` (the requests).
- The user name shown in the sidebar is still hard-coded in `SettingsViewModel.kt`.

### S2.8 Clean Architecture layers: `planned` · G9

`domain/entity/*` and `domain/usecase/chat/*` exist as empty declarations. All behaviour currently
lives in `framework/` (view models and the network client). The README's detailed tree describes
the target, not the current code.

### S2.9 Localisation: `partial` · G1 (assumed)

Android declares `en` and `ko` locales, but only English strings exist. The reasoning status line
above a reply ("Thinking for 3 s...", "Thought for 3 s", "Waiting for the reply...") was hard-coded in
Korean and is now an English string resource like the rest (#261). "Waiting for the reply..." shows only while
the reply streams; a finished reply that never reasoned has no status line, one that did shows "Thought for N s"
(#288; leader, 2026-12-04). Which languages are in scope is
"Outside intent" question 4. Test: `app/src/desktopTest/kotlin/gemstone/framework/ui/ReasoningStatusTest.kt`.

### S2.10 Notifications: `implemented` · G4, G5

The bell button in the sidebar opens the in-app notifications dialog (#206). It lists recent events
from this run, newest first:

- A completed chat reply whose generation or reasoning took at least 10 seconds (`longReplyThresholdSeconds`).
- A model download (`POST /api/pull`) that completed or failed.

Opening the dialog marks all entries read; **Clear all** empties the list.
Code: `app/src/commonMain/.../ui/viewmodel/NotificationViewModel.kt`,
`.../ui/compose/screen/settings/SettingsScreen.kt`, `.../ui/compose/screen/chat/SideScreen.kt`,
`.../ui/compose/screen/chat/MainScreen.kt`.
Test: `app/src/commonTest/.../ui/viewmodel/NotificationViewModelTest.kt`.

## 3. Planned capabilities

### S3.1 On-device inference through Python Multiplatform: `partial` · G2, G3

The client embeds the Python model code via Python Multiplatform and runs without the server.
The engine is the torchnative-based system of S1.11. In the release scope (owner, 2026-11-21). Tracked in #42.

- **The transport seam (implemented).** The chat screen talks to a `ChatTransport`
  (`app/src/commonMain/kotlin/gemstone/framework/network/ChatTransport.kt`): `ChatWebSocketClient`
  (the server, S1.4) or `InAppChatTransport`, which runs an `InAppEngine` in the app. The active
  transport is `ChatTransports.active`; the chat, the model selection and the settings dialog follow
  it when it changes. An `InAppEngine` lists the models stored on the device and streams a reply in
  the server's WebSocket protocol (text chunks, `<think>`, `</think>`, `<tool_call>...</tool_call>`,
  `<EOS>`), which `ChatStreamDecoder` turns into the same chat events for both transports.
- **Choosing the transport (implemented; agent proposal, not confirmed).** The saved server address (S2.7)
  picks it through one function, `ChatTransports.selectFor(addressText)`, at launch and whenever the
  settings dialog saves a change. An empty address picks the in-app transport when the platform provides
  one (`ChatTransports.inAppFactory`, set by Android once the interpreter is up); an in-app transport
  already active is kept. A non-empty address, or a platform without one, picks the server transport
  (`ChatTransports.server`). The session of the transport left behind is dropped and the model list is
  reloaded. Test: `app/src/desktopTest/kotlin/gemstone/framework/network/TransportSelectionTest.kt`.
- **The Python entry point (implemented).** `api/src/main/inapp.py` is what the client's `InAppEngine`
  calls through Python Multiplatform. `models()` lists the models stored on the device: the local store's
  models and the derived models of them, never a catalogue name whose weights are not there.
  `chat(model_id, history, message)` yields the WebSocket stream's frames (S1.4), ending with `<EOS>`,
  through the same registry and lease as the server; the lease is released however the stream ends. A
  model that is not on the device raises `LookupError`: nothing is downloaded.
- **The model is loaded before the first message (implemented; leader decision 2026-12-27).** On the in-app transport
  the app calls `inapp.prepare(model_id)` for the selected model, or the default one, once the model list is there and
  whenever another model is selected. So the load and the reading of the kept graphs (S1.11) run while the user types.
  Its limits:
  - Only a model whose files are all on the device; nothing is downloaded.
  - Only on a device with the memory the model's offer asks for (S2.5) and with as much memory available as its weights
    take. Elsewhere the first message loads it.
  - A message goes first: while one is answered or a model loads, `prepare` does nothing. A message for the model being
    loaded waits for that load; one for another model waits for it to end too, because a load cannot be stopped.
  - `inapp.release_memory()` unloads it, unless it is answering, when Android reports low memory, and when the app has
    been off the screen for 30 seconds. On return it is loaded again; after low memory only with the next message.

  Otherwise it stays loaded as long as after a message (S1.14). Tests: `api/tests/test_inapp.py`,
  `app/src/desktopTest/kotlin/gemstone/framework/network/InAppChatTest.kt`.
- **The app starts Python with the first call (implemented on Android; agent proposal, not confirmed).** The in-app
  transport is active from the first frame on, and a message sent before Python is up waits for it. A normal start
  downloads nothing. The device checks of #42 (`load_check`, `model_check`), which download and load a model of
  their own, run only in a debuggable build started with `--ez pythonCheck true`.
- **A conversation is a session (implemented).** `chat` goes on with the session (S1.3) of the message before it when the
  model and the first message of the history are the same. So the system prompt keeps its time, the KV cache and the
  tool results are used again (S1.4), a reply reads only what is new, and it runs on the compiled model (S1.11). Any
  other message starts a new session and closes the last: the app holds one conversation's KV cache at a time. The new
  one takes the KV cache of the last over, if the model is the same, and reads only what follows their common beginning.
- **Configuration (implemented; agent proposal, not confirmed).** #42 asks for options for model paths and
  resource limits. The app calls `inapp.configure(...)` once, before `models()` and `chat()`, with
  settings it owns instead of the server's environment variables:
  - `models_dir`: the app's own model directory, laid out like `HF_HOME` (repositories under
    `hub/`, derived models in `gemstone/aliases.json`). Listing and loading read only this directory.
    `None` keeps the default Hugging Face cache.
  - `max_memory` (bytes, or a size such as `"3GB"`; 0 = no budget) and `max_loaded` (default 1): the
    registry's residency limits (S1.14).
  - `threads`: torch's intra-op thread count for the process. `None` leaves torch's default. torchnative (0.1.0b12) has
    no `set_num_threads` and reads `RAYON_NUM_THREADS` and `CANDLE_NUM_THREADS` when its thread pools are first used,
    so `configure` sets these too, and there it has to come before the first computation. The Android app sets them
    before Python starts, to the number of cores faster than the slowest kind, four at most; a value already set wins.
  - `device` (`cpu` by default, or `cuda`, `cuda:<index>`, `mps`) and `quantization` (a weight format,
    S1.16, for every model, or `{Hugging Face id: format}` for the models that need one): the engine options
    (S1.17). `PythonInAppEngine(quantization = ...)` passes such a map; the app's is empty.
    Without a format from the app, a catalogue model on the CPU with torchnative takes its own `app_format`: `q8_0` for Qwen3-0.6B (leader,
    2026-12-27). `{id: None}` keeps the weights as they are. Every other model, and the server, loads weights as they are.
    On 42 questions (English, Korean, tool calls; greedy, no thinking) `q8_0` got the same 27 right as bfloat16, at about 27 tokens a
    second against 10 to 15 (Mac, 4 threads); `q4_0` got 20 at about 30.
  - `speculation` (S1.18): the app passes `auto`. A model class's own options still win, as on the server.

  A malformed value raises `ValueError` naming the setting, and nothing changes. A later `configure`
  replaces the earlier registry, and a model the earlier registry had loaded is unloaded.
- **Pulling a model onto the device (implemented; agent proposal, not confirmed).** The team leader approved
  downloading a model inside the app, into an HF_HOME in the app's own files (2026-12-03, relayed). `inapp.pull(model_id)`
  resolves the name through the registry and downloads the repository into the configured store (`models_dir`'s
  `hub/`) with the same `HFStore.download` that `POST /api/pull` uses, so the server and the app share one path;
  an unknown repository raises `LookupError`. `inapp.pull_steps(model_id)` does the same and yields the progress
  events of `POST /api/pull`; `InAppEngine.pull(modelId, onProgress): Result<Unit>` calls it, and
  `AIModelViewModel.downloadModel` on the in-app transport calls the engine instead of the server, notifies success
  or failure (S2.10) and reloads the device's model list, as the server path does. `inapp.pull_plan(model_id)` gives the answer of `GET /api/pull`. These are the in-app
  calls that use the network; `models()` and `chat()` still never download. `inapp.delete(model_id)` removes a model.
  On a phone, unless `speculation` is `off`, a model that drafts there (S1.18: E4B) is downloaded with its drafter, whose size
  `pull_plan` includes and whose files have its name before theirs in the events. If only the drafter fails, the model is
  there and answers without it. Deleting the model deletes the drafter too, unless another model on the device has it. Tests: `api/tests/test_inapp.py`
  (a fake store, no network), `app/src/desktopTest/kotlin/gemstone/framework/network/InAppPullTest.kt`.
- **Not yet:** an `InAppEngine` that runs `api/src/main/engine.py` through Python Multiplatform, the
  Python packages in the app, and model storage on the device. Means (owner, 2026-11-22: "배포된
  아티팩트로 (추천)"): python-multiplatform and toolchain's Gradle plugin as published artifacts, desktop
  first, wired when their 1.0 releases are published.

Tests: `app/src/desktopTest/kotlin/gemstone/framework/network/InAppChatTest.kt`, `api/tests/test_inapp.py`,
`api/tests/test_inapp_config.py` (its `real_model` test runs the real engine through `configure` and `chat` on
the test model, downloads off). Developer guide: `docs/serving/in-app.md`.

### S3.2 Offline operation: `partial` · G3

With the in-app transport active, a chat opens no network connection: the model list comes from the
in-app engine and the reply from its stream. Every request the app's HTTP client sends (HTTP or a
WebSocket upgrade) is counted (`NetworkActivity.requests`), so a test can assert that none was. In the
release scope (owner, 2026-11-21). Tracked in #190.

- **Implemented:** the client half, on a fake in-app engine: refreshing the model list, selecting a model
  and completing a chat send no request, and the same steps on the server transport do (the counter is
  shown to observe them).
- **Network off, model stored (agent proposal, not confirmed (#190)).** With the network disabled and the
  model already in local storage, a chat completes on the in-app engine. A test switch
  (`NetworkActivity.refuseConnections`) makes the app's HTTP client refuse every request it would send,
  HTTP or a WebSocket upgrade, after counting it. With it on, refreshing the model list, selecting the
  model and completing a chat on the in-app transport give the reply and count no request. Tests:
  `InAppChatTest.aChatWithTheNetworkRefusedCompletesInApp` (desktop) and
  `AndroidInAppChatTest.aChatWithTheNetworkRefusedCompletesInApp` (Android, Robolectric).
- **Tools without a connection (implemented; agent proposal, not confirmed).** A tool that needs the
  internet (weather, forecast, calendar events, holidays, exchange rate, web search, site search, webpage
  fetch) and could not connect (name resolution failed, connection refused, network unreachable, the
  connection attempt timed out) gives the model the tool result `Unavailable offline: <tool> needs the internet, and this
  device could not connect. ...` instead of the connection error; the chat continues. Any other failure
  stays the tool's own error, and local tools (`calculate`, `get_cache_data`) are untouched. Nothing is
  probed: the result is judged from the failed request alone. Whether these web tools are in scope at all
  is still the open question 1 of "Outside intent" below.
- **Android (implemented):** the same chat runs as an Android host test under Robolectric (leader, 2026-11-25,
  answering the #190 question "Robolectric host test, an emulator job, or faked storage": "go with the
  Robolectric host test"), on Android's own `SharedPreferences` and `AtomicFile`: no request is counted,
  the completed chat is written to `chats.json` in the app's files directory, and the server transport's
  request is counted. CI runs it in test.yml's `gradle` job (`:app:testDebugUnitTest`).
- **Not yet:** the same test on the real in-app engine (S3.1).

Tests: `app/src/desktopTest/kotlin/gemstone/framework/network/InAppChatTest.kt`,
`app/src/androidUnitTest/kotlin/gemstone/framework/network/AndroidInAppChatTest.kt`, `api/tests/test_tool_offline.py`.

### S3.3 Cross-platform sync: `planned` · G7

No code. The meaning of sync is an open question in `INTENT.md` § 5. Tracked in #167.

### S3.4 Native desktop executable (GraalVM native-image): `implemented` · G8

Built by `compose-multiplatform-extended` (decided 2026-10-02; in 1.0, owner 2026-11-21): the
`org.thisisthepy.compose` plugin's `nativeImage { }` block and `:app:packageNativeImage` task link AWT,
JAWT and Skia statically into one executable, `app/build/compose/native-image/main/gemstone.exe`, with
nothing beside it. Gemstone keeps only what is its own (#191): the reachability metadata derived from
its classes and classpath (`generateNativeSerializerConfig`, `generateNativeResourceConfig`), its
bundled metadata (`app/native-metadata/`) and `META-INF/native-image/`, the Windows icon and version
resource (`compileNativeResources`, version from `pyproject.toml`) and its DPI manifest
(`windowsManifest`), and `NativeRuntime.kt` (a no-op in the static image). The tracing agent is the
plugin's `:app:runNativeImageAgent`. See [`build/native-desktop.md`](build/native-desktop.md).

CI builds it on Windows x64 in the native-desktop job of test.yml (dispatched by hand per the
2026-11-14 CI policy, #239; added 2026-11-13 with the owner's approval): Liberica NIK 25 Full, the MSVC
tools, and skiko's static archive built by compose-multiplatform-core-extended's
`build-skiko-static-jvm.sh` at the tag of the Compose libraries, `v1.11.1-ext.6` (cached; `test_native_desktop.py` keeps the two equal). The job requires `packageNativeImage` to
succeed and its output directory to hold only `gemstone.exe`, whose version resource says the
`pyproject.toml` version and "Gemstone AI" and whose embedded manifest is Gemstone's (per-monitor DPI).
It then requires the executable to open its "Gemstone AI" window and still run 15 s later, and a
click on the chat input field to focus it: text typed before the click must change nothing, text
typed after it must appear in the input row and nowhere else (clicks and keys register since run
43309886148 on the previous build path). The executable must also chat with the server: the job
starts the server on SmolLM2-135M-Instruct (fetched into a cached `HF_HOME`, then served with
`HF_HUB_OFFLINE=1`), selects that model in the sidebar, sends the typed text and requires the reply to
be saved in `chats.json` within 300 s (S2.6; model download in CI approved by the leader 2026-11-13).
Its stderr may not show a missing-metadata error (`NoSuchFieldError`, `NoSuchMethodError`,
`NoClassDefFoundError`, `Missing...RegistrationError`; #235). The job is green on the plugin's build
since test.yml run 45003070062 (2026-11-22, #255); #191 is closed. macOS and Linux, which the plugin
also builds, are not in Gemstone's CI.

---

## Outside intent: needs a decision

These exist in code (or in the README) but no goal in `INTENT.md` clearly covers them.

1. **Tools that call third-party web services** (S1.6: SerpApi, Bing scraping, Open-Meteo,
   Nager.Date, exchangerate-api.com). They are useful, and G6 covers tool calling in general, but
   they send user queries to outside services, which sits uneasily with *privacy-first* (G2) and
   *full functionality without internet* (G3). Decide whether they are in scope, opt-in, or
   server-only.
2. **Remote model providers.** The README's project tree names `OpenAIClient.kt`,
   `AnthropicClient.kt` and `HuggingFaceClient.kt`. No such code exists and no goal mentions remote
   models. Either add the goal or drop them from the plan.
3. **Production routes served from `api/src/test/`** (S1.9). *Resolved (#83):* the web client and
   the Brython page now live in `api/src/main/webpack/` and `api/src/main/static/`; Python tests are
   in `api/tests/`.
4. **Settings and localisation** (S2.7, S2.9) have no goal of their own; they are filed under G1
   on the assumption that a client meant for every platform is also meant for every user. Confirm,
   and say which languages are in scope (Android declares `en` and `ko`).
