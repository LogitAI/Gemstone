English | [한국어](https://github.com/LogitAI/Gemstone/blob/main/docs/locale/README_ko.md)

<div align="center">

<img src="https://raw.githubusercontent.com/LogitAI/Gemstone/main/app/src/desktopMain/resources/simple_white.png" alt="Gemstone logo" width="120" height="120" />

# Gemstone

**One AI chat client for every platform, built to run open-weight models on your own machine.**

[![License: Apache-2.0](https://img.shields.io/github/license/LogitAI/Gemstone?color=c2185b)](https://github.com/LogitAI/Gemstone/blob/main/LICENSE.md)
[![Kotlin](https://img.shields.io/badge/Kotlin-2.3-7F52FF?logo=kotlin&logoColor=white)](https://github.com/LogitAI/Gemstone/blob/main/gradle/libs.versions.toml)
[![Compose Multiplatform](https://img.shields.io/badge/Compose_Multiplatform-1.11.1--ext.6-4285F4?logo=jetpackcompose&logoColor=white)](https://github.com/LogitAI/Gemstone/blob/main/gradle/libs.versions.toml)
[![Python](https://img.shields.io/badge/Python-3.13%20%7C%203.15t-3776AB?logo=python&logoColor=white)](https://github.com/LogitAI/Gemstone/blob/main/pyproject.toml)
[![Platforms](https://img.shields.io/badge/platforms-Android%20%7C%20iOS%20%7C%20Desktop%20%7C%20Web-5b6270)](#-status)

[Guide](https://logitai.github.io/Gemstone/) ·
[Getting started](https://logitai.github.io/Gemstone/getting-started.html) ·
[Quick start](#-quick-start) ·
[Status](#-status)

</div>

---

## 💎 Why Gemstone?

Gemstone runs open-weight models on your own machine and gives you one chat client for every device.
Your prompts go to a server you run yourself, not to a hosted service.

Today that is a Kotlin [Compose Multiplatform](https://www.jetbrains.com/compose-multiplatform/)
client for Android, iOS, desktop and the web, and a Python server on your machine. The server's
engine runs on the CPU; GPU support is planned ([#164](https://github.com/LogitAI/Gemstone/issues/164)). The next step moves the Python model code
into the app through [Python Multiplatform](https://github.com/thisisthepy/python-multiplatform), so a
chat needs no separate server (planned, [#42](https://github.com/LogitAI/Gemstone/issues/42)).

## ✨ Features

- 🧩 **One codebase, four targets**: Android, iOS, desktop (Windows, macOS, Linux) and web (Kotlin/Wasm) share the UI, view models and protocol.
- 🚀 **Streaming chat**: tokens arrive over a WebSocket as they are generated and render as Markdown on the fly.
- 🧠 **Visible reasoning**: the model's `<think>` block appears as a collapsible panel with elapsed time.
- 🔌 **Tool calling**: weather, public holidays, exchange rates, a calculator and web search, run server-side in parallel and fed back to the model.
- 📦 **Open-weight models on one engine**: Qwen 3 0.6B runs on a single transformers-based engine, on PyTorch or on [torchnative](https://github.com/thisisthepy/torchnative).
- 🔁 **A local Ollama replacement**: concurrent requests share one batch (continuous batching with a paged KV cache), and Ollama and OpenAI clients connect with a base URL. On torchnative, `GEMSTONE_QUANTIZATION=q4_k` loads 4-bit weights ([#67](https://github.com/LogitAI/Gemstone/issues/67)); `GEMSTONE_DEVICE=cuda` runs on an NVIDIA GPU ([#164](https://github.com/LogitAI/Gemstone/issues/164)).
- 🖥️ **Native desktop feel**: a JetBrains Jewel decorated window, with Dmg / Msi / Deb installers.

## 🚀 Quick start

You need Git, free-threaded Python 3.15t (uv installs it), [uv](https://docs.astral.sh/uv/) 0.13.0 or newer (older uv only offers 3.15 pre-releases) and JDK 21. The default model (Qwen 3
0.6B) runs on a CPU.

**1. Clone and install the server**

```bash
git clone https://github.com/LogitAI/Gemstone.git
cd Gemstone
uv sync --python 3.15t --extra torch   # or --extra torchnative (not both)
```

Both run on free-threaded CPython 3.15t. torch 2.15 ships 3.15t wheels for Linux, macOS arm64 and Windows;
torchnative (0.1.0b13 or newer) for Linux x86_64 / aarch64 and macOS arm64, so on Windows use `--extra torch`. `psutil`, `safetensors`, `tokenizers` and `hf-xet` have no free-threaded wheels
yet, so `uv sync` builds them from source and needs a C compiler and Rust ([#178](https://github.com/LogitAI/Gemstone/issues/178)). On macOS, set this for the
sync so the Rust extensions link against the interpreter at load time:

```bash
RUSTFLAGS='-C link-arg=-undefined -C link-arg=dynamic_lookup' uv sync --python 3.15t --extra torch   # or --extra torchnative
```

**2. Start the model server** (port `23100`; the model downloads on first use)

```bash
uv run --extra torch python -m api run server   # or: uv run --extra torchnative python -m api run server
```

Open <http://127.0.0.1:23100/> for the web client the server bundles.

The server listens on `127.0.0.1` only. To serve other machines, set `GEMSTONE_HOST` (like
`OLLAMA_HOST`) and an API key: `GEMSTONE_HOST=0.0.0.0:23100 GEMSTONE_API_KEY=<key> uv run --extra torch python -m api run server`.
Clients then send `Authorization: Bearer <key>`. `GEMSTONE_ORIGINS` allows more browser origins and
`--reload` (or `GEMSTONE_DEV=1`) turns on auto-reload for development.

**Point existing clients at Gemstone** (it listens on `23100`, not Ollama's `11434` or OpenAI's HTTPS host):

```bash
OLLAMA_HOST=http://127.0.0.1:23100 ollama run qwen3          # the ollama CLI and Ollama clients
OPENAI_BASE_URL=http://127.0.0.1:23100/v1 OPENAI_API_KEY=x python my_script.py   # OpenAI SDKs
ANTHROPIC_BASE_URL=http://127.0.0.1:23100 ANTHROPIC_AUTH_TOKEN=x claude --model qwen3   # Claude Code
```

`qwen3`, `qwen3:latest` and `qwen3:0.6b` are the built-in model (fetched on first use); any Hugging Face
model is pulled by its id, e.g. `ollama pull Org/Model`. Other Ollama library names (`llama3.2`) are not
available. When `GEMSTONE_API_KEY` is set on the server, send it as the key: `OPENAI_API_KEY=<key>` for
OpenAI SDKs, `ANTHROPIC_AUTH_TOKEN=<key>` for Claude Code, or an `Authorization: Bearer <key>` header for other clients (if your Ollama client cannot send
a header, use it on a loopback server without a key). `think: false` (Ollama) and `reasoning_effort: "none"`
(OpenAI) switch Qwen3's reasoning off.

Claude Code needs a larger model than `qwen3`: `--model google/gemma-4-E4B-it-qat-mobile-transformers` repaired a small
file with two bugs by itself, slowly (9 minutes on a Mac mini M1). Its first answer waits until the long prompt is read.
`claude --tools "Bash,Read,Edit,Write"` leaves the other tools out, and with them almost half of the prompt.

**3. Run a native client**

```bash
./gradlew :app:run           # desktop
./gradlew :app:installDebug  # Android
```

The server listens on `127.0.0.1` only. To serve other machines on your LAN, start it with
`GEMSTONE_HOST=0.0.0.0` and `GEMSTONE_API_KEY=<secret>`. In the Android, iOS and desktop apps, the
user button in the sidebar opens the settings, where you enter the address and the key; the key is
kept in the platform's secure storage, never in plain text. Desktop clients also take
`--server http://<host>:23100` (or `GEMSTONE_SERVER_HOST`). An Android emulator or USB device can
reach a server on the same computer with `adb reverse tcp:23100 tcp:23100`. See the [clients guide](https://logitai.github.io/Gemstone/guide-clients.html).

**Talk to the server from your own code**: three frames in, tokens out:

```python
import asyncio, json, urllib.request
import websockets  # already a Gemstone dependency

async def ask(prompt: str, host: str = "127.0.0.1:23100") -> None:
    req = urllib.request.Request(f"http://{host}/api/models/qwen3/sessions/", method="POST")
    session_id = json.load(urllib.request.urlopen(req))["session_id"]

    async with websockets.connect(f"ws://{host}/api/chat/streaming") as ws:
        await ws.send(json.dumps({"session_id": session_id}))  # 1. session
        await ws.send(json.dumps([]))                          # 2. history
        await ws.send(prompt)                                  # 3. prompt
        async for token in ws:
            if token == "<EOS>":
                break
            print(token, end="", flush=True)

asyncio.run(ask("What is the weather in Daejeon today?"))
```

This follows the same protocol as the browser client in
[`api/src/main/static/index.py`](https://github.com/LogitAI/Gemstone/blob/main/api/src/main/static/index.py).

## 🧩 Architecture

```mermaid
flowchart LR
    subgraph Client["app/: Compose Multiplatform"]
        UI["Chat UI<br/>commonMain"] --> VM["ChatViewModel"] --> WS["ChatWebSocketClient<br/>(Ktor)"]
    end
    subgraph Server["api/: Python 3.13+"]
        EP["FastAPI<br/>/api/chat/streaming"] --> M["Model<br/>Qwen 3"]
        M --> B["Engine<br/>transformers on PyTorch / torchnative"]
        M <--> T["Tools<br/>weather · search · …"]
    end
    WS -- "WebSocket :23100" --> EP
    Client -. "planned: Python Multiplatform,<br/>model runs in-app" .-> M
```

| Directory | What lives there |
|---|---|
| `app/src/commonMain` | UI, view models, network protocol: shared by every target |
| `app/src/{android,ios,desktop,wasmJs}Main` | One entry point per platform |
| `app/src/cioMain` | Ktor CIO engine shared by Android, iOS and desktop |
| `api/src/main/models` | Model definitions: prompts, sampling defaults |
| `api/src/main/engine.py` | The serving engine: one transformers-based engine for every model, on PyTorch or torchnative |
| `api/src/main/harness` | The harness of Gemstone's own chat: instructions, tools and the tool-calling loop |

## 📍 Status

Gemstone is an early, working prototype. Each row names its state and, when work remains, the issue
that tracks it. Python tests (a real model included) and the Kotlin network-layer tests run in CI.

| Area | State |
|---|---|
| Streaming chat, reasoning display, tool calling | ✅ Implemented |
| One transformers engine, continuous batching, paged KV cache (CPU) | ✅ Implemented on PyTorch and on torchnative (CPU, 0.1.0b13 or newer); mps not yet verified by a CI run |
| Several resident models, eviction, `keep_alive` | ✅ Implemented |
| OpenAI-compatible API (`/v1`, tool calls passed through) | 🟡 Partial: no `n` > 1, logprobs or embeddings |
| Ollama-compatible API (chat, generate, tags, show, pull, delete, ps, copy, create, embed) | 🟡 Partial: `push` returns 501; no Modelfile, template or blobs |
| Security defaults (loopback bind, origin checks, API key) | ✅ Implemented |
| Android, desktop and web clients | ✅ Implemented |
| Model list from the server | ✅ Implemented |
| Server address and API key in the app | ✅ Implemented: a settings dialog on Android, iOS and desktop; the key in the platform's secure storage ([#166](https://github.com/LogitAI/Gemstone/issues/166)) |
| iOS client | 🟡 Partial: builds for the simulator; not yet run on a simulator or a device |
| Chat history | ✅ Implemented: saved on the device as plain JSON (not encrypted), deletable per chat or all at once ([#43](https://github.com/LogitAI/Gemstone/issues/43)) |
| UI tests | ⏳ Planned |
| Native desktop executable (GraalVM, no JVM) | ⏳ Planned: a Windows x64 build path exists but has not been run |
| GPU (CUDA) inference | 🟡 Partial: `uv sync --python 3.15t --extra cuda`, `GEMSTONE_DEVICE=cuda`; not yet run on a GPU in CI ([#164](https://github.com/LogitAI/Gemstone/issues/164)) |
| 4-bit weights, GGUF | 🟡 Partial: `GEMSTONE_QUANTIZATION=q4_k` on torchnative; GGUF files not yet ([#67](https://github.com/LogitAI/Gemstone/issues/67)) |
| On-device inference via Python Multiplatform | ⏳ Planned ([#42](https://github.com/LogitAI/Gemstone/issues/42)) |
| Offline mode, cross-device sync | ⏳ Planned ([#42](https://github.com/LogitAI/Gemstone/issues/42), [#167](https://github.com/LogitAI/Gemstone/issues/167)) |

## 📖 Documentation

- **[Gemstone Guide](https://logitai.github.io/Gemstone/)**: getting started, concepts, task guides and FAQ, in English and 한국어. Source in [`docs/guide/`](https://github.com/LogitAI/Gemstone/blob/main/docs/guide).
- **[한국어 README](https://github.com/LogitAI/Gemstone/blob/main/docs/locale/README_ko.md)**

## 🌐 Ecosystem

Gemstone does not depend on these yet; it is the application the [thisisthepy](https://github.com/thisisthepy)
Python-on-every-platform stack is meant to carry:

| Project | Role |
|---|---|
| [python-multiplatform](https://github.com/thisisthepy/python-multiplatform) | CPython embedded in Kotlin Multiplatform: the path to on-device inference |
| [pythonx-compose](https://github.com/thisisthepy/pythonx-compose) | Python wrapper for Compose Multiplatform |
| [toolchain](https://github.com/thisisthepy/toolchain) | Gradle build plugin and tooling for Python Multiplatform |
| [torchnative](https://github.com/thisisthepy/torchnative) | The real PyTorch ecosystem, running on device |

## 🤝 Contributing

Issues and pull requests are welcome at [LogitAI/Gemstone](https://github.com/LogitAI/Gemstone/issues).
Gemstone is developed intent-first and test-first: read
[Contributing in the guide](https://logitai.github.io/Gemstone/faq.html#contributing) before you
open a pull request.

## 🙏 Acknowledgements

[JetBrains](https://www.jetbrains.com/) for Kotlin, Compose Multiplatform and Jewel ·
[PyTorch](https://pytorch.org/) ·
[Hugging Face](https://huggingface.co/) Transformers ·
the [Qwen](https://github.com/QwenLM) model team ·
[Open-Meteo](https://open-meteo.com/) and [Nager.Date](https://date.nager.at/) for free public APIs.

## 📄 License

[Apache-2.0](https://github.com/LogitAI/Gemstone/blob/main/LICENSE.md) © 2025 thisisthepy
