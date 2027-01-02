# Gemstone: Intent

This document states why Gemstone exists and what it is for. It is the boundary for
[`SPEC.md`](SPEC.md): the spec may describe only behaviour that serves an intent written here.

Sources, in order of authority:

1. The maintainer's own words in the project README (as of commit `2be0e37`) and `pyproject.toml`.
2. The maintainer's design note on the native desktop build
   ([`build/native-desktop.md`](build/native-desktop.md)).
3. What the code in `app/` and `api/` does.

Anything that comes from (3) alone, or from reading between the lines, is marked:

> Inferred: confirm with the maintainer.

---

## 1. One sentence

**Gemstone is an open-source AI chat system that runs the same client on every platform and is
meant to run the model on the user's own device.**

The README calls it a *"Universal AI Chat System with On-Device Intelligence"* and *"an open-source
multi-platform AI Chat System written with Kotlin Compose Multiplatform and Python."*

## 2. Goals

### G1: One client, every platform

The README lists Web, Android, iOS, Windows, Linux and macOS as supported platforms and names
Compose Multiplatform as the UI technology. The client is written once in Kotlin and shared across
all of them.

### G2: On-device, privacy-first inference

*"Privacy-first local AI processing with Python Multiplatform."* The README marks this as
*scheduled*: the client is to adopt [Python Multiplatform](https://github.com/thisisthepy/python-multiplatform)
so that the Python model code can run inside the app instead of on a separate server. Status:
`planned` (`SPEC.md` S3.1, #42).

### G3: Works offline

*"Full functionality without internet connection."* This follows from G2: once the model runs on
the device, chatting must not depend on a network.

### G4: Real-time, streaming conversation

*"WebSocket-based real-time messaging."* Tokens are shown as they are generated, including the
model's reasoning and its tool calls. In-app notifications report finished long replies and model
download completion or failure (#206).

### G5: A model-serving API in Python

Until G2 lands, and for machines that are stronger than the phone in your pocket, a Python server
loads open-weight models and serves them to the client.

Decided by the maintainer on 2026-10-02:

- **Gemstone is an Ollama replacement**: local, private LLM serving for the user's own machine,
  not only a backend for the chat app.
- **One serving system.** The former backends (llama.cpp GGUF, transformers + bitsandbytes, GPTQ)
  are removed (`SPEC.md` S1.8).
- **The serving system depends on [torchnative](https://github.com/thisisthepy/torchnative)**, so the
  same Python model code can later run on the device (G2).
- **Continuous batching and paged attention are introduced.** Status: `partial` (`SPEC.md` S1.12,
  S1.13).
- vLLM is not a dependency. This follows from the decisions above rather than being a separate
  decision: vLLM assumes the CUDA PyTorch runtime and cannot run on torchnative. If the direction
  changes, revisit it.

The README says the API is *planned to become OpenAI-like*; it is now `partial` (`SPEC.md` S1.10).
The rationale, the engine proposal and
the risks are recorded in [`serving/engine.md`](serving/engine.md).

Decided by the maintainer on 2027-01-02, on the prompt reuse of the server (`SPEC.md` S1.12):

> "젬스톤의 기본 KV 캐싱에 라딕스같은 기법을 추가해. 근데 라딕스 어텐션이라는 거창한 이름으로 부르는건 반대야."
> (Add a technique like a radix tree to Gemstone's default KV caching. But I am against calling it by the grand name
> radix attention.)

Decided by the owner on 2027-01-02, on keeping the beginning of a prompt on disk (`SPEC.md` S1.12): Gemstone may do it, for the
instructions and tools only and never for what the user typed, on a server that only this computer can reach; not on one open to the
network or on phones; readable by the user only, deleted after 30 unused days, with a switch and a way to delete the files.

So what was read of the prompts is kept as a tree, on by default, and it keeps its plain name: prompt reuse.

### G6: Tool-using assistant

The README's API reference shows a conversation in which the assistant calls a `get_weather` tool
and answers from its result. Tool calls are part of the chat protocol, not an add-on.

### G7: Cross-platform continuity

*"Seamless experience across all devices."* (README: *Cross-Platform Sync*.)

> Inferred: confirm with the maintainer: what is synchronised (chat history? settings? model
> choice?) and through what (a server, a file, peer-to-peer) is not stated anywhere. Tracked in #167.

### G8: A native desktop app without a JVM

The maintainer's native-build note: *"Compiles the desktop target to a standalone native
executable: no JVM, no JDK on the target machine, no installer."*

Decided by the maintainer on 2026-10-02: the native-image build is managed as a whole by
`compose-multiplatform-extended`, the ecosystem's fork of the Compose Gradle plugin. Gemstone keeps
its own path only until that plugin does the same job. After that, only Gemstone-specific
reachability metadata stays here ([`serving/engine.md`](serving/engine.md) § 6).

### G9: Clean Architecture in the client

The README: *"Gemstone AI follows Clean Architecture principles with clear separation of concerns"*,
with `domain/`, `adapter/` and `framework/` layers.

## 3. Principles

- **Open source, Apache-2.0-licensed.** (`LICENSE.md`; MIT until 2026-10-03.)
- **Open-weight models first.** Every model the README lists is an open-weight model run locally;
  remote providers are not mentioned as a goal.
- **Shared code over per-platform code.** Platform source sets contain only entry points and the
  HTTP engine choice.

> Inferred: confirm with the maintainer: the third principle is read from the code layout
> (`commonMain` holds the UI, view models and protocol; `androidMain`, `iosMain`, `desktopMain`,
> `wasmJsMain` and `cioMain` hold only entry points and Ktor engines).

## 4. What Gemstone is not

> Inferred: confirm with the maintainer. None of these is stated in the README; each is what the
> stated goals leave out.

- **Not a model-training or fine-tuning tool.** It loads and quantises published weights; it does
  not train.
- **Not a hosted service.** There is no account system, multi-tenant server or billing. The API
  server is for the user's own machine or network.
- **Not the Python runtime.** Embedding CPython in Kotlin is Python Multiplatform's job. Gemstone
  consumes it; it does not reimplement it.
- **Not an agent harness.** The serving system serves the chat app *and* external clients through
  its OpenAI- and Ollama-compatible APIs. Agent harnesses (coding agents and the like) are among
  those clients, and their tool calls pass through to them (`SPEC.md` S1.10). Building or
  maintaining a harness is outside Gemstone. (Decided by the maintainer, 2026-10-03.) That still
  holds for harnesses for others. Gemstone has one small harness of its own, for its own chat
  (section 4.1).

### 4.1 Serving, harness, orchestrator

Decided by the maintainer on 2026-12-28. There are three layers, and Gemstone holds the lowest and a
small part of the second:

1. **Serving** loads and runs models, as Ollama does.
2. **A harness** decides what the model reads: instructions, tools, the tool loop, what is kept of the
   history. It is Gemstone's own for Gemstone's chat, or an outside one, such as OpenCode or Claude
   Code.
3. **An orchestrator** above them attaches harnesses, not models.

> "일단 고려해야 될 게 기본 하네스하고 커스텀 하네스를 구분을 해야 돼"
> (First, the built-in harness and a custom harness have to be told apart.)

> "모델 서빙 레이어가 있고, 그 윗단에 하네스 레이어가 있고, 그 윗단에 에이전트 오케스트레이터나
> 멀티플렉서가 존재"
> (There is a model serving layer, above it a harness layer, above that an agent orchestrator or
> multiplexer.)

> "오픈 코드나 클로드 코드에 붙어서 사용되는 경우에는 걔들이 요구하는 대로 시퀀스 구성도 전부 맡겨야
> 되겠지"
> (Used under OpenCode or Claude Code, the whole sequence has to be left to them, as they ask for it.)

On changes Gemstone makes to a sequence, such as shortening tool results:

> "우리가 자체 하네스를 쓸 때 얘기인 거야. 그거 분리 가능하게 설계해 줘야 돼."
> (That is about when we use our own harness. It has to be designed so that it can be separated.)

So serving never changes a sequence it was given, and never imports the harness (`SPEC.md` S1.6).

## 5. Questions the intent does not yet answer

1. Do third-party web services (SerpApi web search, Open-Meteo weather, currency and holiday APIs)
   fit *"privacy-first"* and *"full functionality without internet"*? The tools that use them are
   implemented today; see `SPEC.md` § "Outside intent".
2. Are remote model providers (OpenAI, Anthropic, Hugging Face Inference) in scope? The README's
   project tree lists `OpenAIClient.kt`, `AnthropicClient.kt` and `HuggingFaceClient.kt`, but the
   feature list never mentions remote models and no such code exists.
3. What does *sync* mean (G7)?
4. What exactly is the torchnative serving engine? Current proposal, pending confirmation:
   transformers 5.x continuous batching with a paged KV cache as the engine, kernels in torchnative
   ([`serving/engine.md`](serving/engine.md) § 2). The choice of torchnative over llama.cpp is
   decided. This engine detail is not. The proposal is implemented on upstream PyTorch (#85, #91)
   and not yet verified on torchnative (`SPEC.md` S1.11).
5. How far does *Ollama replacement* reach? Model pull/list/remove, keep-alive, several resident
   models and an Ollama-compatible API follow from it ([`serving/engine.md`](serving/engine.md) § 4),
   but their exact scope has not been confirmed.
