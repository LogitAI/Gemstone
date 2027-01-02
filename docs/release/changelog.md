# Changelog

Changes that a user of the server or the client can notice, newest first. Each entry links the
issue that records the decision.

## Next release (draft of 2027-01-03; the owner sets version and date)

What `develop` has and `main` does not, in short. The entries of 1.1.0 below go out with it. All times are single runs on a
Mac mini M1 with Gemma 4 E4B, unless it says otherwise.

### Faster answers

- **The second question of a talk starts sooner.** Prompts that were read are kept in memory, and the next request goes on from
  them. Talks with the same instructions share that part: the second questions of three talks in turn began after 1.0 to 4.1 s
  instead of 8.1 to 8.7 s ([#385](https://github.com/LogitAI/Gemstone/pull/385)). Only requests with the same API key share.
  Requests that are answered together in a batch do not use it. `GEMSTONE_PREFIX_KV_MEMORY` sets the memory, by default an eighth of
  the machine's and at most 2 GB (256 MB on a phone).
- **Instructions and tools stay on disk over a restart.** With 5,632 tokens of instructions the first text came after 4.3 s
  instead of 45.7 s ([#386](https://github.com/LogitAI/Gemstone/pull/386)). Only the instructions and tools are kept, never what you typed, readable
  by you only, and deleted after 30 unused days. It is on for a server that only this computer can reach, and off on phones and for a server open to
  the network. Turn it off in the app's settings or with `GEMSTONE_PROMPT_DISK=0`.
- **Single requests run compiled** on torchnative. The first start answers uncompiled until the compile is done; later starts read
  the result from disk ([#318](https://github.com/LogitAI/Gemstone/pull/318), [#335](https://github.com/LogitAI/Gemstone/pull/335)).
- **Drafting** (`GEMSTONE_SPECULATION`, off by default on a server): a small second model proposes tokens and the large one
  checks them. Gemma 4 and Qwen3-4B have drafters ([#307](https://github.com/LogitAI/Gemstone/issues/307)). A drafting request goes on from a kept
  prompt too: first text after 0.8 s instead of 11.5 s for 1,800 tokens ([#387](https://github.com/LogitAI/Gemstone/pull/387)).
- **The list of models** comes in 0.13 s after a start instead of 3.4 s ([#383](https://github.com/LogitAI/Gemstone/pull/383)).

### New

- **Gemma 4**: its phone checkpoints (QAT) run from their packed weights, without the vision and audio parts, and its thoughts and tool calls
  reach the app and the APIs ([#333](https://github.com/LogitAI/Gemstone/pull/333), [#379](https://github.com/LogitAI/Gemstone/pull/379)).
- **Anthropic's API**: `/v1/messages`, and `/v1/messages/count_tokens` for the length of a prompt
  ([#384](https://github.com/LogitAI/Gemstone/pull/384)). Claude Code repaired a small program with E4B on it. Qwen3-0.6B is too small for that.
  `tool_choice` `any` and `tool` are refused.
- **The app downloads models by name**, shows the size and the free space first, and can stop a download
  ([#328](https://github.com/LogitAI/Gemstone/issues/328), [#326](https://github.com/LogitAI/Gemstone/issues/326)).
- **On Android the app answers without a server** ([#42](https://github.com/LogitAI/Gemstone/issues/42)). Gemma 4 E4B drafts there: 7.7
  tokens a second instead of 5.8 for code, 6.6 instead of 5.7 for prose, measured with the engine and not in the app. Its drafter, 191 MB, comes with the model
  and can be removed ([#373](https://github.com/LogitAI/Gemstone/pull/373)).

### Repaired

- **A finished reply could disappear, and the chat waited for ever.** Text typed while a reply arrived could be lost in the same way
  ([#390](https://github.com/LogitAI/Gemstone/issues/390)).
- The Android app no longer crashes when the side screen opens ([#286](https://github.com/LogitAI/Gemstone/issues/286)).

### Before you update

- **The same seed can give another text than before**, once (see "Changed" below).
- `GEMSTONE_PREFIX_CACHES` no longer counts anything; only its 0 still turns the reuse off. Use `GEMSTONE_PREFIX_KV_MEMORY`.
- torchnative 0.1.0b14 comes with the lock file. It keeps what it has read of a talk in half the memory. Gemstone uses that on phones only, because on a
  computer an answer could change when the compile was done; `TORCHNATIVE_KV_FLOAT16=1` turns it on there.

### Not tried yet

- **The app with these changes on a real phone**, among them the drafter that comes with the model, and transformers 5.26.0 there.
- **The prompt files on Windows.** They have the rights of your user folder there.
- **Apple's GPU**: with torchnative use the CPU. Support is being worked on ([#388](https://github.com/LogitAI/Gemstone/issues/388)).
- `count_tokens` with Claude Code itself.

## 1.1.0 (unreleased)

Gemstone's first release. The client and the server carry one version from now on, the `version` in
`pyproject.toml` (owner, 2026-11-21: "1.1.0으로 올리고 앞으로 버전 차이 나지 못하게 막을 방법"); before
it the client said 1.0.1 and the server 1.0.0, and neither was released. The entries below are changes
against earlier `develop` builds.

### In 1.1.0

- **One serving engine** for every model, built on transformers, on upstream PyTorch or on
  [torchnative](https://github.com/thisisthepy/torchnative) (0.1.0b13 or newer) on free-threaded
  Python 3.15t with the GIL off: streaming chat, continuous batching, a paged KV cache, q8_0 weights on
  torchnative, several resident models with keep-alive, and tool calling.
- **OpenAI- and Ollama-compatible APIs** next to the app's own WebSocket chat, with an optional API key
  (`GEMSTONE_API_KEY`).
- **The chat client** for desktop (JVM, and a GraalVM native executable on Windows x64), Android and the
  web (served by the API at `/`); iOS is partial (the Xcode project builds for the simulator).
- **Install**: `uv sync --locked --python 3.15t`, with `--extra torch` or `--extra torchnative`: both run on
  free-threaded 3.15t. `psutil`, `safetensors`, `tokenizers` and `hf-xet` are built from source (C compiler and
  Rust; on macOS with `RUSTFLAGS='-C link-arg=-undefined -C link-arg=dynamic_lookup'`,
  [#178](https://github.com/LogitAI/Gemstone/issues/178)).
- **Checked** by the two test workflows on the release commit: upstream PyTorch with every client job, and
  torchnative on 3.15t from the lock file, including the start command.

### After 1.1.0

Cross-device sync ([#167](https://github.com/LogitAI/Gemstone/issues/167)) and a global search overlay
([#207](https://github.com/LogitAI/Gemstone/issues/207)), by the owner's decision of 2026-11-21.

### Changed

- **A request that is alone is answered faster, and its text can depend on whether another one comes.** A
  request that finds the model free runs alone and moves into the batch when a second one comes
  ([#358](https://github.com/LogitAI/Gemstone/issues/358)). The two ways round differently, so also a greedy or a
  seeded answer may go on with other words when somebody else asks at the same time. What was sent never changes, and an
  answer never depends on earlier requests.
- **Several requests at once are answered faster**, as each reads its own keys only and nothing is copied together for a
  step ([#365](https://github.com/LogitAI/Gemstone/issues/365)).
- **Long prompts are read in parts of 512 tokens**, so that the next request of the same client can go on from
  them. An answer can differ once from the one the version before gave.

- **Seeded sampling on the exclusive path gives different text, once.** The engine's exclusive
  path now samples with the same per-request sampler as continuous batching instead of
  `torch.manual_seed` and `generate`'s own sampling ([#182](https://github.com/LogitAI/Gemstone/issues/182)).
  A seed now gives the same tokens whether or not the request is batched, and a seeded reply no
  longer changes when another model samples at the same time. The cost: a seeded request that
  takes the exclusive path (it sets `typical_p` or `repeat_penalty`, passes extra `generate`
  arguments, runs with batching off, or asks for more tokens than the KV cache holds) returns
  different text than the same seed returned on `develop` before #182. Seeded batched requests are unchanged.

- **Ollama API: with `think` unset, a `<think>` block is returned as `thinking`**, never inside `content`,
  as Ollama does ([#270](https://github.com/LogitAI/Gemstone/issues/270)). Before, it stayed in `content` as
  the model wrote it.

### Fixed

- Two simultaneous deletes of one session returned 500 instead of 404, and an expiry sweep could
  fail while another request created a session ([#180](https://github.com/LogitAI/Gemstone/issues/180)).

### Added

- **`GEMSTONE_DEVICE` and a `cuda` extra.** `uv sync --python 3.15t --extra cuda` installs PyTorch's
  CUDA 13.2 wheels on Linux and Windows, and `GEMSTONE_DEVICE=cuda` (or `cuda:<n>`, `mps`) puts every
  model on that device; `GET /api/ps` reports `size_vram` for it ([#164](https://github.com/LogitAI/Gemstone/issues/164)).
- **`GEMSTONE_QUANTIZATION`.** On torchnative, every model loads in the named format, `q4_k` for 4-bit
  weights, within a measured quality bound of the float model ([#67](https://github.com/LogitAI/Gemstone/issues/67)).
