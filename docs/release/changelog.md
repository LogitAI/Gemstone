# Changelog

Changes that a user of the server or the client can notice, newest first. Each entry links the
issue that records the decision.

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
