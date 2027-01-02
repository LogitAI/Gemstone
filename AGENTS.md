# AGENTS.md

Rules every agent working in this repository must follow. Read this file before doing anything.
Sections 1–10 are shared by every repository in the thisisthepy ecosystem; later sections are
specific to this repository.

---

## 1. Commits carry no AI attribution

Never add `Co-Authored-By: Claude ...`, `Co-Authored-By: <any agent>`, `Generated with Claude Code`,
or any similar tool or agent attribution to a commit message or a pull-request body. This rule
overrides any default your tooling has.

## 2. Nothing is created outside this repository

Everything your work produces (worktrees, agent prompts, logs, measurements, experiments, scratch
files) lives **inside this repository's root directory.**

| What | Where |
|---|---|
| Worktrees | `.worktrees/<name>` (git-ignored) |
| Temporary files | the session scratchpad directory, or `.cache/` (git-ignored); delete when done |
| Benchmarks | `benchmarks/` |
| Developer tooling | `tools/` |

Before writing a file, check that its absolute path starts with this repository's root. If it does
not, stop. The only exceptions are a path the user names explicitly, and caches that build tools
manage themselves. **Re-pointing a shared cache or a home-directory symlink reaches other projects:
ask first.**

Writing to *another* repository is not an exception either. Do it only when told to work there.

### Do not add top-level files or folders

**Never add a new directory or file at the repository root on your own.** The root layout is the
maintainer's. Work belongs inside an existing module or directory: Python under `api/`, the client
under `app/`, documents under `docs/<topic>/`, CI under `.github/`, developer scripts under `tools/`,
temporary files under the git-ignored `.cache/`. If a new top-level entry seems necessary, propose it
(what, why, and which existing directories you ruled out) and wait for approval; then add it to the
list below in the same change.

Approved tracked root entries (`api/tests/test_repo_layout.py` fails on anything else):

| Entry | Purpose |
|---|---|
| `api/`, `app/` | The model-serving API (Python) and the client (Kotlin) |
| `docs/` | Documents and the GitHub Pages guide |
| `tools/` | Developer tooling (release sync, web bundle sync, desktop UI driver for the native-image build, web Korean IME check) |
| `benchmarks/` | Measurement scripts |
| `gradle/`, `build.gradle.kts`, `settings.gradle.kts`, `gradle.properties`, `gradlew`, `gradlew.bat` | Gradle build |
| `pyproject.toml`, `uv.lock` | Python project (uv) and its lock: CI installs exactly the locked versions (#186) |
| `.github/` | CI workflows |
| `README.md`, `AGENTS.md`, `PROJECT.md`, `LICENSE.md` | Root documents |
| `.gitignore`, `.gitattributes`, `.env.example` | Git and environment templates |

Local, git-ignored entries that tools create are fine: `.cache/`, `.worktrees/`, `.venv/`, `.gradle/`,
`.kotlin/`, `.idea/`, `.env`, `local.properties`, `.claude/`, `.DS_Store`.

## 3. Worktrees link large artefacts instead of copying them

A worktree is a full checkout. Copying large untracked artefacts (prebuilt runtimes, vendored trees,
build caches, model weights, `node_modules`) into every worktree is how 86 worktrees once filled
267 GB of a 349 GB disk.

- Create worktrees under `.worktrees/<name>`.
- **Symlink** large untracked directories from the main checkout instead of copying or rebuilding
  them. If `tools/worktree-add.sh` exists, use it: it does the linking.
- **When a branch merges, clean up in the same step**: remove its worktree
  (`git worktree remove .worktrees/<name>`), delete the local and remote branch, and delete every
  build output, cache or target directory created for that work (per-branch `build/`, a
  `CARGO_TARGET_DIR`, a venv, a scratch directory). Work is not finished while any of these remain.
  This was added after 32 per-agent cargo target directories (33 GB) were left behind in one
  repository.
- Never create a per-agent or per-branch build cache (a separate `CARGO_TARGET_DIR`, a copied
  `.gradle`, a private venv). Use the repository's one canonical location.

## 4. Branches

| Branch | Who writes to it |
|---|---|
| `feat/<topic>` | You. All work happens here. Never name a branch `work/...`. |
| `develop` | Merged into from `feat/` branches after verification. Never commit to it directly. |
| `release` | **CI only.** Not a standing branch: CI regenerates it from every push to `develop`, in the main-only file layout, and opens the PR into `main`. It may not exist. Never write to it. |
| `main` | **Pull request from `release` only.** Never push or merge to it directly. Its protection is the maintainer's, set in the repository settings (the branch is locked); the maintainer merges the release PR. Agents do not script or change it. |

Only `main`, `develop` and `release` are standing branches. A `feat/` branch lives until its pull
request merges: merge with `gh pr merge --rebase --delete-branch`, then delete the local branch and
its worktree. Periodically delete every remote and local branch already merged into `develop`.
Pull requests here are rebase-merged, so `git branch --merged` does not see them: check the branch's
pull request instead (`gh pr list --head <branch> --state merged`). An unmerged branch older than a
few days is either landed or reported, not left. Branches named `release-*` (e.g. `release-cnu`) and
tags named `archive/*` are preserved snapshots: keep them. Never force-push a pushed branch; to rebase after a push, push the
result to a new `feat/` branch.

`main` carries a reduced layout: of the Markdown files, only `README.md` stays at the repository
root, and `docs/` keeps only its subdirectories (no Markdown files directly under `docs/`).
CI runs `tools/release/sync-release.sh` (`.github/workflows/release-sync.yml`) to produce that layout; do not hand-edit `release` or `main`.

### Issues and pull requests

Every new feature goes through an issue and a pull request:

1. Before starting, search the repository's issues (`gh issue list --state all --search "<keywords>"`).
2. If no issue covers the work, open one (`gh issue create`) stating what and why, and the
   completion criterion: which tests must pass.
3. Work on a `feat/<topic>` branch, push every commit, and open a pull request into `develop`
   whose body contains `Closes #<number>`.
4. Merge into `develop` through that pull request (`gh pr merge`), not by a local merge, so the
   issue is linked.
5. Then close the issue yourself: `gh issue close <number> --comment "Landed in develop via #<PR>"`.
   GitHub's `Closes #N` only fires when a pull request merges into the default branch (`main`),
   and these pull requests merge into `develop`.

## 5. Intent → Spec → Test → Code

This project runs on **intent-based spec-driven development** and **test-driven development**.

1. `docs/INTENT.md` states what the project is for. It is the boundary. **The spec may not go
   beyond the intent.**
2. `docs/SPEC.md` states what the project does. A behaviour change starts as a spec change.
3. Tests are written from the spec **before** the implementation, and you observe them fail
   (red) before making them pass. Report the red output.
4. Code is written to make the tests pass.

If a request conflicts with `docs/INTENT.md`, say so instead of implementing it.

## 6. User-authored files are specification

Files the user wrote by hand, notebooks, example build files, sample apps, are the specification.
Read them **first**. Never delete, rewrite, or `git add` them without being told to. Generated
documentation (roadmaps, design notes) is a record of work, not a requirement; when the two
disagree, the user's file wins.

## 7. Show a conclusion before acting on it

Anything beyond the immediate request (another repository, a public API signature, deleting
files, killing processes, force-pushing, changing branch protection): state what you would do and
why, and wait. Investigating, measuring, and reporting are always fine.

**Push every commit right away.** After you commit, on a work branch or on `develop`, push it to
the remote immediately; no confirmation is needed. Never push to `main` or `release` by hand, and
never force-push without the user's explicit approval.

When a rule and backward compatibility conflict, **the rule wins.** List the callers that break and
fix them; do not keep the forbidden thing "so nothing breaks".

### What counts as the owner's decision

Added after an agent turned the owner's question "should ExecuTorch be the NPU back end?" into an
offline per-model `.pte` pipeline with its own CI, recorded it as "decided, do not re-discuss" and
later as project intent. The owner had approved none of it (torchnative, 2026-08 to 2026-11).

- **A question is not a decision.** "X를 쓰는게 좋을까?", "should we use X?" opens a decision. If the
  owner did not answer, it stays open; never record it as settled.
- **Approving a goal is not approving a means.** "Make the Snapdragon NPU work, go ahead" approves
  the goal. The engine, the dependencies, the pipeline, the CI workflow and the artefact types an
  agent picks to reach it are separate decisions.
- **Never restate the owner's question as a different one.** When asking for a decision, quote the
  owner's words and the constraint behind them (for example "NNAPI is deprecated, so what
  abstraction reaches every vendor's NPU?"), and give options that answer that question.
- **Ask before adding** a dependency, a pipeline, a CI workflow or a kind of artefact the owner did
  not name. Show the options and wait.
- **Docs keep provenance.** A line in INTENT, SPEC, AGENTS or a design doc that states a direction
  cites the owner's words (date and source). Anything else is marked "agent proposal, not
  confirmed". Never write "decided", "settled" or "do not re-discuss" for a choice the owner did not
  make, and keep that mark when a doc is restructured.

## 8. Verification that can fail

- Never read a build's exit code through a pipe (`| tail`, `| grep`). Redirect to a file, then read
  `$?`. A background command ending in `echo` always reports 0.
- Delete the test-result directory before counting results, and force re-execution (`--rerun` for
  Gradle). Stale XML otherwise reports an old, larger number.
- Run independent test modules as **separate** invocations. One invocation can hide an ordering
  dependency.
- When you add a public path, disable it and confirm something actually fails. If nothing fails,
  nothing uses it.
- **Do not trust an agent's report.** Re-run the build and tests yourself and check
  `git status --short` for out-of-scope changes.
- **Never `git add -A`.** Stage explicit paths. If the number of changed files differs from what was
  reported, stop and find out why.
- Measurements run alone, unfiltered, after checking `uptime`.

## 9. Reporting

Report by category, and never put them in one column:
**feature added / defect fixed / test added / documentation corrected / deleted.**
A rising test count is not progress when the tests assert an absence. Before writing "nothing left
to implement", say what you counted against.

## 10. Agents

- A headless agent (`claude -p`, `agy -p`) has **no next turn**. Tell it to run long commands in the
  foreground; a command backgrounded "until the notification arrives" is lost.
- Pass the model explicitly. Judgement work (design premises, root causes, safety: GIL, reference
  counts, lifetimes, class loaders) gets the strongest tier; work a test will catch can use a
  cheaper one.
- Give every agent prompt the absolute paths it may write to, and repeat rule 2 in it.
- **Agents do not build.** Every agent, teammate sessions and subagents alike, may check that code
  compiles and nothing more: `cargo check`, a Gradle `compile*` task, `python -m py_compile`, a
  type checker or linter. Full builds (`cargo build`, `assemble`, wheels, native images, app
  packages), test suites, gates, benchmarks and model runs go to CI (GitHub Actions) on a pushed
  branch. The only local exceptions are device tests and measurements the coordinating session
  runs itself, one at a time, and says why. Several sessions share one machine, and agent builds
  once filled the disk and slowed every session.
- **CI runs only when started by hand, one run at a time.** Owner, 2026-11-14: "여러 ci를
  쌓아두는거도 말이 안되잖아. 제일 최신꺼만 도는게 맞지. 애초에 여러 ci를 한번에 돌리는거도 허용할
  생각이 난 없어." Development test workflows have no `push`, `pull_request` or `schedule` trigger.
  The coordinating session starts the repository's one development workflow with
  `gh workflow run <file> --ref <branch>` on the latest commit; agents and teammates never start,
  re-run or queue CI themselves, they ask the coordinator. One run checks as much as it can: every
  suite in one dispatch, and several pull requests merged onto one branch rather than one run each.
  A run in progress finishes and a newer dispatch replaces the waiting one (one `dev-ci`
  concurrency group per repository). Release workflows (tags, published releases, release-sync,
  pages) keep their triggers.

---

Sections 11 onward are specific to **Gemstone** (`github.com/LogitAI/Gemstone`).

## 11. What this repository is

Gemstone is a multiplatform AI chat system made of two programs that live side by side:

| Directory | Language | What it is |
|---|---|---|
| `app/` | Kotlin, Compose Multiplatform | The chat client. Targets Android, iOS, desktop (JVM) and web (Wasm). |
| `api/` | Python 3.13+ (standard interpreter: free-threaded 3.15t) | The model-serving API: FastAPI + WebSocket server, model wrappers, one transformers-based serving engine (on PyTorch or torchnative), tools. |

The client talks to the API over HTTP and a WebSocket. The two are versioned together; a protocol
change touches both and is specified in `docs/SPEC.md` first (rule 5).

Read `docs/INTENT.md` and `docs/SPEC.md` before changing behaviour. `PROJECT.md` (Korean) records
status, decisions and open questions.

## 12. Build, run and test

Gradle and Python are independent toolchains. Neither needs the other to build.

**Python API** (`>=3.13`, managed with `uv`). The standard interpreter is free-threaded CPython 3.15t on
torchnative (#177) and, from 2026-12-01, for the `torch` and `cuda` extras too (team leader, #178: torch 2.15.0 ships
cp315t wheels for macOS arm64, Linux and Windows; until then upstream PyTorch stayed on 3.13, chosen 2026-10-17).
On macOS the Rust dependencies built from source need `RUSTFLAGS='-C link-arg=-undefined -C link-arg=dynamic_lookup'`. Pass `--python` when you sync; uv otherwise picks the newest interpreter it finds:

```bash
uv sync --python 3.15t --extra torch             # upstream PyTorch
uv sync --python 3.15t --extra torchnative       # or torchnative (never both): a PyPI pre-release, cp315t wheels from 0.1.0b6
uv run --extra torch python -m api run server   # serve on 127.0.0.1:23100 (GEMSTONE_HOST=host[:port] overrides)
uv run --extra torch pytest                     # api/tests without the real-model tests (marker real_model)
uv run --extra torch pytest -m "real_model or not real_model"   # all, as CI runs them (SmolLM2-135M)
GEMSTONE_TEST_DEVICE=mps uv run --extra torch pytest -m real_model   # the real-model tests on another device
```

The tests run on torchnative (free-threaded 3.15t) in `.github/workflows/test-torchnative.yml`, which gates the release
alongside `test.yml` (owner, 2026-11-21: "따로 두고 엄격하게"; with no inputs it installs exactly `uv.lock` and also
starts the server)
(manual dispatch, with torchnative version and Python inputs; `-rs` lists skips). There a test marked `needs_batching`
(`engine.batching` is False; the reason is `engine.batching_unavailable`) or `needs_quantization`
(`torchnative.quant` lacks `TorchnativeConfig` / q8_0) skips with a reason naming that capability and
the torchnative version, and `torchnative_only` tests (q8_0 engine) exist only there. On upstream
PyTorch nothing skips and `torchnative_only` tests are not collected (`api/tests/test_substrate.py`).
Any other failure on torchnative is a real failure. On torchnative 0.1.0b6 generation fails, because its
`torch._C` shim lacks `triu_`, `nansum` and `Generator.get_state` (all three, along with `tril_`, `nanmean`
and `Generator.set_state`, were fixed in `thisisthepy/torchnative#117` [`58bd28a7`] and are included in
`torchnative 0.1.0b7` and `0.1.0b8`, tracked in `thisisthepy/torchnative#115`), while on torchnative 0.1.0b8
`sys._is_gil_enabled()` is `False` and exclusive generation works, and the continuous-batching
`index_copy_` view bottleneck was fixed in `thisisthepy/torchnative#254` (PR #338, released in `0.1.0b9`).
On torchnative 0.1.0b10 and 0.1.0b11 all of `api/tests` passes with nothing skipped (runs 44828289290,
44877496387). The floor is `>=0.1.0b14` (#74, #372); 0.1.0b13 brought Gemma 4 QAT from its packed integers and the compile in the background, and 0.1.0b12 brought the batch-invariance fixes the macOS
arm64 q8_0 concurrent test needed (CPU SDPA, `thisisthepy/torchnative#466`, PR #467; arm64 decode `F.linear`,
`thisisthepy/torchnative#464`, PR #465), its cp315t Android wheel (`thisisthepy/torchnative#477`, PR #478) and
the decode-shaped CPU SDPA kernel (`thisisthepy/torchnative#424`); on 0.1.0b12 all of `api/tests` passes with nothing skipped: 544 passed on Linux (run 48662241626) and
558 on macOS arm64, the q8_0 concurrent test included (run 48651201501).

The tests load a real model. `GEMSTONE_TEST_MODEL` picks it (default `HuggingFaceTB/SmolLM2-135M`);
it is read from the local Hugging Face cache and never downloaded unless
`GEMSTONE_TEST_ALLOW_DOWNLOAD=1` (CI sets it). Model inference is heavy: run at most one such job
at a time on a shared machine, and let CI verify the change.

`python -m api` without `run server` prints a usage line and exits (`api/__main__.py`), so always
pass `run server`.

**Kotlin client** (module `:app`):

The Gradle daemon runs on JDK 21 (`gradle/gradle-daemon-jvm.properties`), whatever `JAVA_HOME` points
at: Gradle 8.13 cannot configure this build on JDK 25. A JDK 21 must be installed locally.

| Goal | Command |
|---|---|
| Desktop app | `./gradlew :app:run` |
| Desktop installers (Dmg / Msi / Deb) | `./gradlew :app:packageDistributionForCurrentOS` |
| Android debug install | `./gradlew :app:installDebug` |
| Web (Wasm) dev server | `./gradlew :app:wasmJsBrowserDevelopmentRun` |
| Common tests on the JVM | `./gradlew :app:desktopTest` |
| Android host tests (Robolectric) | `./gradlew :app:testDebugUnitTest` |
| iOS | Open `app/src/iosMain/swift/iosApp.xcodeproj` in Xcode (see the caveat in `docs/SPEC.md`) |

Verification follows rule 8: redirect Gradle output to a file and read `$?`; run each target's test
task as its own invocation; delete `app/build/test-results/` before counting.

CI runs the Python tests, the quick-start check, `:app:desktopTest`, `:app:testDebugUnitTest`, `:app:compileKotlinWasmJs` and `:app:compileKotlinIosSimulatorArm64`, the Python tests again on torchnative 3.15t on macOS arm64,
and the web bundle check on demand (`workflow_dispatch`, owner policy 2026-11-14, #239/#240), not on
push, schedule or pull requests (#175). They are the jobs `pytest`, `quickstart`, `gradle`, `ios`, `pytest-macos-315t`, `web-bundle` and `native-desktop` of
`.github/workflows/test.yml`. `ios` (macos-latest, a standard free runner; compile only, no simulator or device run;
owner approval relayed by the team leader 2026-11-30, #268). `native-desktop` (windows-latest; owner approval 2026-11-13, #191) builds
`:app:packageNativeImage` (through compose-multiplatform-extended's plugin) and checks that the executable opens its window, takes input and streams a chat reply (SmolLM2-135M-Instruct). A red `develop` is fixed forward by its own pull request. Test workflows are named `test.yml`, or
`test-<target>.yml` only when their triggers or environment differ (`test-torchnative.yml`).

**Current test reality.** Python tests live in `api/tests/`: the engine and continuous batching
(`test_engine.py`, `test_batching.py`), the WebSocket stream (`test_server.py`), the OpenAI and
Ollama APIs, model residency and lease release, the tool-result cache, and the backend removal.
Most API tests use a fake engine and need no model; the engine, batching and server tests load
SmolLM2-135M in float32 (the equality criteria are stated for float32). The served web
assets live in `api/src/main/static/` and `api/src/main/webpack/`, not in a test directory. The Kotlin
tests in `app/src/commonTest/kotlin/gemstone/framework/network/` cover the network layer
(`ServerAddressTest`, `ModelCatalogTest`, `ChatCloseEventTest`); `app/src/desktopTest/` holds the Compose UI
tests of the screens (`LayoutTest`, `ReasoningStatusTest`, `ChatInputCursorTest`, `MessageSelectionTest`) and
`InAppChatTest`; `app/src/androidUnitTest/` holds `AndroidInAppChatTest` and `AndroidSideScreenTest` (Robolectric).
`ComposeAppCommonTest.kt` asserts `1 + 2 == 3`; do not report it as coverage. New behaviour starts
with a real failing test (rule 5).

## 13. Generated and large files

- `api/src/main/webpack/` is a **committed build output** of the Wasm client, served by the API at
  `/`, so a git clone serves the web client without a JDK. Do not hand-edit it, and do not commit a
  locally built bundle: a local build never matches CI's Linux build byte for byte (#196). The
  `web-bundle` job of `test.yml` rebuilds it on every develop push and commits it to develop as
  `github-actions[bot]` when it differs (#197). That bot commit is the one sanctioned direct commit
  to develop. Locally, `tools/sync-web-bundle.sh` is for trying a client change in the server.
- Model weights are downloaded from Hugging Face at first use into the Hugging Face cache
  (`HF_HOME`). Never commit weights or caches, and do not trigger a model download from a test or
  a script without asking.
- `.idea/` is not tracked (git-ignored); IDE settings stay local.

## 14. Secrets and configuration

- API keys live in `.env` (git-ignored). `.env.example` is the template; today it holds only
  `SERPAPI_KEY`. Never commit `.env`, and never print a key into a log or a report.
- The client finds the server through `GEMSTONE_SERVER_HOST` / `GEMSTONE_SERVER_PORT` (system
  property or environment variable; the port may be written with or without its leading colon,
  `23100` or `:23100`), or through the in-app settings dialog (SPEC S2.7), which keeps the API key in
  the platform's secure storage and never in plain text; a value set at launch wins for that run.
  The web client always uses the host it was served from.
- The server reads `GEMSTONE_HOST` (`host[:port]`, default `127.0.0.1:23100`; the `run server [host] [port]`
  arguments win), `GEMSTONE_DEV=1` (auto-reload; also `--reload`), `GEMSTONE_ORIGINS` (extra allowed
  Origins, comma-separated, `*` allowed; localhost and the server's own origin are always allowed) and
  `GEMSTONE_API_KEY` (when set, `Authorization: Bearer <key>` is required except for the web assets and
  health checks; a WebSocket may pass `?api_key=`). A key is a secret: never log or commit it.
  `GEMSTONE_DEVICE` (`cpu`, `cuda[:n]`, `mps`) and `GEMSTONE_QUANTIZATION` (a torchnative format such as
  `q4_k`) apply to every engine the server loads (SPEC S1.16, S1.17).

## 15. Dependencies

- `torch`, `cuda` and `torchnative` are mutually exclusive extras (torchnative replaces `import torch`).
  Do not add a version pin to `torch`; on Windows and Linux `--extra torch` takes it from the PyTorch CPU
  index and `--extra cuda` from the CUDA 13.2 index (`[tool.uv.sources]`, #164).
- The engine uses only the public `torch` / `transformers` API. Custom kernels cannot be registered
  from Gemstone (`torch.library` is a no-op on torchnative); they belong in torchnative.
- Python dependency versions are locked in the tracked `uv.lock` (#186). CI installs with `uv sync --locked`,
  so a run never takes an upstream release the lock has not been upgraded to. Change a dependency
  with `uv add` / `uv lock` and commit the lock with it. `.github/workflows/lock-upgrade.yml` (dispatched on demand, #239/#240) opens a
  pull request with `uv lock --upgrade`; upstream breakage shows up there, not on develop.
  `test-torchnative.yml` installs `uv.lock` too; its `torchnative` input (e.g. `>=0.1.0b1`) tries a newer pre-release.
- Kotlin and library versions live in `gradle/libs.versions.toml`. Bump them there, not inline.
- Example commands use `uv`, `ppp` or `tcl` only. Never write a `pip install` example (in docs,
  messages or comments); a missing Python dependency is fixed with `uv sync` (or `uv add` when it
  is new).

## 16. Line endings and encoding

This repository's git config has `core.fileMode=false`, so `chmod +x` is not recorded: set the
executable bit of a tracked script with `git update-index --chmod=+x <file>` (`gradlew` and
`tools/*.sh` were affected).

Write every file as UTF-8 with LF line endings. Do not use the em-dash character (U+2014) anywhere: documents (the
guide included) and code (comments, docstrings, strings). Use a colon, a comma or parentheses.
`api/tests/test_repo_layout.py` fails on one. Some checkouts of this repository have had files
converted to CRLF by an editor; do not mass-convert files you were not asked to touch, because the
whole-file diff hides real changes. The repository's `.gitattributes` fixes LF (only `.bat`, `.cmd` and `.ps1` are CRLF), so new
files should simply be written with LF. `docs/build/` is tracked (an exception in `.gitignore`).

## 17. Documentation layout

| File | Language | Purpose |
|---|---|---|
| `README.md` | English | Public front page. The only Markdown file kept at the root on `main`. |
| `docs/locale/README_ko.md` | Korean | Faithful translation of `README.md`. Update both together. |
| `PROJECT.md` | Korean | Status, structure, decisions, open questions. Develop-only. |
| `docs/INTENT.md` | English | Why the project exists and what it is not. Develop-only. |
| `docs/SPEC.md` | English | The behavioural contract, each item with a status. Develop-only. |
| `docs/guide/` | en + ko | Static GitHub Pages site. Run `python3 docs/guide/check_guide.py` after editing it. |
| `docs/<topic>/` | any | Every other document lives in a topic subdirectory, never directly in `docs/`. |

`README.md` and `docs/locale/README_ko.md` must not link to develop-only files (`AGENTS.md`,
`PROJECT.md`, `docs/INTENT.md`, `docs/SPEC.md`); those links are dead on `main`.

There is no `CLAUDE.md`: Claude Code reads `AGENTS.md` directly. Do not add one.

## 18. No upstream code in the repository

(Owner directive, 2026-12-12.)

- Do not copy another project's source into this repository. No vendoring.
- The one exception is code we have to patch. Keep only the part that is patched, never a whole
  tree, and record the reason beside it: the owner's instruction, quoted, or why the patch is needed.
- Outside code is used as a package or a binary dependency: pip, Maven or Gradle, crates.io, or a
  prebuilt distribution.
- When vendoring looks necessary, raise it with the team leader as "Decision needed" before
  implementing anything.
