"""The Gradle jobs of test.yml publish the unpublished thisisthepy artifacts to mavenLocal first.

settings.gradle.kts resolves the toolchain plugin, packpack and the Python Multiplatform runtime from
mavenLocal (#42). On a CI runner mavenLocal is empty, so every Gradle job must run the
thisisthepy-maven-local action before Gradle configures the build (team leader decision, 2026-12-05,
after run 47437957633 failed on "Plugin [id: 'org.thisisthepy.python.multiplatform'] was not found").
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"
ACTION = ROOT / ".github" / "actions" / "thisisthepy-maven-local" / "action.yml"
GRADLE_JOBS = ("gradle", "ios", "native-desktop", "web-bundle")


def _job(text: str, name: str) -> str:
    match = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [a-z0-9-]+:\n|\Z)", text, re.S | re.M)
    assert match, f"job {name} not found"
    return match.group(1)


def _steps_before_first_gradlew(job: str) -> str:
    index = job.find("./gradlew")
    assert index != -1, "the job runs no Gradle command"
    return job[:index]


def test_every_gradle_job_publishes_the_thisisthepy_artifacts_before_gradle_runs():
    text = WORKFLOW.read_text()
    for name in GRADLE_JOBS:
        before = _steps_before_first_gradlew(_job(text, name))
        assert "uses: ./.github/actions/thisisthepy-maven-local" in before, name


def test_only_the_job_that_builds_android_publishes_the_runtime():
    text = WORKFLOW.read_text()
    for name in GRADLE_JOBS:
        job = _job(text, name)
        builds_android = "testDebugUnitTest" in job
        assert ('android: "true"' in job) == builds_android, name


def test_the_action_publishes_packpack_toolchain_and_the_android_runtime_from_develop():
    action = ACTION.read_text()
    for repo in ("pypackpack", "toolchain", "python-multiplatform"):
        assert f"-b develop https://github.com/thisisthepy/{repo}.git" in action, repo
    assert ":packpack:publishToMavenLocal" in action
    assert ":toolchain:publishToMavenLocal" in action
    assert ":python-multiplatform:publishAndroidReleasePublicationToMavenLocal" in action
    assert "actions/cache@" in action


def test_the_job_that_builds_android_installs_uv_before_gradle_runs():
    # toolchain's installPythonDependenciesAndroidArm64 runs `uv`; run 48243582139 failed with
    # 'Cannot run program "uv"' because the gradle job had no setup-uv step (team leader approval, 2026-12-09).
    text = WORKFLOW.read_text()
    for name in GRADLE_JOBS:
        job = _job(text, name)
        if "testDebugUnitTest" in job:
            assert "uses: astral-sh/setup-uv@" in _steps_before_first_gradlew(job), name


def test_the_job_that_builds_android_installs_the_rust_android_target_before_gradle_runs():
    # packpack cross-builds the Rust packages (tokenizers, safetensors, hf-xet) for aarch64-linux-android; run
    # 48627867587 failed with "error[E0463]: can't find crate for `core`" because the runner's rustup had no
    # standard library for that target.
    text = WORKFLOW.read_text()
    for name in GRADLE_JOBS:
        job = _job(text, name)
        if "testDebugUnitTest" in job:
            assert "rustup target add aarch64-linux-android" in _steps_before_first_gradlew(job), name
