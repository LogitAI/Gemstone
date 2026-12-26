"""
The native desktop executable is built by compose-multiplatform-extended (SPEC S3.4, #191): the
Gradle build configures the plugin's `nativeImage { }` instead of driving native-image itself, and the
native-desktop CI job builds with `packageNativeImage` and checks the one file it writes. The job
itself (window, input, chat) is the behavioural check; this guards the wiring.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _job(workflow: str, name: str) -> str:
    m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  \S|\Z)", workflow, re.M | re.S)
    assert m, f"no job {name!r}"
    return m.group(1)


def test_the_build_uses_the_plugin_and_keeps_only_gemstone_parts():
    gradle = (ROOT / "app" / "build.gradle.kts").read_text()
    assert re.search(r"^\s*nativeImage \{", gradle, re.M)
    for own in ("nativeCompile", "nativeDist", "metadataCopy"):
        assert not re.search(rf"val {own} by tasks", gradle), f"{own} is the plugin's job now"
    assert "-agentlib:native-image-agent" not in gradle, "the tracing agent is runNativeImageAgent"
    for kept in ("generateNativeSerializerConfig", "generateNativeResourceConfig", "compileNativeResources"):
        assert re.search(rf"val {kept} by tasks", gradle), f"{kept} is Gemstone's and stays"
    assert re.search(r'name == "packageNativeImage" \}\.configureEach \{\s*dependsOn\(generateNativeSerializerConfig, '
                     r'generateNativeResourceConfig, compileNativeResources\)', gradle)


def test_ci_builds_with_package_native_image_and_checks_the_one_file():
    job = _job((ROOT / ".github" / "workflows" / "test.yml").read_text(), "native-desktop")
    assert ":app:packageNativeImage" in job and "nativeDist" not in job
    assert "bellsoft-liberica-vm-full-openjdk25" in job and "ilammy/msvc-dev-cmd" in job
    assert "build-skiko-static-jvm.sh" in job
    assert 'app/build/compose/native-image/main' in job
    assert "ProductVersion" in job and "permonitorv2" in job
    assert "chats.json" in job  # the chat check stays


def test_the_skiko_script_comes_from_the_tag_of_the_compose_libraries():
    """skiko's static archive is built from the core fork at the tag of the Compose libraries Gemstone
    resolves (#265), so a version bump in libs.versions.toml cannot leave the native build on an older skiko."""
    toml = (ROOT / "gradle" / "libs.versions.toml").read_text()
    version = re.search(r'^compose-multiplatform = "([^"]+)"', toml, re.M).group(1)
    job = _job((ROOT / ".github" / "workflows" / "test.yml").read_text(), "native-desktop")
    assert re.findall(r"ref: (v1\.11\.1-ext\.\d+)", job) == [f"v{version}"]
    assert f"key: skiko-static-windows-x64-v{version}" in job


def test_the_job_unpacks_liberica_nik_with_a_tool_windows_itself_ships():
    """Run 48627867587 failed with 'unzip: command not found' after the windows-2025-vs2026 image moved from
    20261129.335.1 to 20261207.335.1: unzip was an image extra. Windows' own tar.exe (bsdtar) reads zip."""
    job = _job((ROOT / ".github" / "workflows" / "test.yml").read_text(), "native-desktop")
    assert not re.search(r"^\s*unzip\b", job, re.M)
    assert "/c/Windows/System32/tar.exe -xf" in job
