"""
The fixed beginning of a prompt is found on disk after a start (SPEC S1.12): the same bits and answer as without the file, written
only when two talks with different first questions had it, never with what the user typed, and only for the same client and model.

Small models with random weights. What this cannot see: the size and the speed of the files of a real one.
"""
import os
import stat
import threading
import time

import pytest
import torch

from api.src.main import engine as engine_module, prefix_cache, prompt_disk, registry, security, settings

from .test_gemma4_assistant import make_target
from .test_prefix_cache import PART, bits, branch, needs_gemma4, same_bits, small_llama, words  # noqa: F401

TEMPLATE = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"


@pytest.fixture
def start(tmp_path, monkeypatch):
    """ Starts a server's engine on the same model and folder again and again. """
    monkeypatch.setattr(prefix_cache, "PART", PART)
    monkeypatch.setattr(engine_module, "PART", PART)
    monkeypatch.setattr(prompt_disk, "LEAVE_FREE", 0)
    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "100 MB")
    monkeypatch.setattr(registry, "prompts_dir", lambda hf_id=None: str(tmp_path / "prompts"))
    model = small_llama(tmp_path / "model")

    def begin(folder=model, **more):
        engine = engine_module.Engine(folder, **{**dict(
            dtype=torch.float32, batching=False, compiled=False, chat_template=TEMPLATE, prompts_dir=str(tmp_path / "prompts" / "one")), **more})
        engine.read = []
        engine.model.register_forward_pre_hook(
            lambda module, args, kwargs: engine.read.append(kwargs["input_ids"].shape[1]), with_kwargs=True)
        return engine
    begin.folder = tmp_path / "prompts" / "one"
    begin.model = model
    return begin


def ask(engine, system, *talk, owner="a"):
    engine.read.clear()
    messages = [dict(role="system", content=system)] if system else []
    messages += [dict(role=role, content=text) for role, text in zip(("user", "assistant") * 9, talk)]
    answer = "".join(engine(messages, prefix_owner=owner, temperature=0.0, max_new_tokens=6))
    for thread in threading.enumerate():
        if thread.name == "gemstone-prompt-disk":
            thread.join()
    return answer


def files(start):
    return sorted(start.folder.glob("*")) if start.folder.exists() else []


def test_after_a_start_the_beginning_is_read_from_disk_with_the_same_bits(start, monkeypatch):
    engine = start()
    system, one, two, new = (words(engine, count, seed) for seed, count in enumerate((120, 40, 40, 40)))
    ask(engine, system, one)
    assert not files(start)
    ask(engine, system, two)
    assert len(files(start)) == 1

    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "0")
    cold = start()
    want, read_cold, bits_cold = ask(cold, system, new), sum(cold.read), bits(cold)
    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "100 MB")
    warm = start()
    assert ask(warm, system, new) == want
    assert sum(warm.read) <= read_cold - 6 * PART
    assert same_bits(bits_cold, bits(warm))
    assert ask(warm, system, new, want, one)  # the talk goes on
    assert len(files(start)) == 1


def test_only_what_comes_before_the_talk_is_written(start):
    engine = start()
    system, same = words(engine, 70, 1), words(engine, 150, 2)
    written = []
    disk = engine._prefixes.disk
    real, disk.write = disk.write, lambda owner, compiled, ids, *rest: written.append(ids) or real(owner, compiled, ids, *rest)
    ask(engine, system, same + " " + words(engine, 30, 3))
    ask(engine, system, same + " " + words(engine, 30, 4))  # the questions begin the same, which is no reason to write them
    before = len(engine.tokenizer(f"system {system} user ", add_special_tokens=False)["input_ids"])
    assert len(written) == 1 and before - PART - 2 <= len(written[0]) <= before


def test_what_one_talk_had_is_not_written(start):
    engine = start()
    system, question, more = words(engine, 120, 1), words(engine, 20, 2), words(engine, 20, 3)
    answer = ask(engine, system, question)
    ask(engine, system, question, answer, more)
    ask(engine, system, question)
    assert not files(start)
    ask(engine, system, more, owner="b")  # two clients with one talk each
    assert not files(start)


def test_a_prompt_without_instructions_is_not_written(start):
    engine = start()
    text = words(engine, 200, 1)
    ask(engine, None, text + " one")
    ask(engine, None, text + " two")
    assert not files(start)


def test_another_client_or_model_does_not_find_it(start, tmp_path):
    engine = start()
    system = words(engine, 120, 1)
    for seed in (2, 3):
        ask(engine, system, words(engine, 20, seed))
    whole = None
    for other, owner in ((start(), "b"), (start(folder=small_llama(tmp_path / "again")), "a")):
        ask(other, system, words(engine, 20, 5), owner=owner)
        assert other.read[0] == PART and (whole is None or sum(other.read) == whole)
        whole = sum(other.read)
    same = start()
    ask(same, system, words(engine, 20, 5))
    assert sum(same.read) < whole


@pytest.mark.parametrize("harm", ["cut", "changed", "empty", "foreign"])
def test_a_damaged_file_is_deleted_and_the_answer_is_the_same(start, harm):
    engine = start()
    system, question = words(engine, 120, 1), words(engine, 20, 5)
    for seed in (2, 3):
        ask(engine, system, words(engine, 20, seed))
    want = ask(engine, system, question)
    file, = files(start)
    data = bytearray(file.read_bytes())
    if harm == "changed":
        data[len(data) // 2] ^= 1
    file.write_bytes({"cut": data[:-40], "changed": data, "empty": b"", "foreign": b"x" * 5000}[harm])
    again = start()
    assert ask(again, system, question) == want
    assert not files(start)


def test_files_are_the_users_alone(start):
    engine = start()
    system = words(engine, 120, 1)
    for seed in (2, 3):
        ask(engine, system, words(engine, 20, seed))
    file, = files(start)
    if os.name == "posix":
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
        assert stat.S_IMODE(file.parent.stat().st_mode) == 0o700
    data = file.read_bytes()
    assert system.encode()[:20] not in data and file.stem not in data.decode("latin-1")


def test_files_nobody_used_for_thirty_days_are_deleted_at_a_start(start):
    engine = start()
    for first in (1, 11):
        for seed in (2, 3):
            ask(engine, words(engine, 120, first), words(engine, 20, seed))
    old, new = files(start)
    cut, busy = start.folder / "writing-abc", start.folder / "writing-now"
    for one in (cut, busy):
        one.write_bytes(b"cut off")
    os.utime(cut, (time.time() - 7200,) * 2)
    other = start.folder.parent / "two" / "old.kv"  # of a model nobody loads any more
    other.parent.mkdir()
    other.write_bytes(b"x")
    os.utime(other, (time.time() - 31 * 24 * 3600,) * 2)
    os.utime(old, (time.time() - 31 * 24 * 3600,) * 2)
    os.utime(new, (time.time() - 29 * 24 * 3600,) * 2)
    start()
    assert files(start) == sorted([new, busy]) and not other.exists()


def test_the_limit_holds_for_all_models_and_the_longest_unused_goes_first(start, monkeypatch):
    engine = start()
    for first in (1, 11):
        for seed in (2, 3):
            ask(engine, words(engine, 120, first), words(engine, 20, seed))
    one, two = files(start)
    other = start.folder.parent / "two" / "old.kv"
    other.parent.mkdir()
    other.write_bytes(b"x" * 1000)
    os.utime(other, (time.time() - 50,) * 2)
    os.utime(one, (time.time() - 100,) * 2)
    size = two.stat().st_size
    engine._prefixes.disk.limit = lambda: 2 * size + 1000
    for seed in (2, 3):
        ask(engine, words(engine, 120, 21), words(engine, 20, seed))
    assert one not in files(start) and two in files(start) and len(files(start)) == 2 and other.exists()
    engine._prefixes.disk.limit = lambda: size - 1
    for seed in (2, 3):
        ask(engine, words(engine, 120, 31), words(engine, 20, seed))
    assert two in files(start) and len(files(start)) == 2  # one that is too large is not written and pushes nothing out


def test_nothing_is_written_on_a_disk_that_is_nearly_full(start, monkeypatch):
    monkeypatch.setattr(prompt_disk, "LEAVE_FREE", 10 ** 18)
    engine = start()
    for seed in (2, 3):
        ask(engine, words(engine, 120, 1), words(engine, 20, seed))
    assert not files(start)


def test_a_model_with_a_sliding_window_answers_the_same(needs_gemma4, start, tmp_path, monkeypatch):  # noqa: F811
    folder = make_target(tmp_path / "gemma")
    engine = start(folder=folder)
    window = engine.model.config.get_text_config().sliding_window
    system = words(engine, max(2 * PART, window - 60), 1)
    for seed in (2, 3):
        ask(engine, system, words(engine, 5, seed))
    question = words(engine, 5, 4)
    warm = ask(start(folder=folder), system, question)
    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "0")
    assert ask(start(folder=folder), system, question) == warm


def test_of_a_sliding_layer_only_the_window_at_the_end_is_written(needs_gemma4, start, tmp_path, monkeypatch):  # noqa: F811
    """ Going on from the end of the file gives the answer and the bits of reading everything; parting earlier reads anew. """
    folder = make_target(tmp_path / "gemma")

    def gemma():
        engine = start(folder=folder, compiled=True)
        if engine._compiled is None:
            pytest.skip("only torchnative keeps more than the window")
        assert engine._compiled.torchnative_compile["background"].wait(120)
        engine.held, take = [], engine._prefixes.take
        engine._prefixes.take = lambda *a: engine.held.append(take(*a)) or engine.held[-1]
        return engine

    engine = gemma()
    window = engine.model.config.get_text_config().sliding_window
    system = words(engine, window + 6 * PART, 1)
    earlier = engine.tokenizer.decode(engine.tokenizer(system, add_special_tokens=False)["input_ids"][:window + 2 * PART])
    first, second, new = (words(engine, 3 * PART, seed) for seed in (2, 3, 4))
    ask(engine, system, first)
    ask(engine, system, second)
    file, = files(start)
    whole = sum(node.memory_bytes for node in branch(engine._prefixes)[:engine.held[-1][1] // PART])
    assert file.stat().st_size < 0.8 * whole

    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "0")
    want = []
    for text in (system, earlier):
        cold = gemma()
        want.append((ask(cold, text, new), bits(cold)))
        more = ask(cold, text, new, want[-1][0], first)
        want[-1] += (more, bits(cold))
    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "100 MB")

    warm = gemma()
    assert ask(warm, system, new) == want[0][0]
    held = warm.held[-1][1]
    assert held > window
    layers = len(bits(warm)) // len(branch(warm._prefixes))
    after = (held // PART - warm._prefixes.window_parts) * layers
    assert same_bits(bits(warm)[after:], want[0][1][after:]) and not same_bits(bits(warm), want[0][1])
    assert ask(warm, system, new, want[0][0], first) == want[0][2]
    assert same_bits(bits(warm)[after:], want[0][3][after:])
    # What parts before the end of the file cannot use it. It reads everything, and then those parts are whole again.
    assert ask(warm, earlier, new) == want[1][0]
    assert warm.held[-1][1] == 0 and same_bits(bits(warm), want[1][1])
    assert ask(warm, earlier, new, want[1][0], first) == want[1][2]
    assert warm.held[-1][1] > window and same_bits(bits(warm), want[1][3])
    assert ask(warm, system, new) == want[0][0]


def test_a_file_that_does_not_fit_the_memory_is_read_once(start):
    engine = start()
    system = words(engine, 120, 1)
    for seed in (2, 3):
        ask(engine, system, words(engine, 20, seed))
    other = start()
    other._prefixes.budget = 1000
    read, disk = [], other._prefixes.disk
    real, disk.read = disk.read, lambda path: read.append(path) or real(path)
    for seed in (4, 5):
        ask(other, system, words(other, 20, seed))
    assert len(read) == 1


def test_the_app_turns_it_off_and_on_while_a_model_is_loaded(start, monkeypatch):
    from fastapi.testclient import TestClient
    from api.src.main import server

    client = TestClient(server.app, base_url="http://127.0.0.1")
    engine = start()
    system = words(engine, 120, 1)
    questions = iter(words(engine, 20, seed) for seed in range(2, 20))
    for _ in range(2):
        ask(engine, system, next(questions))
    file, = files(start)
    assert client.get("/api/prompts").json() == {"on": True, "available": True, "bytes": file.stat().st_size}
    assert client.delete("/api/prompts").json() == {"on": True, "available": True, "bytes": 0}
    ask(engine, system, next(questions))
    assert len(files(start)) == 1  # it is still on, and the same instructions are written again

    assert client.put("/api/prompts", json={"on": False}).json() == {"on": False, "available": True, "bytes": 0}
    ask(engine, system, next(questions))
    ask(start(), system, next(questions))
    assert not files(start)
    assert client.put("/api/prompts", json={"on": True}).json() == {"on": True, "available": True, "bytes": 0}
    ask(engine, system, next(questions))
    assert len(files(start)) == 1

    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "0")
    with client:  # a start with 0 deletes what is there
        assert client.get("/api/prompts").json() == {"on": False, "available": False, "bytes": 0}


def test_it_is_on_only_where_nobody_else_reaches_the_server(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "prompts_dir", lambda hf_id=None: str(tmp_path))
    monkeypatch.delenv("GEMSTONE_PROMPT_DISK", raising=False)
    monkeypatch.delenv("GEMSTONE_BOUND_HOST", raising=False)
    assert settings.prompt_disk() == 0  # it is not known where the server listens
    for host, on in (("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("192.168.0.4", False)):
        monkeypatch.setenv("GEMSTONE_BOUND_HOST", "")
        security.note_bind(host)
        assert (settings.prompt_disk() > 0) is on, host
    security.note_bind("127.0.0.1")
    monkeypatch.setattr(registry, "on_phone", lambda: True)
    assert settings.prompt_disk() == 0
    monkeypatch.setattr(registry, "on_phone", lambda: False)
    monkeypatch.setenv("GEMSTONE_PROMPT_DISK", "0")
    assert settings.prompt_disk() == 0


def test_deleting_all_takes_only_these_files(tmp_path):
    for name in ("a/x.kv", "b/y.kv", "b/writing-1", "b/notes.txt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"12345")
    assert prompt_disk.delete_all(str(tmp_path)) == 15
    assert [one.name for one in tmp_path.rglob("*") if one.is_file()] == ["notes.txt"]
    assert prompt_disk.delete_all(str(tmp_path / "nowhere")) == 0
