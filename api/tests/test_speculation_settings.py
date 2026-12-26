"""
Which model drafts for which, and when (SPEC S1.18, #307): the `off` / `on` / `auto` setting, the registry's
assistant models, their download size and their memory. Fake engines and stores, and the tiny random models of
test_dflash.py; no network.
"""
import time
from types import SimpleNamespace

import pytest

from api.src.main import engine as engine_module
from api.src.main import registry as registry_module
from api.src.main import inapp, settings
from api.src.main.registry import ASSISTANTS, estimate_memory
from api.tests.test_dflash import drafter_folder, run, target_folder, tiny  # noqa: F401  (fixtures)
from api.tests.test_inapp_config import RecordingEngine
from api.tests.test_model_list import cached, hub  # noqa: F401
from api.tests.test_multi_resident import client, make  # noqa: F401
from api.tests.test_ollama_api import QWEN, SMOL

TARGET = "Qwen/Qwen3-4B"
AUTOREGRESSIVE, DIFFUSION = (a.hf_id for a in ASSISTANTS[TARGET])


# -- the setting -----------------------------------------------------------------------------------

@pytest.mark.parametrize("value, mode", [(None, "off"), ("", "off"), (" ON ", "on"), ("auto", "auto")])
def test_the_setting(monkeypatch, value, mode):
    monkeypatch.delenv("GEMSTONE_SPECULATION", raising=False)
    if value is not None:
        monkeypatch.setenv("GEMSTONE_SPECULATION", value)
    assert settings.speculation() == mode


def test_a_malformed_setting_is_refused(monkeypatch, tiny, target_folder):  # noqa: F811
    monkeypatch.setenv("GEMSTONE_SPECULATION", "yes")
    with pytest.raises(ValueError, match="GEMSTONE_SPECULATION='yes'.*off, on or auto"):
        settings.speculation()
    with pytest.raises(ValueError, match="speculation='yes'"):
        inapp.configure(speculation="yes")
    with pytest.raises(ValueError, match="speculation must be one of off, on, auto"):
        engine_module.Engine(target_folder, speculation="yes")


# -- the registry ----------------------------------------------------------------------------------

@pytest.mark.parametrize("stored, chosen", [
    ([DIFFUSION, AUTOREGRESSIVE], AUTOREGRESSIVE), ([DIFFUSION], DIFFUSION), ([], None)])
def test_the_first_assistant_in_the_store_is_loaded(monkeypatch, capsys, stored, chosen):
    built = []

    class Recorder:
        def __init__(self, hf_id, **options):
            built.append(options)

    monkeypatch.setattr(engine_module, "Engine", Recorder)
    monkeypatch.setattr(registry_module, "HFStore", lambda: SimpleNamespace(get=lambda i: i if i in stored else None))
    for mode in ("off", "on"):
        monkeypatch.setenv("GEMSTONE_SPECULATION", mode)
        registry_module.load_engine(TARGET)
        registry_module.load_engine("someone/without-an-assistant")

    assert [o.get("assistant_model") for o in built] == [None, None, chosen, None]
    assert [o.get("speculation") for o in built] == [None, None, "on" if chosen else None, None]
    # Nothing is downloaded behind the user's back: the log names what to pull, and how large it is.
    said = capsys.readouterr().out
    assert (f"pull {AUTOREGRESSIVE} (1.5 GB)" in said) == (not stored) and "without-an-assistant" not in said


def test_the_app_passes_its_own_mode_and_store(hub, tmp_path):  # noqa: F811
    config = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
    cached(hub, DIFFUSION, config)  # in the default cache, not in the app's directory
    (tmp_path / "hub").mkdir()
    cached(SimpleNamespace(cache=tmp_path / "hub"), TARGET, config)
    try:
        for expected in (None, DIFFUSION):
            engines = RecordingEngine()
            inapp.configure(models_dir=str(tmp_path), speculation="auto", engine_class=engines)
            list(inapp.chat(TARGET, [], "Hello"))
            assert engines.built[0].get("assistant_model") == expected
            assert engines.built[0].get("speculation") == ("auto" if expected else None)
            cached(SimpleNamespace(cache=tmp_path / "hub"), DIFFUSION, {"architectures": ["DFlashDraftModel"]})
    finally:
        inapp.reset()


def test_the_model_list_shows_the_download_before_it_happens(make, client):  # noqa: F811
    s = make()
    s["store"].models[TARGET] = s["store"]._entry(TARGET)
    s["store"].models[AUTOREGRESSIVE] = s["store"]._entry(AUTOREGRESSIVE)

    models = client.get("/api/models").json()

    assert models[TARGET]["assistants"] == [
        dict(hf_id=AUTOREGRESSIVE, kind="autoregressive", download_size=1_519_182_365, downloaded=True),
        dict(hf_id=DIFFUSION, kind="diffusion", download_size=1_074_861_665, downloaded=False)]
    assert models[TARGET]["speculation"] == "off"
    assert not {"assistants", "speculation"} & set(models["qwen3"])
    assert s["store"].downloads == []


@pytest.mark.parametrize("mode, stays", [("off", True), ("on", False)])
def test_the_assistant_counts_in_the_memory_estimate(make, mode, stays):  # noqa: F811
    """ 100 loaded, 700 for the target and 300 for its assistant: only the target alone fits into 1,000. """
    s = make(estimates={SMOL: 100}, max_memory=1000, speculation=mode)
    for hf_id, size in ((TARGET, 700), (AUTOREGRESSIVE, 300)):
        s["store"].models[hf_id] = s["store"]._entry(hf_id)
        s["store"].models[hf_id].weight_bytes = size
    reg = s["registry"]
    reg.release(reg.acquire(SMOL))
    reg.release(reg.acquire(TARGET))

    assert (SMOL in {m["hf_id"] for m in reg.loaded()}) == stays
    assert next(m["size"] for m in reg.loaded() if m["hf_id"] == TARGET) == (700 if stays else 1000)
    assert estimate_memory(s["store"].get(TARGET)) == 700


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_a_drafter_that_comes_or_goes_reloads_its_target(make, client, mode):  # noqa: F811
    """ An engine gets its drafter when it loads. Other models, and every model while drafting is off, stay. """
    s = make(speculation=mode)
    s["store"].models[TARGET] = s["store"]._entry(TARGET)
    reg, stays = s["registry"], {SMOL, TARGET} if mode == "off" else {SMOL}

    def loaded_after(change):
        for hf_id in (SMOL, TARGET):
            reg.release(reg.acquire(hf_id))
        assert change().status_code == 200
        return {m["hf_id"] for m in reg.loaded()}

    pull = lambda stream: client.post("/api/pull", json={"model": DIFFUSION, "stream": stream})  # noqa: E731
    assert loaded_after(lambda: pull(True)) == stays
    assert loaded_after(lambda: pull(False)) == stays
    assert loaded_after(lambda: client.request("DELETE", "/api/delete", json={"model": DIFFUSION})) == stays
    assert s["store"].get(DIFFUSION) is None


def test_ps_reports_the_mode(make, client):  # noqa: F811
    s = make()
    client.post("/api/generate", json={"model": QWEN, "prompt": "Hi", "stream": False, "keep_alive": -1})
    ps = lambda: client.get("/api/ps").json()["models"][0]["details"].get("speculation")  # noqa: E731
    assert ps() is None
    s["engines"][QWEN][0].speculation = "auto"
    assert ps() == "auto"


# -- when a request drafts -------------------------------------------------------------------------

@pytest.fixture
def drafts(tiny, monkeypatch):  # noqa: F811
    """ `drafts(mode, **request)`: whether a request to the tiny engine went to its assistant model. """
    monkeypatch.setattr(tiny, "_speeds", engine_module._DraftSpeeds())
    calls = []
    hook = tiny._assistant_model.register_forward_hook(lambda *_: calls.append(1))

    def ask(mode, **request):
        monkeypatch.setattr(tiny, "speculation", mode)
        calls.clear()
        reply = run(tiny, "w3 w14 w15", monkeypatch, request.pop("draft", None), temperature=0, **request)
        ask.replies.add(reply[0])
        return bool(calls)
    ask.replies = set()
    yield ask
    hook.remove()


def test_the_mode_decides_unless_the_request_does(drafts):
    assert [drafts("off"), drafts("on")] == [False, True]
    assert [drafts("off", draft=True), drafts("on", draft=False)] == [True, False]
    assert len(drafts.replies) == 1


def test_a_request_with_options_for_generate_does_not_draft_by_itself(drafts):
    assert not drafts("on", num_beams=1)


def test_only_a_request_that_finds_the_model_free_drafts(tiny, drafts):  # noqa: F811
    import threading

    with tiny._gate.exclusive():
        worker = threading.Thread(target=lambda: answers.append(drafts("on")))
        answers = []
        worker.start()
        while tiny._gate.look()[0] == 0 or not tiny._gate._exclusive_waiting:
            time.sleep(0.01)
    worker.join()
    assert answers == [False]


def test_auto_times_a_reply_without_the_drafter_first(tiny, drafts):  # noqa: F811
    assert drafts("auto", max_new_tokens=8) is False  # too short to count
    assert tiny._speeds.plain() is None
    assert [drafts("auto"), drafts("auto")] == [False, True]
    assert tiny._speeds.plain() > 0


def test_auto_drafts_again_after_a_reply_it_slowed_down():
    speeds = engine_module._DraftSpeeds()
    speeds._plain = 10.0
    asked = lambda n: [speeds.drafting_is_next() for _ in range(n)]  # noqa: E731
    assert asked(32) == ([True] * 15 + [False]) * 2
    speeds._requests = 0
    speeds.drafted(True)
    assert asked(1) == [True]  # another text may do better
    speeds.drafted(True)
    assert asked(3) == [False, False, True]
    speeds.drafted(True)
    assert asked(7) == [False] * 6 + [True]
    speeds.drafted(False)
    speeds.drafted(True)
    assert asked(1) == [True]
    for _ in range(9):
        speeds.drafted(True)
    assert speeds._resting == 14


def test_a_reply_that_shared_the_model_is_not_timed():
    speeds = engine_module._DraftSpeeds()
    tokenizer = lambda text, **_: {"input_ids": text.split()}  # noqa: E731

    def chunks():
        for _ in range(40):
            time.sleep(0.001)
            yield "w "
    assert "".join(speeds.timed(chunks(), tokenizer, lambda: False)) == "w " * 40
    assert speeds.plain() is None
    list(speeds.timed(chunks(), tokenizer, lambda: True))
    assert 0 < speeds.plain() < 1000


def test_a_reply_is_given_up_only_when_it_is_slower(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(engine_module.time, "perf_counter", lambda: clock[0])
    for seconds, expected in ((0.15, None), (0.25, 26)):  # two tokens a block, against ten a second
        pace, at = engine_module._Pace(10.0), None
        clock[0] = 0.0
        for length in range(10, 60, 2):
            if pace.gives_up(length):
                assert at is None, "given up twice"
                at = length
            clock[0] += seconds
        assert (at, pace.gave_up, pace.known) == (expected, expected is not None, True)


def test_the_speeds_start_anew_with_the_compiled_model():
    speeds = engine_module._DraftSpeeds()
    speeds._plain = 10.0
    speeds.are_of(False)
    assert speeds.plain() == 10.0
    speeds.are_of(True)
    assert speeds.plain() is None and not speeds.drafting_is_next()
