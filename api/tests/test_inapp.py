"""
The in-app entry point (SPEC S3.1, #42; S3.2, #190): what the client's `InAppEngine` calls through
Python Multiplatform. It lists only the models stored on the device, streams a chat in the WebSocket
protocol (S1.4) ending with `<EOS>`, releases the model lease however the stream ends, and never
downloads. A fake store and engine stand in for the Hugging Face cache and the model.
"""
import pytest

from api.src.main import inapp
from api.src.main.registry import Registry
from api.tests.test_ollama_api import QWEN, SMOL, FakeEngine, FakeStore


@pytest.fixture(autouse=True)
def reset():
    yield
    inapp.reset()


@pytest.fixture
def setup():
    engines = {}

    def loader(hf_id):
        engines[hf_id] = FakeEngine(hf_id, ["Hello", " there", "!"])
        return engines[hf_id]

    store = FakeStore(QWEN)  # only Qwen3-0.6B is on the device
    return dict(registry=Registry(loader=loader, store=store, max_loaded=1), store=store, engines=engines)


def active(reg):
    return sum(m["active"] for m in reg.loaded())


def test_models_are_the_ones_stored_on_the_device(setup):
    models = inapp.models(setup["registry"])

    assert models, "a model in the local store is listed"
    assert {m["hf_id"] for m in models} == {QWEN}
    assert all(m["id"] and m["model_name"] and m["model_description"] for m in models)


def test_a_chat_streams_the_websocket_frames_and_ends_with_eos(setup):
    reg = setup["registry"]
    history = [{"role": "user", "content": "Earlier"}, {"role": "assistant", "content": "Before"}]

    frames = list(inapp.chat(QWEN, history, "Hi", registry=reg))

    assert frames[-1] == "<EOS>"
    assert "".join(frames[:-1]) == "Hello there!"
    sent = setup["engines"][QWEN].calls[0]["messages"]
    assert [m["content"] for m in sent if m["role"] in ("user", "assistant")][-3:] == ["Earlier", "Before", "Hi"]
    assert active(reg) == 0, "the lease is released after the stream ends"


def said(call):
    """ What the engine was given: the time, which is the last system message, and the session's KV cache. """
    return [m["content"] for m in call["messages"] if m["role"] == "system"][-1], call["session_kv"]


def test_a_conversation_keeps_its_time_and_its_kv_cache_from_one_message_to_the_next(setup):
    reg = setup["registry"]
    history = []
    for message in ("Hi", "And then?", "Why?"):
        reply = "".join(list(inapp.chat(QWEN, history, message, registry=reg))[:-1])
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]

    first, *later = [said(call) for call in setup["engines"][QWEN].calls]
    assert first[1] is not None
    assert all(system == first[0] and kv is first[1] for system, kv in later)


@pytest.mark.parametrize("history", [[], [{"role": "user", "content": "Another"}, {"role": "assistant", "content": "One"}]])
def test_another_conversation_starts_afresh_and_the_last_ones_session_is_closed(setup, history, monkeypatch):
    from api.src.main.settings import Session

    times = iter(("Monday. ", "Tuesday. "))
    monkeypatch.setattr(inapp, "time_prefix", lambda created: next(times))
    reg = setup["registry"]
    list(inapp.chat(QWEN, [], "Hi", registry=reg))
    last = inapp._talk["id"]
    list(inapp.chat(QWEN, history, "Hello", registry=reg))

    (one, held), (two, other) = [said(call) for call in setup["engines"][QWEN].calls]
    assert one != two
    assert held is other  # the system prompt and the tools are in it
    with pytest.raises(ValueError):
        Session.close(last)


def test_conversations_begin_with_the_same_messages_up_to_the_time():
    from api.src.main.harness import ChatHistory

    one, two = [ChatHistory(time_prefix=time).create_prompt("You are kind.", "Hi") for time in ("Monday. ", "Tuesday. ")]
    assert [m["role"] for m in one] == ["system", "system", "user"]
    assert one[0] == two[0] == {"role": "system", "content": "You are kind."}
    assert [m["content"] for m in (one[1], two[1])] == ["Monday. ", "Tuesday. "]
    assert [m["role"] for m in ChatHistory(time_prefix="Now. ").create_prompt("", "Hi")] == ["system", "user"]


def test_a_stream_closed_early_releases_the_lease(setup):
    reg = setup["registry"]
    stream = inapp.chat(QWEN, [], "Hi", registry=reg)

    assert next(stream) == "Hello"
    assert active(reg) == 1
    stream.close()  # the app stopped reading: the user cancelled
    assert active(reg) == 0


def test_a_prepared_model_is_loaded_free_and_used_by_the_first_message(setup):
    reg = setup["registry"]
    prepared = inapp.models(registry=reg)[0]["id"]
    inapp.prepare(prepared, registry=reg)
    assert not active(reg)
    (resident,) = reg._residents.values()
    list(inapp.chat(prepared, [], "Hi", registry=reg))
    assert list(reg._residents.values()) == [resident]
    assert not inapp.prepare("someone/not-here", registry=reg) and len(reg._residents) == 1

    # Released only while it is idle
    reply = inapp.chat(prepared, [], "Hi", registry=reg)
    next(reply)
    assert not inapp.release_memory(registry=reg) and active(reg)
    reply.close()
    assert inapp.release_memory(registry=reg) and not reg._residents


def test_a_model_is_prepared_only_where_the_memory_is_there_and_no_message_waits(setup, monkeypatch):
    from api.src.main import registry as registry_module

    reg, first, other = setup["registry"], QWEN, "someone/other"
    setup["store"].models[other] = FakeStore._entry(other)
    needed = registry_module.estimate_memory(reg.store.get(first))
    assert needed > 0
    monkeypatch.setattr(registry_module, "available_memory", lambda: needed - 1)
    assert not inapp.prepare(first, registry=reg)
    monkeypatch.setattr(registry_module, "available_memory", lambda: needed)
    offer = registry_module.Offer(first, "", "", 1, 1000)
    monkeypatch.setattr(registry_module, "OFFERS", (offer,))
    monkeypatch.setattr(registry_module, "device_memory", lambda: 999)
    assert not inapp.prepare(first, registry=reg)
    assert not reg._residents
    monkeypatch.setattr(registry_module, "device_memory", lambda: 1000)
    monkeypatch.setattr(registry_module, "available_memory", lambda: None)

    reply = inapp.chat(other, [], "Hi", registry=reg)
    next(reply)
    assert not inapp.prepare(first, registry=reg)
    reply.close()
    assert inapp.prepare(first, registry=reg)


def test_a_model_not_on_the_device_is_refused_and_not_downloaded(setup):
    with pytest.raises(LookupError):
        list(inapp.chat(SMOL, [], "Hi", registry=setup["registry"]))

    assert setup["store"].downloads == []
    assert setup["engines"] == {}


def test_pull_downloads_into_the_configured_store_and_the_model_is_then_listed(setup):
    reg, store = setup["registry"], setup["store"]
    assert SMOL not in {m["hf_id"] for m in inapp.models(reg)}

    def download(hf_id):  # the fake store's download: no network
        store.downloads.append(hf_id)
        store.models[hf_id] = store._entry(hf_id)

    store.download = download
    inapp.pull(SMOL, registry=reg)

    assert store.downloads == [SMOL]
    assert SMOL in {m["hf_id"] for m in inapp.models(reg)}


def test_pull_of_an_unknown_model_raises_lookup_error(setup):
    store = setup["store"]

    def download(hf_id):
        raise LookupError(f"model '{hf_id}' not found on the Hugging Face Hub")

    store.download = download
    with pytest.raises(LookupError):
        inapp.pull("nobody/does-not-exist", registry=setup["registry"])


def test_pull_steps_report_the_files_and_delete_removes_the_model(setup):
    reg, store = setup["registry"], setup["store"]
    store.files[SMOL] = [("config.json", 10), ("model.safetensors", 300)]

    assert inapp.pull_plan(SMOL, registry=reg) == dict(
        model=SMOL, size=310, download_size=310, free_space=1000, downloaded=False)
    steps = list(inapp.pull_steps(SMOL, registry=reg))
    assert steps[-1] == dict(status="pulling model.safetensors", digest="model.safetensors", total=300, completed=300)
    assert SMOL in {m["hf_id"] for m in inapp.models(reg)}

    inapp.delete(SMOL, registry=reg)
    assert SMOL not in {m["hf_id"] for m in inapp.models(reg)}
    with pytest.raises(LookupError):
        inapp.delete(SMOL, registry=reg)


E4B, DRAFTER = "google/gemma-4-E4B-it-qat-mobile-transformers", "google/gemma-4-E4B-it-assistant"


@pytest.fixture
def phone(monkeypatch):
    from api.src.main import registry as registry_module

    monkeypatch.setattr(registry_module, "on_phone", lambda: True)
    store = FakeStore(QWEN)
    store.files.update({E4B: [("model.safetensors", 500)], DRAFTER: [("model.safetensors", 100)]})
    return Registry(loader=lambda hf_id: FakeEngine(hf_id, []), store=store, speculation="auto")


def test_on_a_phone_e4b_brings_its_drafter_and_takes_it_along(phone):
    [offer], [alone] = inapp.offers(phone), phone.offers()
    assert offer["download_size"] == alone["download_size"] + phone.assistants(E4B)[0]["download_size"]
    plan = inapp.pull_plan(E4B, registry=phone)
    assert plan["size"] == plan["download_size"] == 500 + phone.assistants(E4B)[0]["download_size"]

    last = {event["digest"]: event["completed"] for event in inapp.pull_steps(E4B, registry=phone)}
    assert last == {"model.safetensors": 500, f"{DRAFTER}/model.safetensors": 100}
    assert phone.store.get(DRAFTER) is not None

    inapp.delete(E4B, registry=phone)
    assert phone.store.get(DRAFTER) is None and phone.store.get(QWEN) is not None


def test_e4b_is_pulled_also_when_its_drafter_cannot_be(phone, caplog, monkeypatch):
    download = phone.store.download_iter
    monkeypatch.setattr(phone.store, "download_iter", lambda hf_id: download("nobody/does-not-exist" if hf_id == DRAFTER else hf_id))
    assert inapp.pull(E4B, registry=phone) == E4B
    assert phone.store.get(E4B) is not None and phone.store.get(DRAFTER) is None
    assert "without its drafter" in caplog.text


def test_with_drafting_off_or_on_a_computer_a_model_comes_alone(phone, monkeypatch):
    from api.src.main import registry as registry_module

    phone._speculation = "off"
    assert {event["digest"] for event in inapp.pull_steps(E4B, registry=phone)} == {"model.safetensors"}
    phone._speculation = "auto"
    monkeypatch.setattr(registry_module, "on_phone", lambda: False)
    inapp.delete(E4B, registry=phone)
    assert {event["digest"] for event in inapp.pull_steps(E4B, registry=phone)} == {"model.safetensors"}


def test_the_time_a_conversation_names_is_one_short_line():
    from datetime import datetime, timedelta, timezone
    from api.src.main.harness import time_prefix

    now = datetime(2026, 12, 27, 22, 52, 46, 688791, tzinfo=timezone(timedelta(hours=9), "KST"))
    text, here = time_prefix(now), now.astimezone()  # in the zone of the machine the test runs on
    assert text.startswith(f"The user's local time is {here:%Y-%m-%d %H:%M} ") and "688791" not in text
    named = text[text.rindex("UTC") + 3:text.index(")")]
    assert datetime.strptime(f"{here:%Y-%m-%d %H:%M} {named}", "%Y-%m-%d %H:%M %z") == now.replace(second=0, microsecond=0)
