"""
The serving engine (SPEC S1.11): one transformers-based engine, streaming, seeded sampling,
cancellation (#35), and the exclusive path, which runs one `generate` at a time (#36).
Concurrent batched requests are covered by `test_batching.py` (S1.12).
"""
import threading
import time

import pytest

from api.tests.conftest import CHAT_TEMPLATE


MESSAGES = [{"role": "user", "content": "The capital of France is"}]
GREEDY = dict(temperature=0, max_new_tokens=16)


def generate(engine, **kwargs):
    return "".join(engine(MESSAGES, **{**GREEDY, **kwargs}))


def test_streams_text_in_several_chunks(engine):
    chunks = list(engine(MESSAGES, **GREEDY))

    assert len(chunks) > 1
    assert "".join(chunks).strip()


def test_greedy_output_equals_transformers_generate(engine):
    tokenizer = engine.tokenizer
    prompt = tokenizer.apply_chat_template(
        MESSAGES, chat_template=CHAT_TEMPLATE, add_generation_prompt=True, tokenize=False
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(engine.model.device)
    output = engine.model.generate(**inputs, max_new_tokens=16, do_sample=False)
    expected = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    assert generate(engine) == expected


def test_same_seed_gives_same_sample(engine):
    first = generate(engine, temperature=1.0, seed=7)
    second = generate(engine, temperature=1.0, seed=7)

    assert first == second


def test_seeded_exclusive_sample_reproduces_without_the_global_rng(engine, monkeypatch):
    # FT7 (#182): the exclusive path draws from the request's own seed, never from torch's
    # process-wide RNG, which another engine or thread may be using at the same time.
    import torch

    monkeypatch.setattr(engine, "_batcher", None)  # every request takes the exclusive path
    sampled = dict(temperature=1.0, top_p=0.9, top_k=50, typical_p=0.9, repeat_penalty=1.1, seed=7)

    torch.manual_seed(0)
    before = torch.get_rng_state()
    first = generate(engine, **sampled)
    assert torch.equal(torch.get_rng_state(), before), "the exclusive path used the global torch RNG"

    torch.manual_seed(12345)  # someone else reseeds the global RNG in between
    second = generate(engine, **sampled)

    assert first.strip() and first == second


def test_unbatchable_requests_run_one_at_a_time_and_match_sequential(engine, monkeypatch):
    # Extra `generate` keyword arguments (here `min_new_tokens`) take the exclusive path, which
    # runs one `generate` at a time with no batched request alongside it.
    unbatchable = dict(min_new_tokens=16)
    expected = generate(engine, **unbatchable)

    active = 0
    peak = 0
    counter = threading.Lock()
    original = engine.model.generate

    def tracked_generate(*args, **kwargs):
        nonlocal active, peak
        with counter:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.2)  # widen the window in which an overlap would show
            return original(*args, **kwargs)
        finally:
            with counter:
                active -= 1

    monkeypatch.setattr(engine, "_compiled", None)  # answers by its own `generate`, once its graphs are ready
    monkeypatch.setattr(engine.model, "generate", tracked_generate)

    results = [None, None]
    errors = []

    def run(i):
        try:
            results[i] = generate(engine, **unbatchable)
        except Exception as e:  # surfaced below
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)

    assert not errors
    assert results == [expected, expected]
    assert peak == 1


def test_cancel_stops_generation_early(engine):
    cancel = threading.Event()
    chunks = []
    for chunk in engine(MESSAGES, temperature=0, max_new_tokens=200, min_new_tokens=200, cancel=cancel):
        chunks.append(chunk)
        cancel.set()

    generated = engine.tokenizer("".join(chunks), add_special_tokens=False)["input_ids"]
    assert len(generated) < 100


def test_abandoned_stream_releases_the_model(engine):
    stream = engine(MESSAGES, temperature=0, max_new_tokens=200, min_new_tokens=200)
    next(stream)
    stream.close()

    finished = threading.Event()
    threading.Thread(target=lambda: (generate(engine), finished.set()), daemon=True).start()

    assert finished.wait(timeout=60)


@pytest.mark.real_model
def test_a_load_logs_the_device_dtype_and_format(caplog):
    """ #282: on the RTX 4050 run the server log never said where the model ran. Every load logs one
    INFO line on `gemstone.engine` (the logger `configure_logging` prints) naming the weights' device. """
    import logging

    import torch

    from api.src.main.engine import Engine
    from api.tests.conftest import ALLOW_DOWNLOAD, TEST_DEVICE, TEST_MODEL

    caplog.set_level(logging.INFO, logger="gemstone")
    loaded = Engine(TEST_MODEL, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE,
                    local_files_only=not ALLOW_DOWNLOAD, batching=False)
    try:
        device = str(next(loaded.model.parameters()).device)
        lines = [r.getMessage() for r in caplog.records if r.name == "gemstone.engine" and r.levelno == logging.INFO]
        assert any(TEST_MODEL in line and f"device {device}" in line and "float32" in line
                   and "batching off" in line for line in lines), lines
    finally:
        loaded.close()


@pytest.mark.real_model
def test_a_load_logs_the_time_of_each_phase(caplog):
    """ #284: a warm first load on an RTX 4050 took 17.5 s and the code alone cannot say where. The load
    line gives the total and the seconds of each phase: import, tokenizer, weights, the move to the
    device, batching. """
    import logging
    import re

    import torch

    from api.src.main.engine import Engine
    from api.tests.conftest import ALLOW_DOWNLOAD, TEST_DEVICE, TEST_MODEL

    caplog.set_level(logging.INFO, logger="gemstone")
    loaded = Engine(TEST_MODEL, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE,
                    local_files_only=not ALLOW_DOWNLOAD, batching=False)
    try:
        lines = [r.getMessage() for r in caplog.records if r.name == "gemstone.engine" and TEST_MODEL in r.getMessage()]
        seconds = r"\d+\.\d+s"
        pattern = (rf"in {seconds}: import {seconds}, tokenizer {seconds}, weights {seconds}, "
                   rf"to {re.escape(TEST_DEVICE)} {seconds}, batching {seconds}")
        assert any(re.search(pattern, line) for line in lines), lines
    finally:
        loaded.close()

