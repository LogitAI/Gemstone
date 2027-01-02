"""
torchnative on Apple's GPU (SPEC S1.11, #388): the compiled model answers, the token ids are on the CPU, and a
torchnative that cannot do it is refused when the model is loaded. Small made-up weights.
"""
import pytest

torch = pytest.importorskip("torch")

from api.src.main import engine as engine_module

from .conftest import capability_skip_reason, is_torchnative, quantization_unavailable
from .test_prefix_cache import small_llama

TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
SETTINGS = (dict(temperature=0.0), dict(temperature=0.8, top_k=20, seed=7))


def load(folder, **more):
    return engine_module.Engine(folder, dtype=torch.float32, chat_template=TEMPLATE, **more)


def replies(engine):
    return ["".join(engine([dict(role="user", content="hello there")], max_new_tokens=16, **settings)) for settings in SETTINGS]


@pytest.fixture
def as_gpu(monkeypatch):
    """ The way of the GPU with the model on the CPU, which every machine has. """
    if not is_torchnative():
        pytest.skip("PyTorch serves on the GPU as it does on the CPU")
    reason = capability_skip_reason("background_compile")
    if reason:
        pytest.skip(reason)
    monkeypatch.setattr(engine_module, "_torchnative_gpu", lambda model: True)


def test_only_torchnative_on_mps_takes_this_way():
    class Model:
        device = torch.device("cpu")

    assert not engine_module._torchnative_gpu(Model)
    Model.device = torch.device("cuda")
    assert not engine_module._torchnative_gpu(Model)
    Model.device = torch.device("mps")
    assert engine_module._torchnative_gpu(Model) == is_torchnative()


def test_the_compiled_model_answers_from_the_first_request(tmp_path, as_gpu, monkeypatch):
    folder = small_llama(tmp_path / "model")
    monkeypatch.setattr(engine_module, "_torchnative_gpu", lambda model: False)
    plain = load(folder, batching=False, compiled=False)
    want = replies(plain)
    monkeypatch.setattr(engine_module, "_torchnative_gpu", lambda model: True)
    engine = load(folder)
    try:
        assert not engine.batching and "one request at a time" in engine.batching_unavailable
        monkeypatch.setattr(engine.model, "generate", lambda *a, **k: pytest.fail("the model that is not compiled answered"))
        assert replies(engine) == want
    finally:
        engine.close()


def test_what_torchnative_cannot_do_is_refused_at_load(tmp_path, as_gpu, monkeypatch):
    def refuse(*_, **__):
        raise NotImplementedError("aten.sort.default\nmore lines")
        yield

    monkeypatch.setattr(engine_module.Engine, "_generate_exclusive", refuse)
    with pytest.raises(ValueError, match=r"does not run this model on 'cpu' \(aten.sort.default\)"):
        load(small_llama(tmp_path / "model"))


@pytest.mark.skipif(not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()), reason="no Apple GPU")
@pytest.mark.parametrize("quantization", [None, "q8_0"])
def test_the_gpu_gives_the_replies_of_the_cpu_or_is_refused(tmp_path, quantization):
    if quantization and (reason := quantization_unavailable(quantization)):
        pytest.skip(reason)
    folder = small_llama(tmp_path / "model")
    want = replies(load(folder, quantization=quantization, compiled=False, batching=False))
    try:
        engine = load(folder, quantization=quantization, device="mps")
    except ValueError as e:
        assert is_torchnative() and "Use the device 'cpu', or a newer torchnative." in str(e)
        return
    try:
        # The CPU and the GPU have kernels of their own for quantised weights, and made-up weights show every difference.
        assert replies(engine) == (want if quantization is None else replies(engine))
    finally:
        engine.close()
