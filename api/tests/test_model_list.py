"""
The model list holds only chat-capable causal LMs, and a pull without loadable weights fails
(SPEC S1.2, S1.14, issue #119).

A temp Hugging Face cache and a fake Hub; no network, no model. The cache paths of
`huggingface_hub` bind at import, so both `constants` and `_cache_manager` are patched.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.src.main import registry as registry_module
from api.src.main import server
from api.src.main.registry import AliasStore, HFStore, Registry, UnsupportedModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHA = "b" * 40


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.utils import _cache_manager as cache_manager

    home = ROOT / ".tmp" / f"model-list-{uuid.uuid4().hex}"
    cache = home / "hub"
    cache.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(home))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(cache_manager, "HF_HUB_CACHE", str(cache))
    state = SimpleNamespace(cache=cache, repo_files={}, fetched=[], infos=0)

    class Api:
        def model_info(self, repo_id, files_metadata=False, **_):
            state.infos += 1
            files = state.repo_files[repo_id]
            return SimpleNamespace(sha=SHA, siblings=[SimpleNamespace(rfilename=n, size=len(b)) for n, b in files.items()])

    def hf_hub_download(repo_id, filename, revision=None, **_):
        state.fetched.append((repo_id, filename))
        write(state, repo_id, {filename: state.repo_files[repo_id][filename]})

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    yield state
    shutil.rmtree(home, ignore_errors=True)


def write(hub, repo_id, files):
    folder = hub.cache / ("models--" + repo_id.replace("/", "--"))
    for name, data in files.items():
        blob = folder / "blobs" / f"{abs(hash((repo_id, name)))}"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(data)
        link = folder / "snapshots" / SHA / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(os.path.relpath(blob, link.parent))
    (folder / "refs").mkdir(exist_ok=True)
    (folder / "refs" / "main").write_text(SHA)


def safetensors(n=1):
    raw = json.dumps({"w": {"dtype": "F32", "shape": [n], "data_offsets": [0, 4 * n]}}).encode()
    return len(raw).to_bytes(8, "little") + raw + b"\0" * (4 * n)


def cached(hub, repo_id, config):
    write(hub, repo_id, {"config.json": json.dumps(config).encode(), "model.safetensors": safetensors()})


CAUSAL = [{"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
          {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2"},
          {"model_type": "qwen3"}]  # no architectures: the model type decides
NOT_CAUSAL = [{"architectures": ["BertForMaskedLM"], "model_type": "bert"},
              {"architectures": ["ViTForImageClassification"], "model_type": "vit"},
              {"model_type": "vit"}, {}]


@pytest.mark.parametrize("config", CAUSAL)
def test_causal_lm_repos_are_listed(hub, config):
    cached(hub, "someone/lm", config)
    assert [m.hf_id for m in HFStore().list()] == ["someone/lm"]


def test_a_list_does_not_wait_for_torch(hub):
    """ E4B's config.json has no `architectures`: the table of model types is read, not imported with all of torch. """
    cached(hub, "someone/lm", {"model_type": "gemma4_text"})
    code = ("import sys; from api.src.main.registry import HFStore; "
            f"print([m.hf_id for m in HFStore({str(hub.cache)!r}).list()], 'torch' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.stdout.split("\n")[0] == "['someone/lm'] False", done.stderr


@pytest.mark.parametrize("readable", [True, False])
def test_the_table_of_model_types_is_that_of_transformers(monkeypatch, readable):
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    if not readable:
        monkeypatch.setattr(registry_module.importlib.util, "find_spec", lambda name: None)
    registry_module._causal_lm_types.cache_clear()
    assert registry_module._causal_lm_types() == frozenset(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
    registry_module._causal_lm_types.cache_clear()


@pytest.mark.parametrize("config", NOT_CAUSAL)
def test_other_repos_are_not_listed(hub, config):
    cached(hub, "someone/other", config)
    assert HFStore().list() == []


def test_registry_models_hides_other_repos_but_keeps_catalogue_and_aliases(hub):
    cached(hub, "someone/lm", CAUSAL[0])
    cached(hub, "google/bert", NOT_CAUSAL[0])
    aliases = AliasStore(None)
    aliases.set("mine:latest", {"from": "someone/lm"})
    aliases.set("bert-copy:latest", {"from": "google/bert"})
    reg = Registry(loader=lambda hf_id: None, store=HFStore(), aliases=aliases)
    ids = [m["id"] for m in reg.models()]
    assert "someone/lm" in ids and "mine:latest" in ids and "qwen3" in ids and "default" in ids
    assert "google/bert" not in ids and "bert-copy:latest" not in ids
    downloaded = {m["id"]: m.get("downloaded") for m in reg.models()}
    assert downloaded["someone/lm"] is True and downloaded["qwen3"] is False
    assert downloaded["mine:latest"] is None, "a derived model has no weights of its own"


E4B = "google/gemma-4-E4B-it-qat-mobile-transformers"


@pytest.mark.parametrize("memory, enough", [(7_442_744 * 1024, True), (6_000_000_000, False), (None, True)])
def test_an_offer_has_its_size_and_whether_the_device_has_the_memory(hub, monkeypatch, memory, enough):
    monkeypatch.setattr(registry_module, "device_memory", lambda: memory)
    reg = Registry(loader=lambda hf_id: None, store=HFStore(), aliases=AliasStore(None))
    monkeypatch.setattr(registry_module, "registry", reg)
    with TestClient(server.app) as c:
        [offer] = c.get("/api/offers").json()
        assert E4B not in c.get("/api/models").json()
    assert offer["hf_id"] == E4B and offer["enough_memory"] is enough
    assert offer["download_size"] == 3_557_294_507 and offer["memory"] > offer["download_size"]
    assert not registry_module.in_catalogue(E4B), "a first use would download it"

    cached(hub, E4B, CAUSAL[0])
    assert reg.offers() == []


@pytest.mark.parametrize("platform", ["darwin", "android", "ios"])
@pytest.mark.parametrize("size, on_phones", [("E4B", True), ("E2B", False)])
def test_of_gemma_4_only_e4b_drafts_on_phones(hub, monkeypatch, platform, size, on_phones):
    monkeypatch.setattr(registry_module.sys, "platform", platform)
    drafts, target = on_phones or platform == "darwin", f"google/gemma-4-{size}-it-qat-mobile-transformers"
    cached(hub, f"google/gemma-4-{size}-it-assistant", CAUSAL[0])
    reg = Registry(loader=lambda hf_id: None, store=HFStore(), aliases=AliasStore(None))
    assert bool(reg.assistants(target)) is drafts
    assert bool(registry_module.assistant_options(target, reg.store, "auto")) is drafts


def test_api_models_and_tags_hide_other_repos(hub, monkeypatch):
    cached(hub, "someone/lm", CAUSAL[0])
    cached(hub, "google/bert", NOT_CAUSAL[0])
    reg = Registry(loader=lambda hf_id: None, store=HFStore(), aliases=AliasStore(None))
    monkeypatch.setattr(registry_module, "registry", reg)
    with TestClient(server.app) as c:
        assert "someone/lm" in c.get("/api/models").json() and "google/bert" not in c.get("/api/models").json()
        assert "google/bert" not in [m["id"] for m in c.get("/v1/models").json()["data"]]
        assert [m["name"] for m in c.get("/api/tags").json()["models"]] == ["someone/lm"]


def test_listing_does_not_reread_safetensors_headers_per_call(hub, monkeypatch):
    cached(hub, "someone/lm", CAUSAL[0])
    calls = []
    real = registry_module.safetensors_stats
    monkeypatch.setattr(registry_module, "safetensors_stats", lambda path, *more: calls.append(path) or real(path, *more))
    store = HFStore()
    store.list(), store.list(), store.list()
    assert len(calls) == 1


# -- pull ------------------------------------------------------------------------------------------

def test_pull_of_a_repo_without_safetensors_fails_before_downloading(hub):
    hub.repo_files["someone/bin-only"] = {"config.json": b"{}", "pytorch_model.bin": b"x", "model.gguf": b"y"}
    with pytest.raises(UnsupportedModel, match="safetensors"):
        HFStore().download("someone/bin-only")
    assert hub.fetched == []


def test_pull_endpoint_reports_a_repo_without_weights(hub, monkeypatch):
    hub.repo_files["someone/bin-only"] = {"config.json": b"{}", "pytorch_model.bin": b"x"}
    reg = Registry(loader=lambda hf_id: None, store=HFStore(), aliases=AliasStore(None))
    monkeypatch.setattr(registry_module, "registry", reg)
    with TestClient(server.app) as c:
        r = c.post("/api/pull", json={"model": "someone/bin-only", "stream": False})
        assert r.status_code == 400 and "safetensors" in r.json()["error"]
        lines = [json.loads(l) for l in c.post("/api/pull", json={"model": "someone/bin-only"}).text.splitlines() if l]
        assert "safetensors" in lines[-1]["error"] and lines[-1].get("status") != "success"
    assert hub.fetched == [] and HFStore().list() == []


def test_pull_of_a_safetensors_repo_still_works(hub):
    hub.repo_files["someone/lm"] = {"config.json": b'{"architectures": ["LlamaForCausalLM"]}',
                                    "model.safetensors": safetensors()}
    HFStore().download("someone/lm")
    assert [m.hf_id for m in HFStore().list()] == ["someone/lm"]
