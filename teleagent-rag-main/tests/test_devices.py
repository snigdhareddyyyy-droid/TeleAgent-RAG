"""Device and model-loading decisions tested without downloading weights."""

from types import SimpleNamespace

import pytest

from teleagent_rag.devices import generation_precision, resolve_device


def capabilities(cuda=False, mps=False, count=2):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, device_count=lambda: count),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


@pytest.mark.parametrize("cuda,mps,expected", [
    (True, True, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_auto_device_order(cuda, mps, expected):
    assert resolve_device("auto", torch_module=capabilities(cuda, mps)) == expected


def test_cpu_preference_and_explicit_choices():
    mac = capabilities(mps=True)
    assert resolve_device("auto", prefer_mps=False, torch_module=mac) == "cpu"
    assert resolve_device("mps", prefer_mps=False, torch_module=mac) == "mps"
    assert resolve_device("cpu", torch_module=mac) == "cpu"
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda", torch_module=mac)
    with pytest.raises(RuntimeError, match="MPS was requested"):
        resolve_device("mps", torch_module=capabilities())
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("cuda:2", torch_module=capabilities(cuda=True))
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("gpu", torch_module=mac)


@pytest.mark.parametrize("device,quantize,expected", [
    ("cuda", True, "nf4"), ("cuda:1", True, "nf4"), ("cuda", False, "float16"),
    ("mps", True, "float16"), ("mps", False, "float16"), ("cpu", True, "float32"),
])
def test_generation_precision(device, quantize, expected):
    assert generation_precision(device, quantize) == expected


@pytest.mark.parametrize("device,precision", [
    ("cpu", "float32"), ("mps", "float16"), ("cuda", "nf4"), ("cuda:1", "nf4"),
])
def test_generation_loader_uses_selected_backend(monkeypatch, device, precision):
    from teleagent_rag.agents import generation_agent as module

    calls = {}
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1,
                                convert_tokens_to_ids=lambda token: 2)
    model = SimpleNamespace(
        eval=lambda: None,
        to=lambda target: calls.update(moved=target) or model,
    )

    def load_model(name, **kwargs):
        calls["kwargs"] = kwargs
        return model

    def quantization_config(**kwargs):
        calls["quantization"] = kwargs
        return "mock NF4 configuration"

    monkeypatch.setattr(module, "resolve_device", lambda requested: device)
    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(module, "BitsAndBytesConfig", quantization_config)
    agent = module.GenerationAgent(model_name="mock", device=device)
    assert agent.device == device
    assert agent.precision == precision
    if precision == "nf4":
        assert calls["quantization"]["bnb_4bit_quant_type"] == "nf4"
        assert calls["kwargs"]["device_map"] == {"": 1 if device == "cuda:1" else 0}
        assert "moved" not in calls
    else:
        assert "quantization" not in calls
        assert calls["moved"] == device
        assert calls["kwargs"]["torch_dtype"] == getattr(module.torch, precision)


def test_embedder_supports_new_and_legacy_dimension_api(monkeypatch):
    from teleagent_rag.ingestion import embedder as module

    monkeypatch.setattr(module, "resolve_device", lambda device: "mps")
    for method in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        model = SimpleNamespace(**{method: lambda: 1024})
        calls = []

        def load(name, device):
            calls.append(device)
            return model

        monkeypatch.setattr(module, "SentenceTransformer", load)
        assert module.Embedder("mock", device="auto").dim == 1024
        assert calls == ["mps"]
