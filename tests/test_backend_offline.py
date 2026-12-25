"""HFBackend decode rules on tiny random models: no download, no network."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from kvcanary.backends import hf
from kvcanary.compressors.base import KVCompressor
from kvcanary.compressors.full import FullCache
from kvcanary.compressors.snapkv import SnapKVCompressor
from kvcanary.compressors.streamingllm import StreamingLLMCompressor


class _Tok:
    eos_token_id = None
    pad_token = "x"

    def __call__(self, text, return_tensors=None):
        ids = torch.tensor([[ord(ch) % 64 for ch in text]])
        enc = transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
        return enc

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class _Lossless(KVCompressor):
    """Takes the compressed path but drops nothing."""
    family = "evict"


@pytest.fixture
def backend(monkeypatch):
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, attn_implementation="eager"))
    model.generation_config.eos_token_id = None
    monkeypatch.setattr(hf, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _: _Tok()))
    monkeypatch.setattr(hf, "AutoModelForCausalLM",
                        SimpleNamespace(from_pretrained=lambda *a, **k: model))
    return hf.HFBackend("tiny")


PROMPT = "the quick brown fox jumps over the lazy dog"


def test_baseline_and_lossless_cache_decode_identically(backend):
    # Qwen2.5 ships repetition_penalty > 1; it must not apply to the baseline alone.
    backend.model.generation_config.repetition_penalty = 1.5
    full = backend.generate(PROMPT, FullCache(1.0), max_new_tokens=24)
    lossless = backend.generate(PROMPT, _Lossless(1.0), max_new_tokens=24)
    assert full.text == lossless.text


@pytest.mark.parametrize("comp", [StreamingLLMCompressor(0.25), SnapKVCompressor(0.25)])
def test_tokens_after_eviction_keep_their_true_positions(backend, comp):
    seen = []
    backend.model.model.rotary_emb.register_forward_pre_hook(
        lambda _m, args, kwargs: seen.append(kwargs["position_ids"][0].tolist()), with_kwargs=True)
    n = len(PROMPT)
    backend.generate(PROMPT, comp, max_new_tokens=3)
    assert seen == [list(range(n)), [n], [n + 1]]
    seen.clear()
    backend.score(PROMPT, comp)
    assert seen == [list(range(n // 2)), list(range(n // 2, n))]


def test_stops_on_every_eos_of_the_checkpoint(backend):
    first = int(backend.generate(PROMPT, FullCache(1.0), max_new_tokens=1).text)
    backend.model.generation_config.eos_token_id = [63 - first, first]
    assert backend.generate(PROMPT, StreamingLLMCompressor(0.5), max_new_tokens=8).n_tokens == 1
