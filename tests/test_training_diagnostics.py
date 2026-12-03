from types import SimpleNamespace

import pytest

from backend.core.config import TrainerBackendConfig
from backend.services.trainer.ai_toolkit import AiToolkitTrainer
from backend.services.trainer.ai_toolkit_bootstrap import configure_cache


@pytest.mark.parametrize("line,expected", [
    ("Loading checkpoint shards: 100%|xxx| 3/3 [00:00]", None),
    ("Caching text embeddings to disk: 100%|xxx| 22/22 [00:25]", None),
    ("Loading weights: 100%|xxx| 1000/1000 [00:00]", None),
    ("[HEARTBEAT] no_output=100s", None),
    ("little_C_f50062: 0%| | 0/1000 [00:00]", 0),
    ("[2026-12-04T01:00:00+08:00] little_C_f50062: 25%|xxx| 250/1000 [00:25]", 25),
    ("little_C_f50062: 100%|xxx| 1000/1000 [00:25]", 99),
    ("little_C_f50062: 50%|xxx| 500/2000 [00:25]", None),
])
def test_training_progress_ignores_preparation(line, expected):
    assert AiToolkitTrainer(TrainerBackendConfig()).parse_progress(line, 1000) == expected


def test_cache_safeguards_are_process_local():
    events = []
    class Cache:
        def cache_text_embeddings(self):
            events.append("encode")
    mixins = SimpleNamespace(TEXT_EMBED_CACHE_BATCH=16, TextEmbeddingCachingMixin=Cache,
                             flush=lambda: events.append("flush"))
    torch = SimpleNamespace(no_grad=lambda: lambda fn: fn)
    configure_cache(mixins, torch)
    obj = Cache()
    obj.sd = SimpleNamespace(model_config=SimpleNamespace(low_vram=True),
                             set_device_state_preset=lambda state: events.append(state),
                             text_encoder_to=lambda device: events.append(device))
    obj.cache_text_embeddings()
    assert mixins.TEXT_EMBED_CACHE_BATCH == 1
    assert events == ["cache_text_encoder", "flush", "encode", "cpu", "flush"]


def test_unsupported_cache_api_fails_explicitly():
    with pytest.raises(RuntimeError, match="Unsupported ai-toolkit"):
        configure_cache(SimpleNamespace(), None)
