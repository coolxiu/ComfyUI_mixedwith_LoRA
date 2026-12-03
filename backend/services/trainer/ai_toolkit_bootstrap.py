"""Process-local 16GB cache safeguards; never rewrites the ai-toolkit checkout."""
from pathlib import Path
import runpy
import sys


def configure_cache(mixins, torch):
    if not hasattr(mixins, "TEXT_EMBED_CACHE_BATCH"):
        raise RuntimeError("Unsupported ai-toolkit: missing TEXT_EMBED_CACHE_BATCH; verify cache API before training")
    mixins.TEXT_EMBED_CACHE_BATCH = 1
    original = mixins.TextEmbeddingCachingMixin.cache_text_embeddings

    @torch.no_grad()
    def cache_one_at_a_time(self):
        print("[CACHE] Text embeddings: batch=1, gradients disabled", flush=True)
        # Existing toolkit device preset offloads UNet/VAE while encoding text.
        self.sd.set_device_state_preset("cache_text_encoder")
        mixins.flush()
        try:
            return original(self)
        finally:
            if self.sd.model_config.low_vram:
                self.sd.text_encoder_to("cpu")
                mixins.flush()

    mixins.TextEmbeddingCachingMixin.cache_text_embeddings = cache_one_at_a_time


def main():
    repo = Path(sys.argv[1]).resolve()
    config = str(Path(sys.argv[2]).resolve())
    sys.path.insert(0, str(repo))
    import torch
    import toolkit.dataloader_mixins as mixins
    configure_cache(mixins, torch)
    sys.argv = [str(repo / "run.py"), config]
    runpy.run_path(str(repo / "run.py"), run_name="__main__")


if __name__ == "__main__":
    main()
