"""Load downloaded models from the local cache without contacting Hugging Face.

Loading normally checks huggingface.co for updates on every load. Offline, each
failed check waits for a timeout: loading the reranker took up to two minutes.
"""

from __future__ import annotations


def load_cached_first(factory, *args, **kwargs):
    """Build a model from the local cache; download it only if it isn't there yet."""
    try:
        return factory(*args, local_files_only=True, **kwargs)
    except Exception:
        return factory(*args, **kwargs)
