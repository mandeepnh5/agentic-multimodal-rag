"""One-time NLTK data download for `unstructured`'s PDF partitioning.

Downloads use normal certificate verification (Python on Windows trusts the
Windows certificate store). After the first successful run the data is cached
and the pipeline works fully offline.
"""

from __future__ import annotations

_REQUIRED = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]

_DONE = False


def ensure_nltk_data() -> None:
    """Download required NLTK resources once (idempotent, cached)."""
    global _DONE
    if _DONE:
        return

    import nltk

    missing = []
    for resource, pkg in _REQUIRED:
        try:
            nltk.data.find(resource)
        except LookupError:
            missing.append(pkg)

    if not missing:
        _DONE = True
        return

    # download() returns False instead of raising, so check it: after a failure
    # (e.g. no internet) the next file should try again.
    results = [nltk.download(pkg, quiet=True) for pkg in missing]
    _DONE = all(results)
