from src.model_cache import load_cached_first


def test_uses_the_local_cache_first():
    calls = []

    def factory(name, **kwargs):
        calls.append(kwargs)
        return name

    assert load_cached_first(factory, "model", device="cpu") == "model"
    assert calls == [{"local_files_only": True, "device": "cpu"}]


def test_downloads_when_not_cached():
    calls = []

    def factory(name, **kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise OSError("not in the cache")
        return name

    assert load_cached_first(factory, "model") == "model"
    assert calls == [{"local_files_only": True}, {}]
