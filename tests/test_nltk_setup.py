import sys
import types

import src.nltk_setup as N


def test_all_present_no_download(monkeypatch):
    monkeypatch.setattr(N, "_DONE", False)
    fake_nltk = types.SimpleNamespace(
        data=types.SimpleNamespace(find=lambda r: True),
        download=lambda pkg, quiet=True: (_ for _ in ()).throw(AssertionError("should not download")))
    monkeypatch.setitem(sys.modules, "nltk", fake_nltk)
    N.ensure_nltk_data()
    assert N._DONE is True


def test_missing_triggers_download(monkeypatch):
    monkeypatch.setattr(N, "_DONE", False)
    downloaded = []

    def find(resource):
        raise LookupError(resource)

    fake_nltk = types.SimpleNamespace(
        data=types.SimpleNamespace(find=find),
        download=lambda pkg, quiet=True: downloaded.append(pkg) or True)
    monkeypatch.setitem(sys.modules, "nltk", fake_nltk)
    N.ensure_nltk_data()
    assert "punkt_tab" in downloaded
    assert "averaged_perceptron_tagger_eng" in downloaded


def test_idempotent_when_done(monkeypatch):
    monkeypatch.setattr(N, "_DONE", True)
    # Should return immediately without importing nltk.
    monkeypatch.setitem(sys.modules, "nltk", None)
    N.ensure_nltk_data()


def test_failed_download_is_retried_next_time(monkeypatch):
    monkeypatch.setattr(N, "_DONE", False)

    def find(resource):
        raise LookupError(resource)
    monkeypatch.setitem(sys.modules, "nltk", types.SimpleNamespace(
        data=types.SimpleNamespace(find=find), download=lambda pkg, quiet=True: False))
    N.ensure_nltk_data()
    assert N._DONE is False
