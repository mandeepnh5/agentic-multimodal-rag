import pytest
import json

import config


def test_modality_for():
    assert config.modality_for(".PDF") == "pdf"
    assert config.modality_for(".mp3") == "audio"
    assert config.modality_for(".mp4") == "video"
    assert config.modality_for(".png") == "image"
    assert config.modality_for(".txt") == "text"
    assert config.modality_for(".xyz") is None


def test_get_helpers(monkeypatch):
    monkeypatch.setenv("X_INT", "7")
    monkeypatch.setenv("X_FLOAT", "1.5")
    monkeypatch.setenv("X_BOOL", "yes")
    monkeypatch.setenv("X_BAD_INT", "nope")
    assert config._get_int("X_INT", 0) == 7
    assert config._get_float("X_FLOAT", 0.0) == 1.5
    assert config._get_bool("X_BOOL", False) is True
    assert config._get_int("X_BAD_INT", 3) == 3  # fallback on ValueError
    assert config._get_bool("X_MISSING", True) is True


def test_check_reports(monkeypatch, capsys):
    # ffmpeg/tesseract present; ollama reachable with both models; tavily ok.
    monkeypatch.setattr(config.shutil, "which", lambda name: rf"C:\tools\{name}.exe")
    payload = json.dumps({"models": [{"name": "qwen2.5:3b"}, {"name": "nomic-embed-text"}]})

    class FakeResp:
        def read(self): return payload.encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-abc")
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResp())
    assert config.check() is True
    assert "All hard requirements met" in capsys.readouterr().out


def test_check_ollama_unreachable(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    import urllib.error
    import urllib.request

    def boom(*a, **k):
        raise urllib.error.URLError("down")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert config.check(verbose=False) is False


# ── Windows-specific behaviour ────────────────────────────────────────────────

def test_parse_env_value():
    assert config._parse_env_value(" qwen2.5:3b     # generation model") == "qwen2.5:3b"
    assert config._parse_env_value("      # blank, only a comment") == ""
    assert config._parse_env_value('"keep # this"  # not this') == "keep # this"
    assert config._parse_env_value("'quoted'") == "quoted"
    assert config._parse_env_value("abc#def") == "abc#def"  # no space => not a comment
    assert config._parse_env_value('"unterminated') == '"unterminated'


def test_load_dotenv_handles_bom_crlf_and_comments(monkeypatch, tmp_path):
    parsed = {}
    monkeypatch.setattr(config.os, "environ", parsed)
    env = tmp_path / ".env"
    env.write_bytes(b"\xef\xbb\xbfX_FIRST=one\r\n# comment\r\nX_FLAG=1   # on\r\n")
    config._load_dotenv(env)
    assert parsed == {"X_FIRST": "one", "X_FLAG": "1"}


def test_env_example_values_are_clean(monkeypatch):
    """Copying .env.example to .env must not leak comments into settings."""
    parsed = {}
    monkeypatch.setattr(config.os, "environ", parsed)
    config._load_dotenv(config.PROJECT_ROOT / ".env.example")
    assert parsed["OLLAMA_MODEL"] == "qwen2.5:3b"
    assert parsed["OLLAMA_BASE_URL"] == "http://127.0.0.1:11434"
    assert parsed["USE_RERANKER"] == "1"
    assert parsed["TAVILY_API_KEY"] == ""
    assert not any("#" in v for v in parsed.values())


def test_missing_binary_hint_uses_winget(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    ok, msg = config._check_binary("tesseract")
    assert ok is False
    assert "winget install -e --id UB-Mannheim.TesseractOCR" in msg


def test_ensure_tesseract_on_path_finds_default_install(monkeypatch, tmp_path):
    folder = tmp_path / "Tesseract-OCR"
    folder.mkdir()
    (folder / "tesseract.exe").write_bytes(b"")
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    monkeypatch.setenv("PATH", "start")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    config.ensure_tesseract_on_path()
    assert config.os.environ["PATH"] == "start" + config.os.pathsep + str(folder)


def test_ensure_tesseract_on_path_leaves_path_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", "start")
    monkeypatch.setattr(config.shutil, "which", lambda name: "found")
    config.ensure_tesseract_on_path()      # already available
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    for base in ("ProgramFiles", "LOCALAPPDATA", "ProgramFiles(x86)"):
        monkeypatch.setenv(base, str(tmp_path))
    config.ensure_tesseract_on_path()      # not installed anywhere
    assert config.os.environ["PATH"] == "start"


def test_use_utf8_output_allows_symbols_on_cp1252(monkeypatch):
    import io

    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252")
    with monkeypatch.context() as m:
        m.setattr(config.sys, "stdout", out)
        m.setattr(config.sys, "stderr", object())  # no reconfigure() => skipped
        config.use_utf8_output()
    out.write("✅")
    out.flush()
    assert raw.getvalue().decode("utf-8") == "✅"


def test_blank_bool_uses_default(monkeypatch):
    monkeypatch.setenv("X_BLANK", "")
    assert config._get_bool("X_BLANK", True) is True
    assert config._get_bool("X_BLANK", False) is False


def test_check_requires_the_exact_model_size(monkeypatch):
    import io
    import urllib.request

    payload = json.dumps({"models": [{"name": "qwen2.5:0.5b"},
                                     {"name": "nomic-embed-text:latest"}]}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload))
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setattr(config, "EMBED_MODEL", "nomic-embed-text")
    ok = {label: passed for label, passed, _ in config._check_ollama()}
    assert ok["model qwen2.5:3b"] is False
    assert ok["model nomic-embed-text"] is True


def test_telemetry_is_off_by_default():
    assert config.os.environ["ANONYMIZED_TELEMETRY"] == "False"


def test_thresholds_follow_the_search_mode(monkeypatch):
    for name in ("SUFFICIENCY_TAU_HIGH", "RELEVANCE_FLOOR"):
        monkeypatch.delenv(name, raising=False)
    try:
        config.apply_score_thresholds(True)
        assert (config.SUFFICIENCY_TAU_HIGH, config.RELEVANCE_FLOOR) == (0.40, 0.05)
        config.apply_score_thresholds(False)
        assert (config.SUFFICIENCY_TAU_HIGH, config.RELEVANCE_FLOOR) == (0.55, 0.0)
        monkeypatch.setenv("SUFFICIENCY_TAU_HIGH", "0.9")
        config.apply_score_thresholds(True)
        assert config.SUFFICIENCY_TAU_HIGH == 0.9
    finally:
        monkeypatch.delenv("SUFFICIENCY_TAU_HIGH", raising=False)
        config.apply_score_thresholds(config.USE_RERANKER)


def test_env_example_leaves_thresholds_to_the_code(monkeypatch):
    parsed = {}
    monkeypatch.setattr(config.os, "environ", parsed)
    config._load_dotenv(config.PROJECT_ROOT / ".env.example")
    assert not any(k.startswith(("SUFFICIENCY_", "CONFIDENCE_TAU")) for k in parsed)


@pytest.mark.parametrize("name,ok", [("knowledge_base", True), ("kb1", True),
                                     ("t", False), ("bad name", False), ("_x_", False)])
def test_collection_name_check(name, ok):
    assert (config.collection_name_problem(name) is None) is ok
