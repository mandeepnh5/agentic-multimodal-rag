import sys
import types

import pytest

from src import loaders
from src.errors import IngestError
from src.loaders import pdf_loader


# ── dispatcher ────────────────────────────────────────────────────────────────

def test_load_any_unsupported():
    with pytest.raises(IngestError):
        loaders.load_any("file.xyz")


def test_load_any_dispatch(monkeypatch):
    monkeypatch.setattr("src.loaders.pdf_loader.load_pdf", lambda p: ["PDF"])
    monkeypatch.setattr("src.loaders.image_loader.load_image", lambda p: ["IMG"])
    monkeypatch.setattr("src.loaders.audio_loader.load_audio", lambda p: ["AUD"])
    monkeypatch.setattr("src.loaders.video_loader.load_video", lambda p: ["VID"])
    assert loaders.load_any("a.pdf") == ["PDF"]
    assert loaders.load_any("a.txt") == ["PDF"]
    assert loaders.load_any("a.png") == ["IMG"]
    assert loaders.load_any("a.mp3") == ["AUD"]
    assert loaders.load_any("a.mp4") == ["VID"]


# ── pdf table helpers ───────────────────────────────────────────────────────────

def test_looks_like_real_table():
    good = [["Name", "Price"], ["A", "1"], ["B", "2"]]
    assert pdf_loader._looks_like_real_table(good)
    too_few = [["Name", "Price"], ["A", "1"]]
    assert not pdf_loader._looks_like_real_table(too_few)
    prose = [["A very long sentence that is clearly narrative text not a header cell", "x"],
             ["a", "b"], ["c", "d"]]
    assert not pdf_loader._looks_like_real_table(prose)
    sparse = [["H1", "H2"], ["", ""], ["", ""]]
    assert not pdf_loader._looks_like_real_table(sparse)


def test_table_to_markdown_escapes_pipes():
    md = pdf_loader._table_to_markdown([["a|b", "c"], ["d", "e"]])
    assert "a\\|b" in md and md.count("|") > 4


def test_row_to_fact():
    assert pdf_loader._row_to_fact(["Name", "Price"], ["SR-7", "100"]) == "Name: SR-7; Price: 100"
    assert pdf_loader._row_to_fact(["Name"], [None]) is None


# ── pdf/text loading (mocked unstructured) ──────────────────────────────────────

def _fake_element(text, category="NarrativeText", page=1):
    meta = types.SimpleNamespace(page_number=page)
    return types.SimpleNamespace(text=text, category=category, metadata=meta)


def test_load_text_file(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)

    def fake_partition_text(filename):
        return [_fake_element("Aurora was founded in 2019.", "NarrativeText", None),
                _fake_element("Page footer", "Footer", None)]

    monkeypatch.setitem(sys.modules, "unstructured.partition.text",
                        types.SimpleNamespace(partition_text=fake_partition_text))

    class FakeChunk:
        def __init__(self, text):
            self.text = text
            self.category = "CompositeElement"
            self.metadata = types.SimpleNamespace(page_number=None)

    monkeypatch.setitem(sys.modules, "unstructured.chunking.title",
                        types.SimpleNamespace(chunk_by_title=lambda els, **k: [FakeChunk(e.text) for e in els]))

    f = tmp_path / "doc.txt"
    f.write_text("ignored; partition is mocked")
    docs = pdf_loader.load_pdf(str(f))
    # Footer dropped -> only the narrative chunk remains.
    assert len(docs) == 1
    assert "Aurora" in docs[0].page_content
    assert docs[0].metadata["modality"] == "text"


def test_load_pdf_unsupported_ext():
    with pytest.raises(IngestError):
        pdf_loader.load_pdf("x.docx")


def test_load_pdf_missing_file():
    with pytest.raises(IngestError):
        pdf_loader.load_pdf(r"C:\nonexistent\file.pdf")


# ── image loader (mocked pytesseract) ────────────────────────────────────────────

def test_load_image_ocr(monkeypatch, tmp_path):
    from PIL import Image

    img_path = tmp_path / "sign.png"
    Image.new("RGB", (40, 20), "white").save(img_path)
    monkeypatch.setitem(sys.modules, "pytesseract",
                        types.SimpleNamespace(
                            image_to_string=lambda im, lang="eng": "WiFi: AuroraGuest2024",
                            TesseractNotFoundError=RuntimeError))
    from src.loaders import image_loader
    docs = image_loader.load_image(str(img_path))
    assert len(docs) == 1
    assert "AuroraGuest2024" in docs[0].page_content
    assert docs[0].metadata["category"] == "OCR"


def test_load_image_empty_ocr_returns_nothing(monkeypatch, tmp_path):
    from PIL import Image

    img_path = tmp_path / "blank.png"
    Image.new("RGB", (10, 10), "white").save(img_path)
    monkeypatch.setitem(sys.modules, "pytesseract",
                        types.SimpleNamespace(image_to_string=lambda im, lang="eng": "   ",
                                              TesseractNotFoundError=RuntimeError))
    from src.loaders import image_loader
    assert image_loader.load_image(str(img_path)) == []


def test_load_image_corrupt(monkeypatch, tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    from src.loaders import image_loader
    with pytest.raises(IngestError):
        image_loader.load_image(str(bad))


# ── audio loader (mocked faster-whisper) ──────────────────────────────────────────

def _stub_whisper(monkeypatch, segments):
    class FakeModel:
        def __init__(self, *a, **k): pass
        def transcribe(self, path, **k):
            seg_objs = [types.SimpleNamespace(text=t, start=s, end=e) for t, s, e in segments]
            return seg_objs, types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeModel))
    from src.loaders import audio_loader
    audio_loader.release_model()
    return audio_loader


def test_load_audio_segments(monkeypatch, tmp_path):
    al = _stub_whisper(monkeypatch, [("hello world", 0.0, 2.5), ("  ", 2.5, 3.0),
                                     ("second part", 3.0, 6.0)])
    f = tmp_path / "a.wav"
    f.write_bytes(b"RIFF")
    docs = al.load_audio(str(f))
    assert len(docs) == 2  # blank segment dropped
    assert docs[0].metadata["t_start"] == 0.0
    assert docs[0].metadata["category"] == "Transcript"


def test_load_audio_no_speech(monkeypatch, tmp_path):
    al = _stub_whisper(monkeypatch, [])
    f = tmp_path / "a.wav"
    f.write_bytes(b"RIFF")
    with pytest.raises(IngestError):
        al.load_audio(str(f))


# ── video loader (mocked ffmpeg/subprocess) ───────────────────────────────────────

def test_probe_duration(monkeypatch):
    from src.loaders import video_loader

    monkeypatch.setattr(video_loader.shutil, "which", lambda n: r"C:\tools\ffprobe.exe")
    monkeypatch.setattr(video_loader.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(stdout="12.5\n", returncode=0))
    assert video_loader._probe_duration(__import__("pathlib").Path("v.mp4")) == 12.5


def test_load_video_requires_ffmpeg(monkeypatch, tmp_path):
    from src.loaders import video_loader

    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(video_loader.shutil, "which", lambda n: None)
    with pytest.raises(IngestError):
        video_loader.load_video(str(f))


def test_load_video_transcript_and_frame(monkeypatch, tmp_path):
    from src.loaders import video_loader

    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(video_loader.shutil, "which", lambda n: rf"C:\tools\{n}.exe")
    monkeypatch.setattr(video_loader, "_extract_audio", lambda v, w: w.write_bytes(b"RIFF"))
    monkeypatch.setattr(video_loader, "transcribe",
                        lambda p, m=None: [{"text": "the SR-7 robot demo", "start": 0.0, "end": 4.0}])
    monkeypatch.setattr(video_loader, "_probe_duration", lambda v: 20.0)
    monkeypatch.setattr(video_loader, "_sample_frame", lambda v, t, o: True)
    monkeypatch.setattr(video_loader, "ocr_image", lambda img: "slide: payload 85kg")
    docs = video_loader.load_video(str(f))
    cats = {d.metadata["category"] for d in docs}
    assert "Transcript" in cats and "FrameText" in cats
