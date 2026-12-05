import sys
import types
from pathlib import Path

import pytest

from src.errors import IngestError
from src.loaders import pdf_loader


# ── pymupdf-backed table extraction ──────────────────────────────────────────────

class _FakeTable:
    def __init__(self, rows):
        self._rows = rows

    def extract(self):
        return self._rows


class _FakePage:
    def __init__(self, rows=None, text=""):
        self._rows = rows or []
        self._text = text

    def find_tables(self):
        return types.SimpleNamespace(tables=[_FakeTable(self._rows)] if self._rows else [])

    def get_text(self, *a, **k):
        return self._text

    def get_images(self):
        return []

    def get_pixmap(self, dpi=200):
        return types.SimpleNamespace(tobytes=lambda fmt: b"\x89PNG fake")


class _FakeDoc:
    def __init__(self, pages):
        self._pages = pages

    def __iter__(self):
        return iter(self._pages)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stub_pymupdf(monkeypatch, pages):
    monkeypatch.setitem(sys.modules, "pymupdf",
                        types.SimpleNamespace(open=lambda p: _FakeDoc(pages)))


def test_extract_tables_emits_markdown_and_rows(monkeypatch):
    rows = [["Item", "Price"], ["SR-7", "24500"], ["Monitor", "350"]]
    _stub_pymupdf(monkeypatch, [_FakePage(rows=rows)])
    out = pdf_loader._extract_tables(Path("x.pdf"), "x.pdf", 0)
    cats = [d.metadata["category"] for d in out]
    assert "Table" in cats
    assert cats.count("TableRow") == 2
    assert out[0].metadata["page"] == 1


def test_extract_tables_open_failure_returns_empty(monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf",
                        types.SimpleNamespace(open=lambda p: (_ for _ in ()).throw(OSError("bad"))))
    assert pdf_loader._extract_tables(Path("x.pdf"), "x.pdf", 0) == []


def test_ocr_scanned_pages(monkeypatch):
    _stub_pymupdf(monkeypatch, [_FakePage(text="")])  # empty text => scanned
    monkeypatch.setattr(pdf_loader, "ocr_image", lambda img: "scanned text content")
    # Stub PIL.Image.open used inside the fallback.
    monkeypatch.setitem(sys.modules, "PIL",
                        types.SimpleNamespace(Image=types.SimpleNamespace(open=lambda b: "IMG")))
    out = pdf_loader._ocr_scanned_pages(Path("x.pdf"), "x.pdf", 0)
    assert out and out[0].metadata["category"] == "OCR"


def test_load_pdf_full_path(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)
    monkeypatch.setattr(pdf_loader, "_check_pdf", lambda p: None)

    def fake_partition_pdf(filename, strategy=None, infer_table_structure=None):
        meta = types.SimpleNamespace(page_number=1)
        return [types.SimpleNamespace(text="SR-7 payload is 85 kg.",
                                      category="NarrativeText", metadata=meta)]

    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf",
                        types.SimpleNamespace(partition_pdf=fake_partition_pdf))

    class FakeChunk:
        def __init__(self, text):
            self.text = text
            self.category = "CompositeElement"
            self.metadata = types.SimpleNamespace(page_number=1)

    monkeypatch.setitem(sys.modules, "unstructured.chunking.title",
                        types.SimpleNamespace(chunk_by_title=lambda els, **k: [FakeChunk(e.text) for e in els]))
    monkeypatch.setattr(pdf_loader, "_extract_tables", lambda p, n, o: [])
    monkeypatch.setattr(pdf_loader, "_ocr_scanned_pages", lambda p, n, o: [])

    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF-1.4 fake")
    docs = pdf_loader.load_pdf(str(f))
    assert any("SR-7" in d.page_content for d in docs)
    assert docs[0].metadata["modality"] == "pdf"


def test_load_pdf_partition_error(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)
    monkeypatch.setattr(pdf_loader, "_check_pdf", lambda p: None)

    def boom(filename, strategy=None, infer_table_structure=None):
        raise RuntimeError("corrupt")

    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf",
                        types.SimpleNamespace(partition_pdf=boom))
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF fake")
    with pytest.raises(IngestError):
        pdf_loader.load_pdf(str(f))


def test_load_pdf_no_text_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)
    monkeypatch.setattr(pdf_loader, "_check_pdf", lambda p: None)
    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf",
                        types.SimpleNamespace(partition_pdf=lambda **k: []))
    monkeypatch.setitem(sys.modules, "unstructured.chunking.title",
                        types.SimpleNamespace(chunk_by_title=lambda els, **k: []))
    monkeypatch.setattr(pdf_loader, "_extract_tables", lambda p, n, o: [])
    monkeypatch.setattr(pdf_loader, "_ocr_scanned_pages", lambda p, n, o: [])
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF empty")
    with pytest.raises(IngestError):
        pdf_loader.load_pdf(str(f))


# ── video / audio internals ───────────────────────────────────────────────────────

def test_extract_audio_success_and_failure(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    monkeypatch.setattr(V.shutil, "which", lambda n: r"C:\tools\ffmpeg.exe")
    out = tmp_path / "a.wav"

    def ok(cmd, **kwargs):
        out.write_bytes(b"RIFF")
        return types.SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(V.subprocess, "run", ok)
    V._extract_audio(Path("v.mp4"), out)
    assert out.exists()

    def fail(cmd, **kwargs):
        return types.SimpleNamespace(returncode=1, stderr="ffmpeg error")
    monkeypatch.setattr(V.subprocess, "run", fail)
    with pytest.raises(IngestError):
        V._extract_audio(Path("v.mp4"), tmp_path / "missing.wav")


def test_sample_frame(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    out = tmp_path / "frame.png"

    def write_ok(cmd, **kwargs):
        out.write_bytes(b"PNGDATA")
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(V.subprocess, "run", write_ok)
    assert V._sample_frame(Path("v.mp4"), 0.0, out) is True


def test_probe_duration_no_ffprobe(monkeypatch):
    from src.loaders import video_loader as V
    monkeypatch.setattr(V.shutil, "which", lambda n: None)
    assert V._probe_duration(Path("v.mp4")) == 0.0


def test_load_video_no_content_raises(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(V.shutil, "which", lambda n: rf"C:\tools\{n}.exe")

    def audio_fails(v, w):
        raise IngestError("no audio")
    monkeypatch.setattr(V, "_extract_audio", audio_fails)
    monkeypatch.setattr(V, "_probe_duration", lambda v: 0.0)
    monkeypatch.setattr(V, "_sample_frame", lambda v, t, o: False)
    with pytest.raises(IngestError):
        V.load_video(str(f))


def test_audio_transcribe_error(monkeypatch, tmp_path):
    class FakeModel:
        def __init__(self, *a, **k): pass
        def transcribe(self, path, **k):
            raise RuntimeError("bad codec")
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeModel))
    from src.loaders import audio_loader as A
    A.release_model()
    with pytest.raises(IngestError):
        A.transcribe(str(tmp_path / "a.wav"))


def test_audio_model_cached(monkeypatch):
    builds = []

    class FakeModel:
        def __init__(self, size, device=None, compute_type=None):
            builds.append(size)

    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeModel))
    from src.loaders import audio_loader as A
    A.release_model()
    A._get_model("base")
    A._get_model("base")
    assert builds == ["base"]  # built once, cached


def test_run_survives_non_cp1252_output():
    """Real subprocess: bytes that cp1252 can't decode must not break _run."""
    from src.loaders import video_loader as V

    code = r"import sys; sys.stderr.buffer.write(b'\xd0\x90 \xff')"
    proc = V._run([sys.executable, "-c", code])
    assert proc.returncode == 0
    assert proc.stderr.startswith("\u0410 ")


def test_each_page_is_chunked_separately(monkeypatch, tmp_path):
    """A chunk spanning pages would cite its first page for everything."""
    monkeypatch.setattr("src.loaders.pdf_loader.ensure_nltk_data", lambda: None)
    monkeypatch.setattr(pdf_loader, "_check_pdf", lambda p: None)

    def el(text, page):
        return types.SimpleNamespace(text=text, category="NarrativeText",
                                     metadata=types.SimpleNamespace(page_number=page))
    monkeypatch.setitem(sys.modules, "unstructured.partition.pdf", types.SimpleNamespace(
        partition_pdf=lambda **k: [el("a", 1), el("b", 1), el("c", 2)]))

    def merge_everything(els, **k):
        return [types.SimpleNamespace(text=" ".join(e.text for e in els),
                                      category="CompositeElement", metadata=els[0].metadata)]
    monkeypatch.setitem(sys.modules, "unstructured.chunking.title",
                        types.SimpleNamespace(chunk_by_title=merge_everything))
    monkeypatch.setattr(pdf_loader, "_extract_tables", lambda p, n, o: [])
    # A scanned page is read even though the other pages have normal text.
    monkeypatch.setattr(pdf_loader, "_ocr_scanned_pages", lambda p, n, o: [
        pdf_loader.make_document("scanned", source_file=n, modality="pdf", ordinal=o,
                                 category="OCR", page=3)])
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF")
    docs = pdf_loader.load_pdf(str(f))
    assert [(d.page_content, d.metadata["page"]) for d in docs] == [
        ("a b", 1), ("c", 2), ("scanned", 3)]
    assert len({d.metadata["chunk_id"] for d in docs}) == 3


def test_unreadable_scanned_page_adds_a_note(monkeypatch):
    from src.errors import collect_notes

    _stub_pymupdf(monkeypatch, [_FakePage(text="")])
    monkeypatch.setitem(sys.modules, "PIL",
                        types.SimpleNamespace(Image=types.SimpleNamespace(open=lambda b: "IMG")))

    def no_tesseract(img):
        raise IngestError("Tesseract OCR engine not found.")
    monkeypatch.setattr(pdf_loader, "ocr_image", no_tesseract)
    with collect_notes() as notes:
        assert pdf_loader._ocr_scanned_pages(Path("x.pdf"), "x.pdf", 0) == []
    assert "Page 1 of x.pdf" in notes[0] and "Tesseract" in notes[0]


@pytest.mark.parametrize("error,expect_note", [("crash", True), ("silent", False)])
def test_video_reports_failed_speech_but_not_silent_clips(
        monkeypatch, tmp_path, error, expect_note):
    from src.errors import collect_notes
    from src.loaders import video_loader as V

    def extract(video, wav):
        raise V.NoAudioTrack("no audio") if error == "silent" else IngestError("model crashed")

    def frame(video, t, out):
        out.write_bytes(b"PNG")
        return True
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(V.shutil, "which", lambda n: n)
    monkeypatch.setattr(V, "_extract_audio", extract)
    monkeypatch.setattr(V, "_probe_duration", lambda v: 5.0)
    monkeypatch.setattr(V, "_sample_frame", frame)
    monkeypatch.setattr(V, "ocr_image", lambda p: "on-screen text")
    with collect_notes() as notes:
        docs = V.load_video(str(f))
    assert [d.metadata["category"] for d in docs] == ["FrameText"]
    assert bool(notes) is expect_note


def test_extract_audio_recognises_a_silent_video(monkeypatch, tmp_path):
    from src.loaders import video_loader as V

    monkeypatch.setattr(V.shutil, "which", lambda n: n)
    monkeypatch.setattr(V, "_run", lambda cmd: types.SimpleNamespace(
        returncode=1, stderr="Output file does not contain any stream"))
    with pytest.raises(V.NoAudioTrack):
        V._extract_audio(Path("v.mp4"), tmp_path / "a.wav")


# ── real PyMuPDF (skipped where it isn't installed, e.g. CI) ─────────────────

def _pdf(path, pages, encrypt=False):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": "o", "user_pw": "u"} \
        if encrypt else {}
    doc.save(str(path), **options)
    doc.close()
    return path


def test_password_protected_pdf_is_a_clear_error(tmp_path):
    """It used to crash with "document closed or encrypted" and keep the file open."""
    f = _pdf(tmp_path / "locked.pdf", ["secret"], encrypt=True)
    with pytest.raises(IngestError, match="password-protected"):
        pdf_loader.load_pdf(str(f))
    f.unlink()  # fails on Windows if the file were still open


def test_not_a_pdf_is_a_clear_error(tmp_path):
    pytest.importorskip("pymupdf")
    f = tmp_path / "fake.pdf"
    f.write_bytes(b"this is not a pdf")
    with pytest.raises(IngestError, match="isn't a readable PDF"):
        pdf_loader.load_pdf(str(f))


def test_short_text_page_is_not_read_twice(tmp_path, monkeypatch):
    f = _pdf(tmp_path / "short.pdf", ["Thank you!"])
    monkeypatch.setattr(pdf_loader, "ocr_image",
                        lambda img: pytest.fail("a text page must not be OCR'd"))
    assert pdf_loader._ocr_scanned_pages(f, f.name, 0) == []


def test_cmyk_image_is_read(monkeypatch, tmp_path):
    from PIL import Image

    from src.loaders import image_loader

    f = tmp_path / "print.jpg"
    Image.new("CMYK", (40, 20), (0, 0, 0, 0)).save(f)
    seen = []
    monkeypatch.setattr(image_loader, "ocr_image", lambda img: seen.append(img.mode) or "Hello")
    assert image_loader.load_image(str(f))[0].page_content == "Hello"
    assert seen == ["RGB"]


def test_video_frame_is_cited_as_one_moment(monkeypatch, tmp_path):
    from src.loaders import video_loader as V
    from src.schema import format_citation

    f = tmp_path / "clip.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(V.shutil, "which", lambda n: n)
    monkeypatch.setattr(V, "_extract_audio", lambda v, w: (_ for _ in ()).throw(
        V.NoAudioTrack("silent")))
    monkeypatch.setattr(V, "_probe_duration", lambda v: 20.0)
    monkeypatch.setattr(V, "_sample_frame", lambda v, t, o: o.write_bytes(b"P") or True)
    monkeypatch.setattr(V, "ocr_image", lambda p: f"slide {p.name}")
    docs = V.load_video(str(f))
    assert format_citation(docs[1].metadata) == "clip.mp4 (00:15)"
