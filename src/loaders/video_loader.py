"""Video ingestion: extract the audio track (ffmpeg) -> faster-whisper transcript,
plus sampled-frame OCR for on-screen text (slides, captions, code).

Both streams carry timestamps so answers can cite e.g. `demo.mp4 (01:03 – 01:18)`
for speech or `demo.mp4 (02:30)` for a frame.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from langchain_core.documents import Document

import config
from src.errors import IngestError, add_note
from src.loaders.audio_loader import transcribe
from src.loaders.image_loader import ocr_image
from src.schema import make_document

# Sample one frame every N seconds for OCR.
FRAME_INTERVAL_SEC = 15


class NoAudioTrack(IngestError):
    """The video has no sound, which is fine: we can still read its frames."""


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise IngestError(
            f"`ffmpeg` not found. Install it with `{config.install_hint('ffmpeg')}`, "
            "then open a new terminal."
        )
    return path


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run an ffmpeg/ffprobe command, capturing its output as text.

    ffmpeg writes UTF-8, but Python on Windows decodes as cp1252 by default and
    fails on non-English file names or metadata, so set the encoding explicitly.
    """
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _extract_audio(video_path: Path, out_wav: Path) -> None:
    """Demux to 16 kHz mono WAV (what Whisper expects)."""
    _require_ffmpeg()
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1",
           "-ar", "16000", "-f", "wav", str(out_wav)]
    proc = _run(cmd)
    if "does not contain any stream" in (proc.stderr or ""):
        raise NoAudioTrack(f"{video_path.name} has no audio track.")
    if proc.returncode != 0 or not out_wav.exists():
        raise IngestError(
            f"ffmpeg failed to extract audio from {video_path.name}: "
            f"{proc.stderr.strip()[-300:]}"
        )


def _sample_frame(video_path: Path, t_sec: float, out_png: Path) -> bool:
    """Grab a single frame at t_sec. Returns True if a frame was written."""
    cmd = ["ffmpeg", "-y", "-ss", str(t_sec), "-i", str(video_path),
           "-frames:v", "1", "-q:v", "3", str(out_png)]
    proc = _run(cmd)
    return proc.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0


def _probe_duration(video_path: Path) -> float:
    """Best-effort duration in seconds via ffprobe; 0 if unavailable."""
    if not shutil.which("ffprobe"):
        return 0.0
    proc = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)])
    try:
        return float(proc.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0


def load_video(file_path: str, model_size: str | None = None) -> list[Document]:
    """Transcribe a video's audio and OCR sampled frames into Documents."""
    path = Path(file_path)
    if not path.exists():
        raise IngestError(f"File not found: {path.name}")
    _require_ffmpeg()

    docs: list[Document] = []
    ordinal = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1) Audio transcript.
        wav = tmp_dir / "audio.wav"
        try:
            _extract_audio(path, wav)
            for seg in transcribe(str(wav), model_size or config.WHISPER_MODEL):
                docs.append(make_document(
                    seg["text"], source_file=path.name, modality="video",
                    ordinal=ordinal, category="Transcript",
                    t_start=seg["start"], t_end=seg["end"],
                ))
                ordinal += 1
        except NoAudioTrack:
            pass
        except IngestError as exc:
            add_note(f"Speech in {path.name} couldn't be transcribed, so only on-screen "
                     f"text was added. {exc}")

        # 2) Sampled-frame OCR (dedupe identical consecutive frame text).
        duration = _probe_duration(path)
        last_text = None
        t = 0.0
        # If duration unknown, sample a bounded number of frames defensively.
        max_frames = 200
        while (duration == 0.0 and ordinal < max_frames) or (duration and t < duration):
            frame = tmp_dir / f"frame_{int(t)}.png"
            if _sample_frame(path, t, frame):
                text = ocr_image(frame)
                if text and text != last_text:
                    docs.append(make_document(
                        text, source_file=path.name, modality="video",
                        ordinal=ordinal, category="FrameText",
                        t_start=t,  # one moment: cited as (02:30)
                    ))
                    ordinal += 1
                    last_text = text
            elif duration == 0.0:
                break  # ran past the end of an unknown-duration video
            t += FRAME_INTERVAL_SEC

    if not docs:
        raise IngestError(
            f"No speech or on-screen text found in {path.name}."
        )
    return docs
