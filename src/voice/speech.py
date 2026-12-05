"""Speech in and out for voice mode, all on this PC.

- Spoken questions: faster-whisper (VOICE_WHISPER_MODEL, "medium" by default).
- Spoken answers: Piper if installed (pip install -r requirements-voice.txt), else
  the built-in Windows voice. Both return WAV bytes.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import config
from src.errors import PipelineError
from src.model_cache import load_cached_first

_WHISPER = None
_PIPER = None

# Text the app shows but shouldn't read out.
_MARKDOWN = re.compile(r"[*_`#>|]+")
_BULLET = re.compile(r"(?m)^\s*(?:[-*]|\d+[.)])\s+")
_MAX_SPOKEN_CHARS = 600


def transcribe_question(audio: bytes) -> str:
    """Text of a short spoken question (WAV, or any format ffmpeg reads)."""
    global _WHISPER
    if _WHISPER is None:
        from faster_whisper import WhisperModel

        _WHISPER = load_cached_first(WhisperModel, config.VOICE_WHISPER_MODEL,
                                     device="cpu", compute_type="int8")
    with tempfile.TemporaryDirectory(prefix="voice_", ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "question.wav"
        path.write_bytes(audio)
        segments, _ = _WHISPER.transcribe(str(path), language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()


def release_whisper() -> None:
    global _WHISPER
    _WHISPER = None


def speakable(text: str) -> str:
    """Plain sentences to read aloud: no markdown, at most about 600 characters."""
    text = _MARKDOWN.sub("", _BULLET.sub("", text))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= _MAX_SPOKEN_CHARS:
        return text
    cut = text[:_MAX_SPOKEN_CHARS]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return (cut[:end + 1] if end > 0 else cut) + " The rest is on screen."


def speak(text: str) -> bytes:
    """WAV bytes of `text` read aloud. Raises PipelineError if no voice works."""
    text = speakable(text)
    if not text:
        raise PipelineError("Nothing to read aloud.")
    try:
        return _speak_piper(text)
    except ImportError:
        return _speak_windows(text)


def piper_available() -> bool:
    try:
        import piper  # noqa: F401
    except ImportError:
        return False
    return True


def _speak_piper(text: str) -> bytes:
    global _PIPER
    from piper import PiperVoice

    if _PIPER is None:
        folder = Path(config.VOICE_DIR)
        model = folder / f"{config.PIPER_VOICE}.onnx"
        if not model.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            # One-time download of the voice (about 60 MB).
            proc = subprocess.run(
                [sys.executable, "-m", "piper.download_voices", config.PIPER_VOICE,
                 "--data-dir", str(folder)], capture_output=True, text=True,
                encoding="utf-8", errors="replace")
            if proc.returncode != 0 or not model.is_file():
                raise PipelineError(f"Couldn't download the Piper voice {config.PIPER_VOICE}: "
                                    f"{proc.stderr.strip()[-300:]}")
        _PIPER = PiperVoice.load(str(model))
    with tempfile.TemporaryDirectory(prefix="speak_", ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "answer.wav"
        with wave.open(str(path), "wb") as out:
            _PIPER.synthesize_wav(text, out)
        return path.read_bytes()


# The built-in Windows voice (System.Speech); text and path come in as environment
# variables so nothing needs PowerShell quoting.
_WINDOWS_TTS = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$tts = New-Object System.Speech.Synthesis.SpeechSynthesizer
try { $tts.SetOutputToWaveFile($env:TTS_OUT); $tts.Speak($env:TTS_TEXT) } finally { $tts.Dispose() }
"""


def _speak_windows(text: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="speak_", ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "answer.wav"
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_TTS],
            env={**os.environ, "TTS_TEXT": text, "TTS_OUT": str(path)},
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0 or not path.is_file():
            raise PipelineError(f"Windows text-to-speech failed: {proc.stderr.strip()[-300:]}")
        return path.read_bytes()
