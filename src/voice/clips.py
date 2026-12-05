"""Find the part of a recording a spoken request is about, and cut it out."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.errors import PipelineError
from src.schema import format_citation
from src.tools.sufficiency import key_terms

_PAD = 0.4            # seconds added before and after, so words aren't clipped
_FRAME_SECONDS = 5.0  # how much to play around an on-screen-text frame
_START_SECONDS = 30.0  # "play the demo video" with no topic: play the start
_REQUEST_WORDS = re.compile(
    r"\b(play|replay|listen|let me hear|hear|the part|part|bit|where|about|they|talk|"
    r"mention(?:s|ed)?|say|says|said|can you|please|video|audio|recording|clip|file)\b",
    re.I)


@dataclass
class Clip:
    source_file: str
    start: float
    end: float
    text: str
    score: float

    @property
    def label(self) -> str:
        return format_citation({"source_file": self.source_file, "t_start": self.start,
                                "t_end": self.end})


def topic(request: str, file: str | None = None) -> str:
    """What the request is about, without "play the part about", the file's name or its
    type: "play the demo video" has no topic left, so it plays the file's start."""
    text = _REQUEST_WORDS.sub(" ", request)
    if file:
        for word in re.findall(r"[a-z]+", Path(file).stem.lower()):
            text = re.sub(rf"\b{word}\b", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip(" .?!,")


def find_clip(retriever, request: str, files: list[str]) -> Clip | None:
    """The best-matching timestamped passage in `files` (audio or video), if any."""
    about = topic(request)
    if not key_terms(about):
        return None
    chunks = []
    for modality in ("audio", "video"):
        chunks += retriever.retrieve(about, k=8, modality=modality)
    timed = [c for c in chunks
             if c.metadata.get("t_start") is not None and c.metadata.get("source_file") in files]
    if not timed:
        return None
    best = max(timed, key=lambda c: c.score)
    start = float(best.metadata["t_start"])
    end = best.metadata.get("t_end")
    end = float(end) if end is not None else start + _FRAME_SECONDS
    return Clip(best.metadata["source_file"], start, end, best.text, best.score)


def start_of(file: str) -> Clip:
    return Clip(file, 0.0, _START_SECONDS, "", 1.0)


def cut(media: Path, start: float, end: float) -> bytes:
    """The audio of media[start:end] (with a little padding) as WAV bytes."""
    if not shutil.which("ffmpeg"):
        raise PipelineError("ffmpeg isn't installed, so clips can't be played.")
    begin = max(0.0, start - _PAD)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{begin:.2f}", "-t", f"{end + _PAD - begin:.2f}",
         "-i", str(media), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
        capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < 100:
        raise PipelineError(f"Couldn't cut a clip from {media.name}: "
                            f"{proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return proc.stdout
