"""Generate the image / audio / video sample fixtures for the eval dataset.

- image (aurora_sign.png): rendered with PIL — always works.
- audio (aurora_brief.wav): Windows built-in text-to-speech (System.Speech).
- video (aurora_demo.mp4): ffmpeg combines the sign image + the audio, else skipped.

Run once:  python eval\\make_fixtures.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

DOCS = PROJECT_ROOT / "eval" / "sample_docs"
FONT = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf"

# Writes 16 kHz mono WAV (what Whisper expects). Text and path are passed as
# environment variables so they never need PowerShell quoting.
_TTS_SCRIPT = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$tts = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $tts.SetOutputToWaveFile($env:TTS_OUT, $fmt)
    $tts.Speak($env:TTS_TEXT)
} finally {
    $tts.Dispose()
}
"""

SIGN_TEXT = [
    "Aurora Robotics",
    "Visitor Check-In",
    "",
    "WiFi network: AuroraGuest",
    "WiFi password: AuroraGuest2024",
    "",
    "Emergency exit on Level 7",
]

NARRATION = (
    "Welcome to the Aurora Robotics product demo. "
    "Today we are showing the S R seven autonomous warehouse robot. "
    "The quarterly all hands meeting is scheduled for March third at ten a m "
    "in the main auditorium. Please bring your project updates."
)


def make_image() -> Path:
    from PIL import Image, ImageDraw, ImageFont

    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "aurora_sign.png"
    img = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(FONT), 34)
    except OSError:
        font = ImageFont.load_default()
    y = 40
    for line in SIGN_TEXT:
        draw.text((50, y), line, fill="black", font=font)
        y += 55
    img.save(out)
    print(f"  wrote {out}")
    return out


def make_audio() -> Path | None:
    out = DOCS / "aurora_brief.wav"
    # Windows PowerShell 5.1 (powershell.exe) ships with Windows and System.Speech.
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _TTS_SCRIPT],
        env={**os.environ, "TTS_TEXT": NARRATION, "TTS_OUT": str(out)},
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        print(f"  ! text-to-speech failed — skipping audio: {proc.stderr[-300:]}")
        return None
    print(f"  wrote {out}")
    return out


def make_video(image: Path, audio: Path | None) -> Path | None:
    out = DOCS / "aurora_demo.mp4"
    if not shutil.which("ffmpeg"):
        print("  ! ffmpeg not available — skipping video fixture")
        return None
    cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(image)]
    if audio and audio.exists():
        cmd += ["-i", str(audio), "-shortest"]
    else:
        cmd += ["-t", "6"]
    cmd += ["-vf", "scale=900:500", "-pix_fmt", "yuv420p", "-r", "5", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(f"  ! ffmpeg video build failed: {proc.stderr[-200:]}")
        return None
    print(f"  wrote {out}")
    return out


def main():
    config.use_utf8_output()
    print("Generating eval fixtures…")
    image = make_image()
    audio = make_audio()
    make_video(image, audio)
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
