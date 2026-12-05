"""Central configuration + environment readiness check.

All tunables are read from the environment (optionally from a local `.env`),
with defaults chosen for a Windows PC running everything locally.

Run a readiness report with:

    python -m config --check
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _parse_env_value(raw: str) -> str:
    """Unquote a .env value, or strip a trailing ` # comment` if it is unquoted."""
    val = raw.strip()
    if val[:1] in {'"', "'"}:
        end = val.find(val[0], 1)
        if end != -1:
            return val[1:end]
    if val.startswith("#"):
        return ""
    return re.split(r"\s#", val, maxsplit=1)[0].strip()


def _load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader (no dependency). Does not override real env vars."""
    if not path.exists():
        return
    # utf-8-sig: Notepad and PowerShell can save UTF-8 files with a BOM, which
    # would otherwise become part of the first variable's name.
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), _parse_env_value(val))


_load_dotenv()

# Keep everything on this PC by default. Chroma reads ANONYMIZED_TELEMETRY when
# imported; unstructured sends usage data unless one of the other two is "true".
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("SCARF_NO_ANALYTICS", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")


def _get(name: str, default: str) -> str:
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"} if value else default


# ── Models ──────────────────────────────────────────────────────────────────
OLLAMA_MODEL = _get("OLLAMA_MODEL", "qwen2.5:3b")
# 127.0.0.1, not localhost: Windows tries IPv6 (::1) first and Ollama listens on
# IPv4 only, so `localhost` adds ~2 s to every new connection.
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
# Context window (tokens) for the language model.
OLLAMA_NUM_CTX = _get_int("OLLAMA_NUM_CTX", 4096)
EMBED_MODEL = _get("EMBED_MODEL", "nomic-embed-text")
WHISPER_MODEL = _get("WHISPER_MODEL", "base")
# Optional voice mode. Spoken questions are short, so a larger Whisper model is
# affordable: "medium" understood every test question, "base" only 4 of 7.
VOICE_WHISPER_MODEL = _get("VOICE_WHISPER_MODEL", "medium")
PIPER_VOICE = _get("PIPER_VOICE", "en_US-lessac-medium")
# nomic-embed-text was trained with task prefixes; using them lifts asymmetric
# retrieval. Override per model (e.g. mxbai uses a query instruction prefix and
# no document prefix). Empty strings disable prefixing.
EMBED_DOCUMENT_PREFIX = _get("EMBED_DOCUMENT_PREFIX", "search_document: ")
EMBED_QUERY_PREFIX = _get("EMBED_QUERY_PREFIX", "search_query: ")

# ── Retrieval ───────────────────────────────────────────────────────────────
USE_RERANKER = _get_bool("USE_RERANKER", True)
RERANKER_MODEL = _get("RERANKER_MODEL", "BAAI/bge-reranker-base")
RETRIEVAL_K = _get_int("RETRIEVAL_K", 4)
RETRIEVAL_POOL = _get_int("RETRIEVAL_POOL", 20)
# Transcripts/frames are split into many short segments, so a few top-k segments
# can't represent a long recording. When results are segment-heavy, pull more.
SEGMENT_K = _get_int("SEGMENT_K", 8)
# A summary of a named file reads up to this many of its chunks, in order.
SUMMARY_CHUNKS = _get_int("SUMMARY_CHUNKS", 12)
BM25_WEIGHT = _get_float("BM25_WEIGHT", 0.5)

# ── Score thresholds ────────────────────────────────────────────────────────
# The two search modes use different scales. Reranker scores are probabilities
# (unrelated text is near 0). Without it, scores are cosine similarities, where
# even unrelated text is around 0.5. So each mode needs its own thresholds.
# An environment variable, if set, overrides the value for both modes.
#
# The reranker values were chosen on eval/routing.jsonl (never on dataset.jsonl).
# Without the reranker, related-but-unanswerable questions score as high as
# answerable ones (cosine 0.55-0.80 for both), so no threshold separates them:
# that mode answers from the files and rarely falls back to the web.
_SCORE_THRESHOLDS = {
    #                          reranker on, reranker off
    "SUFFICIENCY_TAU_HIGH":   (0.40, 0.55),  # best match >= this: the files can answer
    "SUFFICIENCY_TAU_LOW":    (0.10, 0.45),  # with web results, keep file matches >= this
    # With a strong match, passages below this are dropped as unrelated. They
    # confuse a small model (it refused a question it could answer) and would be
    # listed as sources. Cosine scores can't tell unrelated text apart, so the
    # filter is off (0) without the reranker.
    "RELEVANCE_FLOOR":        (0.05, 0.0),
}


def apply_score_thresholds(use_reranker: bool) -> None:
    """Set the thresholds above for one search mode."""
    for name, (with_reranker, without) in _SCORE_THRESHOLDS.items():
        globals()[name] = _get_float(name, with_reranker if use_reranker else without)


apply_score_thresholds(USE_RERANKER)
# One strong passage is enough: most answers sit in a single chunk.
SUFFICIENCY_MIN_SUPPORT = _get_int("SUFFICIENCY_MIN_SUPPORT", 1)
# The files also count as answering when one passage contains at least this share
# of the question's key words (see src/tools/sufficiency.py).
KEYWORD_COVERAGE_MIN = _get_float("KEYWORD_COVERAGE_MIN", 0.8)

# Groundedness = max cosine(answer, retrieved evidence). Below MIN, a strong
# retrieval score no longer earns "High"; below LOW, the answer looks ungrounded
# (model drifted) and confidence is forced to Low.
GROUNDEDNESS_MIN = _get_float("GROUNDEDNESS_MIN", 0.50)
GROUNDEDNESS_LOW = _get_float("GROUNDEDNESS_LOW", 0.35)

# ── Agent LLM usage (latency vs quality) ──────────────────────────────────────
# Each adds one local-LLM call per query. Off by default: the regex query
# heuristic and raw top-N web results are good enough, and skipping them roughly
# halves per-query latency on a local 3B model. Turn on for a quality lift.
LLM_QUERY_ANALYSIS = _get_bool("LLM_QUERY_ANALYSIS", False)
LLM_WEB_DISTILL = _get_bool("LLM_WEB_DISTILL", False)

# ── Web fallback (Tavily) ───────────────────────────────────────────────────
TAVILY_API_KEY = _get("TAVILY_API_KEY", "")
TAVILY_MAX_CALLS_PER_SESSION = _get_int("TAVILY_MAX_CALLS_PER_SESSION", 20)
TAVILY_MAX_RESULTS = _get_int("TAVILY_MAX_RESULTS", 5)
ENABLE_WEB_SEARCH = _get_bool("ENABLE_WEB_SEARCH", True)
# How long a saved web result can be reused before searching again.
WEB_CACHE_HOURS = _get_float("WEB_CACHE_HOURS", 6)

# ── Storage ─────────────────────────────────────────────────────────────────
CHROMA_DIR = str(PROJECT_ROOT / _get("CHROMA_DIR", "chroma_db"))
VOICE_DIR = str(PROJECT_ROOT / _get("VOICE_DIR", ".voices"))   # Piper voice files
WEB_CACHE_DIR = str(PROJECT_ROOT / _get("WEB_CACHE_DIR", ".web_cache"))
COLLECTION_NAME = _get("COLLECTION_NAME", "knowledge_base")


def collection_name_problem(name: str) -> str | None:
    """Why Chroma would reject this collection name, or None if it's fine."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]", name or ""):
        return (f"COLLECTION_NAME {name!r} must be 3-512 characters: letters, digits, "
                "'.', '_' or '-', starting and ending with a letter or digit.")
    return None

# ── Chunking ────────────────────────────────────────────────────────────────
CHUNK_SIZE = _get_int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _get_int("CHUNK_OVERLAP", 150)

# Canonical refusal string (must match across prompt, synthesis, and eval).
REFUSAL_STRING = "Insufficient information available to answer confidently."

# Supported upload extensions per modality.
SUPPORTED_EXTENSIONS = {
    "pdf": {".pdf"},
    "text": {".txt", ".md"},
    "image": {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"},
    "audio": {".mp3", ".wav", ".m4a", ".flac", ".ogg"},
    "video": {".mp4", ".mov", ".mkv", ".avi", ".webm"},
}


def modality_for(ext: str) -> str | None:
    """Map a file extension (with dot, lowercased) to a modality, or None."""
    ext = ext.lower()
    for modality, exts in SUPPORTED_EXTENSIONS.items():
        if ext in exts:
            return modality
    return None


# ── Windows environment helpers ─────────────────────────────────────────────

# winget package that provides each required binary.
WINGET_PACKAGES = {
    "ffmpeg": "Gyan.FFmpeg",
    "ffprobe": "Gyan.FFmpeg",
    "tesseract": "UB-Mannheim.TesseractOCR",
}


def install_hint(name: str) -> str:
    """The winget command that installs a required binary."""
    return f"winget install -e --id {WINGET_PACKAGES[name]}"


def ensure_tesseract_on_path() -> None:
    """Make Tesseract discoverable for this process.

    The Windows installer does not add itself to PATH, so if `tesseract` can't be
    found, look in its standard install folders and append the match to PATH.
    """
    if shutil.which("tesseract"):
        return
    for base, sub in (
        ("ProgramFiles", "Tesseract-OCR"),
        ("LOCALAPPDATA", r"Programs\Tesseract-OCR"),
        ("ProgramFiles(x86)", "Tesseract-OCR"),
    ):
        root = os.environ.get(base)
        if root and (Path(root) / sub / "tesseract.exe").is_file():
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(Path(root) / sub)
            return


def use_utf8_output() -> None:
    """Print UTF-8 even when output is redirected.

    Redirected output on Windows defaults to the ANSI code page (cp1252), which
    can't encode the symbols our reports and model answers may contain.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


# ── Readiness check ─────────────────────────────────────────────────────────

def _check_binary(name: str) -> tuple[bool, str]:
    path = shutil.which(name)
    if path:
        return True, path
    return False, (f"`{name}` not found — run `{install_hint(name)}`, "
                   "then open a new terminal")


def _check_ollama() -> list[tuple[str, bool, str]]:
    """Verify Ollama is reachable and the required models are pulled."""
    import json
    import urllib.error
    import urllib.request

    results: list[tuple[str, bool, str]] = []
    tags_url = OLLAMA_BASE_URL.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=3.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        results.append((f"Ollama @ {OLLAMA_BASE_URL}", False,
                        f"unreachable ({exc}); start the Ollama app or run `ollama serve`"))
        return results

    results.append((f"Ollama @ {OLLAMA_BASE_URL}", True, "reachable"))
    installed = {m.get("name", "") for m in payload.get("models", [])}
    for model in (OLLAMA_MODEL, EMBED_MODEL):
        # A name without a tag means ":latest". Sizes must match exactly:
        # qwen2.5:0.5b can't stand in for qwen2.5:3b.
        ok = model in installed or (":" not in model and f"{model}:latest" in installed)
        msg = "pulled" if ok else f"missing — run `ollama pull {model}`"
        results.append((f"model {model}", ok, msg))
    return results


def check(verbose: bool = True) -> bool:
    """Print a readiness report. Returns True iff all hard requirements pass."""
    rows: list[tuple[str, bool, str]] = []

    ensure_tesseract_on_path()
    for binary in ("ffmpeg", "ffprobe", "tesseract"):
        ok, msg = _check_binary(binary)
        rows.append((f"binary {binary}", ok, msg))

    rows.extend(_check_ollama())
    problem = collection_name_problem(COLLECTION_NAME)
    rows.append(("collection name", problem is None, problem or COLLECTION_NAME))

    tavily_ok = bool(TAVILY_API_KEY and TAVILY_API_KEY.startswith("tvly-"))
    rows.append(("Tavily API key", tavily_ok,
                 "present" if tavily_ok else "missing/placeholder (web fallback disabled)"))

    # Tavily is a soft requirement — only it being absent does not fail the check.
    hard_ok = all(ok for label, ok, _ in rows if not label.startswith("Tavily"))

    if verbose:
        print("\n=== Environment readiness ===")
        for label, ok, msg in rows:
            mark = "✅" if ok else "❌"
            print(f"  {mark}  {label:28s} {msg}")
        print(f"\n  LLM (generation): {OLLAMA_MODEL}   embeddings: {EMBED_MODEL}   whisper: {WHISPER_MODEL}")
        print(f"  reranker: {'on' if USE_RERANKER else 'off'} ({RERANKER_MODEL})   web search: {'on' if ENABLE_WEB_SEARCH else 'off'}")
        print("\n" + ("All hard requirements met. ✅" if hard_ok
                      else "Some hard requirements are missing. ❌  See above."))
    return hard_ok


if __name__ == "__main__":
    use_utf8_output()
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    print(__doc__)
