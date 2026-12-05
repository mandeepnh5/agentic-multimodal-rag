"""Decide what a spoken command asks for: one model call, checked against simple rules.

The model returns an action, the file it refers to, and (for follow-ups) the
question rewritten so it makes sense on its own: "what about its price?" after a
question about the SR-7 becomes "What is the SR-7's price?". Its choice is only used where it can
be checked:
- a file is only accepted if the command points to it, by a word that's unique to
  that file's name or by naming its type ("the video") when there's one of them;
- a rewrite is only accepted when there's earlier conversation, and only if it
  keeps every key word and number of the command;
- commands with unmistakable wording ("delete ...", "play ...") keep that action.
If the model's reply can't be used, word rules decide instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import config
from src.errors import ollama_error
from src.tools.sufficiency import key_terms

ACTIONS = ("answer", "play", "summarize", "delete", "list")

_SYSTEM = (
    "You route a spoken command for an app that answers questions about the user's files. "
    "Reply with JSON only.\n"
    "Actions:\n"
    "- answer: a question to answer from the files or the web (the default)\n"
    "- play: the user wants to HEAR a part of an audio or video file\n"
    "- summarize: the user wants a summary or overview of one file\n"
    "- delete: the user wants a file removed from the library\n"
    "- list: the user asks which files they have\n"
    "Fields: action (one of the above); file (the exact name of the file the command "
    "names, from the list, or null if it doesn't name one); question (the command "
    "rewritten as a complete question that makes sense without the conversation; replace "
    "words like it, there or that with what they refer to; keep every name and number)."
)

_FORMAT = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "file": {"type": ["string", "null"]},
        "question": {"type": "string"},
    },
    "required": ["action", "file", "question"],
}

_RULES = (
    ("play", re.compile(r"\b(play|replay|listen|let me hear|hear)\b", re.I)),
    ("delete", re.compile(r"\b(delete|remove|get rid of)\b", re.I)),
    ("summarize", re.compile(r"\b(summari[sz]e|summary|sum up|overview|overall)\b", re.I)),
    ("list", re.compile(r"\b(what|which) (files|documents|recordings|videos|images)\b"
                        r".*\b(have|got|there|added)\b", re.I)),
)
_UNMISTAKABLE = ("play", "delete", "list")
# Words that point back to the conversation ("how long does its battery last?").
_BACK_REFERENCE = re.compile(r"\b(it|its|it's|they|them|their|there|that|this|he|she|his|her)\b",
                             re.I)
_FILLER = re.compile(r"^\s*(um+|uh+|hmm+|erm+|so|okay|ok|well)\b[\s,.]*", re.I)

# Words that name a type of file ("the recording", "the video").
_TYPE_WORDS = {
    "audio": {"audio"}, "recording": {"audio", "video"}, "voice": {"audio"},
    "video": {"video"}, "clip": {"audio", "video"}, "image": {"image"}, "photo": {"image"},
    "picture": {"image"}, "pdf": {"pdf"}, "document": {"pdf", "text"},
}


@dataclass
class Decision:
    action: str
    file: str | None
    question: str
    decided_by: str          # "model" or "rules"
    candidates: tuple = ()   # files the command could mean, when it's not clear which


def clean(command: str) -> str:
    """Drop a leading "um", "hmm" or "so" from a transcribed command."""
    return _FILLER.sub("", command).strip() or command.strip()


def _name_words(name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", Path(name).stem.lower()) if len(w) >= 3}


def mentioned_files(command: str, files: list[dict]) -> list[str]:
    """Files the command points to. `files` = [{"source_file", "modality"}, ...].

    A word counts if it appears in exactly one file's name ("handbook"), so a word
    shared by several names ("aurora") doesn't pick one. Failing that, a type word
    ("the video") points to every file of that type.
    """
    words = {w.rstrip("s") for w in re.findall(r"[a-z]+", command.lower())}
    owners: dict[str, list[str]] = {}
    for f in files:
        # A type word in a file name ("video.mp4") says what it is, not which one.
        for w in _name_words(f["source_file"]) - _TYPE_WORDS.keys():
            owners.setdefault(w, []).append(f["source_file"])
    named = sorted({names[0] for w, names in owners.items() if len(names) == 1 and w in words})
    if named:
        return named
    types = set().union(*(_TYPE_WORDS.get(w, set()) for w in words))
    return sorted(f["source_file"] for f in files if f["modality"] in types)


def rules(command: str, files: list[dict]) -> Decision:
    """Word rules: the fallback when the model's answer can't be used."""
    text = clean(command)
    action = next((a for a, pattern in _RULES if pattern.search(text)), "answer")
    candidates = mentioned_files(text, files) if action in ("play", "summarize", "delete") else []
    file = candidates[0] if len(candidates) == 1 else None
    return Decision(action, file, text, "rules", tuple(candidates if not file else ()))


def _keeps_key_words(command: str, rewrite: str) -> bool:
    """A rewrite may add context but must not drop or change what was said."""
    said = key_terms(command)
    return said <= key_terms(rewrite)


def decide(command: str, files: list[dict], history: list[tuple[str, str]] | None = None,
           llm=None) -> Decision:
    """Choose the action for a spoken command.

    `files` = [{"source_file", "modality"}, ...]; `history` = [(question, answer), ...].
    Raises ModelError if the model can't be reached.
    """
    fallback = rules(command, files)
    names = [f["source_file"] for f in files]
    recent = "\n".join(f"User: {q}\nAssistant: {a[:200]}" for q, a in (history or [])[-3:])
    prompt = (f"Files: {json.dumps(names)}\n"
              f"Conversation so far:\n{recent or '(none)'}\n\n"
              f"Command: {fallback.question}")
    model = llm or _router()
    try:
        content = model.invoke([("system", _SYSTEM), ("human", prompt)]).content
    except Exception as exc:
        # Ollama is down or broken: say so, instead of quietly guessing with rules.
        raise ollama_error(config.OLLAMA_MODEL, exc) from exc
    try:
        reply = json.loads(content)
    except (TypeError, ValueError):
        return fallback
    if not isinstance(reply, dict) or reply.get("action") not in ACTIONS:
        return fallback

    action = reply["action"]
    if fallback.action in _UNMISTAKABLE:
        action = fallback.action
    decided_by = "model" if action == reply["action"] else "rules"

    # Only rewrite follow-ups, and only if nothing that was said gets lost and it no
    # longer leans on "it" or "there". Otherwise attach the previous question, which
    # still gives the search what it needs.
    question = fallback.question
    rewrite = str(reply.get("question") or "").strip()
    if history:
        if (rewrite and _keeps_key_words(fallback.question, rewrite)
                and not _BACK_REFERENCE.search(rewrite)):
            question = rewrite
        elif _BACK_REFERENCE.search(question) or len(key_terms(question)) <= 2:
            question = f"{question} (follow-up to: {history[-1][0]})"

    file, candidates = None, ()
    if action in ("play", "summarize", "delete"):
        # Several files fit ("the recording" with four recordings): ask, don't guess.
        pointed = mentioned_files(fallback.question, files)
        if len(pointed) == 1:
            file = pointed[0]
        else:
            candidates = tuple(pointed)
    return Decision(action, file, question, decided_by, candidates)


_ROUTER = None


def _router():
    global _ROUTER
    if _ROUTER is None:
        from langchain_ollama import ChatOllama

        _ROUTER = ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL,
                             temperature=0, format=_FORMAT, num_ctx=config.OLLAMA_NUM_CTX)
    return _ROUTER
