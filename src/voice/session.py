"""Carry out a spoken command: answer, play a clip, summarize, list, or delete.

Keeps a little state between turns: the last few exchanges (for follow-ups) and,
when a command fitted several files, the question it's waiting on ("which one?").
Deleting is never done here: it returns a request that the app confirms on screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.tools.sufficiency import key_terms
from src.voice import clips
from src.voice.agent import Decision, decide, mentioned_files


@dataclass
class VoiceReply:
    kind: str                       # answer | clip | ask | confirm_delete | info
    text: str                       # what's shown and read aloud
    decided_by: str = ""
    result: dict | None = None      # the full answer, for kind == "answer"
    clip: bytes | None = None       # WAV, for kind == "clip"
    clip_label: str = ""
    file: str | None = None         # the file to delete, for kind == "confirm_delete"


@dataclass
class VoiceState:
    history: list = field(default_factory=list)    # [(question, answer), ...]
    pending: dict | None = None                    # {"action", "candidates", "question"}

    def remember(self, question: str, answer: str) -> None:
        self.history = [*self.history, (question, answer)][-3:]


def _which(candidates, action: str) -> str:
    names = list(candidates)
    listed = ", ".join(names[:-1]) + f" or {names[-1]}" if len(names) > 1 else names[0]
    verb = {"summarize": "summarize", "play": "play", "delete": "remove"}[action]
    return f"Which one should I {verb}: {listed}?"


def handle(pipe, command: str, state: VoiceState, *, allow_web: bool = False,
           web_budget=None, on_step=None, llm=None) -> VoiceReply:
    """Carry out one spoken command. Updates `state` in place."""
    files = pipe.source_stats()
    names = [f["source_file"] for f in files]

    # Answering "which one?": a reply that names one of the candidates.
    if state.pending:
        pending, state.pending = state.pending, None
        options = [f for f in files if f["source_file"] in pending["candidates"]]
        chosen = mentioned_files(command, options)
        if len(chosen) == 1:
            decision = Decision(pending["action"], chosen[0], pending["question"], "follow-up")
            return _run(pipe, decision, state, files, allow_web, web_budget, on_step)

    decision = decide(command, files, state.history, llm=llm)
    if decision.action in ("summarize", "play", "delete") and decision.candidates \
            and not decision.file:
        state.pending = {"action": decision.action, "candidates": list(decision.candidates),
                         "question": decision.question}
        return VoiceReply("ask", _which(decision.candidates, decision.action),
                          decision.decided_by)
    if not names and decision.action != "answer":
        return VoiceReply("info", "There are no files in the library yet.", decision.decided_by)
    return _run(pipe, decision, state, files, allow_web, web_budget, on_step)


def _run(pipe, decision: Decision, state: VoiceState, files: list[dict], allow_web: bool,
         web_budget, on_step) -> VoiceReply:
    action, by = decision.action, decision.decided_by
    if action == "list":
        names = [f["source_file"] for f in files]
        return VoiceReply("info", f"You have {len(names)} files: {', '.join(names)}.", by)

    if action == "delete":
        if not decision.file:
            return VoiceReply("info", "Which file should I remove? Say its name.", by)
        return VoiceReply("confirm_delete", f"Remove {decision.file} from the library?", by,
                          file=decision.file)

    if action == "play":
        media = [f["source_file"] for f in files if f["modality"] in ("audio", "video")]
        if not media:
            return VoiceReply("info", "There are no audio or video files to play from.", by)
        targets = [decision.file] if decision.file else media
        clip = clips.find_clip(pipe.retriever, decision.question, targets)
        if clip is None and decision.file and not key_terms(
                clips.topic(decision.question, decision.file)):
            clip = clips.start_of(decision.file)   # "play the demo video": play its start
        if clip is None:
            return VoiceReply("info", "I couldn't find that part in your recordings.", by)
        source = pipe.kb.media_path(clip.source_file) if hasattr(pipe.kb, "media_path") else None
        if source is None:
            return VoiceReply("info", f"{clip.source_file} was added before voice mode "
                                      "kept copies of recordings. Add it again to play it.", by)
        reply = VoiceReply("clip", clip.text or f"Playing the start of {clip.source_file}.", by,
                           clip=clips.cut(source, clip.start, clip.end), clip_label=clip.label)
        state.remember(decision.question, reply.text)
        return reply

    question = decision.question
    if action == "summarize" and decision.file:
        question = f"Summarize {decision.file}"
    result: dict[str, Any] = pipe.ask(question, allow_web=allow_web, on_step=on_step,
                                      web_budget=web_budget)
    state.remember(decision.question, result["answer"])
    return VoiceReply("answer", result["answer"], by, result=result)
