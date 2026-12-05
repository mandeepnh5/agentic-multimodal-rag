"""Voice mode: action choice, follow-ups, asking back, clips, speech and media copies.

The model, Whisper, ffmpeg and the voices are replaced by stand-ins, so these run
without Ollama or any downloads.
"""

import json
import types

import pytest

from src.errors import ModelError
from src.voice import agent, clips, session, speech
from src.voice.agent import clean, decide, mentioned_files, rules

FILES = [{"source_file": n, "modality": m} for n, m in (
    ("aurora_handbook.txt", "text"), ("aurora_brief.wav", "audio"),
    ("team_call.wav", "audio"), ("aurora_demo.mp4", "video"), ("video.mp4", "video"),
    ("aurora_sign.png", "image"), ("img.jpeg", "image"))]


class FakeModel:
    """Stands in for the Ollama router: returns a fixed reply, or raises."""

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.prompts = reply, error, []

    def invoke(self, messages):
        self.prompts.append(messages[-1][1])
        if self.error:
            raise self.error
        content = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return types.SimpleNamespace(content=content)


def model(action, file=None, question="q"):
    return FakeModel({"action": action, "file": file, "question": question})


# ── choosing the action ────────────────────────────────────────────────────────

def test_filler_words_are_removed():
    assert clean("Um, what should I pack?") == "what should I pack?"
    assert clean("Hmm") == "Hmm"


@pytest.mark.parametrize("command,expected", [
    ("Summarize the handbook", ["aurora_handbook.txt"]),       # a word unique to one name
    ("Play the demo video", ["aurora_demo.mp4"]),              # "video" is a type, not a name
    ("Summarize the video", ["aurora_demo.mp4", "video.mp4"]),  # a type word: every video
    ("Delete the team call", ["team_call.wav"]),
    ("Summarize the aurora stuff", []),                        # shared by several names
])
def test_mentioned_files(command, expected):
    assert mentioned_files(command, FILES) == expected


def test_rules_alone():
    assert rules("Play the part about the budget", FILES).action == "play"
    assert rules("Get rid of the poster", FILES).action == "delete"
    assert rules("Which recordings have I added?", FILES).action == "list"
    assert rules("Who wrote Hamlet?", FILES).action == "answer"


def test_model_decides_and_its_file_is_checked():
    d = decide("Give me an overview of the handbook", FILES,
               llm=model("summarize", "aurora_brief.wav"))
    assert (d.action, d.file, d.decided_by) == ("summarize", "aurora_handbook.txt", "model")


def test_model_cant_pick_a_file_the_command_doesnt_name():
    d = decide("Play the part about the budget", FILES, llm=model("play", "aurora_demo.mp4"))
    assert d.file is None   # search every recording instead


def test_unclear_file_asks_instead_of_guessing():
    d = decide("Summarize the recording", FILES, llm=model("summarize", "team_call.wav"))
    assert d.file is None
    assert set(d.candidates) == {"aurora_brief.wav", "team_call.wav", "aurora_demo.mp4",
                                 "video.mp4"}


def test_unmistakable_wording_wins():
    d = decide("Delete the sign image", FILES, llm=model("answer"))
    assert (d.action, d.file, d.decided_by) == ("delete", "aurora_sign.png", "rules")


@pytest.mark.parametrize("reply", ["not json", "[1, 2]", '{"action": "dance"}'])
def test_unusable_model_reply_falls_back_to_rules(reply):
    d = decide("Play the part about the budget", FILES, llm=FakeModel(reply))
    assert (d.action, d.decided_by) == ("play", "rules")


def test_model_unreachable_is_an_error_not_a_guess():
    with pytest.raises(ModelError, match="ollama pull"):
        decide("Who wrote Hamlet?", FILES, llm=FakeModel(error=ConnectionError("refused")))


# ── follow-ups ─────────────────────────────────────────────────────────────────

HISTORY = [("When is the design review?", "On Friday at 4 pm in room 2.")]


def test_follow_up_rewrite_is_used():
    d = decide("And where?", FILES, HISTORY,
               llm=model("answer", question="Where is the design review?"))
    assert d.question == "Where is the design review?"


def test_rewrite_is_ignored_without_history():
    """It once turned "the SR-7's payload" into "the SR-71 aircraft's payload"."""
    d = decide("What is the SR-7's maximum payload?", FILES,
               llm=model("answer", question="What is the SR-71 aircraft's maximum payload?"))
    assert d.question == "What is the SR-7's maximum payload?"


def test_rewrite_that_drops_words_is_rejected():
    d = decide("How long does its battery last?", FILES,
               [("What is the SR-7's payload?", "85 kg.")],
               llm=model("answer", question="What is the SR-7's battery?"))
    assert d.question == ("How long does its battery last? "
                          "(follow-up to: What is the SR-7's payload?)")


def test_unresolved_back_reference_gets_the_previous_question():
    d = decide("And where is it?", FILES, HISTORY,
               llm=model("answer", question="And where is it?"))
    assert d.question.endswith("(follow-up to: When is the design review?)")


# ── carrying out commands ───────────────────────────────────────────────────────

class FakePipe:
    def __init__(self, files=FILES, chunks=()):
        self.files, self.asked = files, []
        self.retriever = types.SimpleNamespace(retrieve=lambda q, k=None, modality=None: [
            c for c in chunks if c.metadata.get("modality") == modality])
        self.kb = types.SimpleNamespace(media_path=lambda name: f"media/{name}")

    def source_stats(self):
        return self.files

    def ask(self, question, **kwargs):
        self.asked.append(question)
        return {"answer": f"answer to {question}"}


def test_unclear_summary_asks_then_uses_the_reply():
    pipe, state = FakePipe(), session.VoiceState()
    reply = session.handle(pipe, "Summarize the recording", state,
                           llm=model("summarize"))
    assert reply.kind == "ask" and "team_call.wav" in reply.text
    reply = session.handle(pipe, "the team call", state, llm=model("answer"))
    assert reply.kind == "answer"
    assert pipe.asked == ["Summarize team_call.wav"]
    assert state.pending is None


def test_delete_only_asks_for_confirmation():
    pipe = FakePipe()
    pipe.delete_source = lambda name: pytest.fail("voice must not delete on its own")
    reply = session.handle(pipe, "Delete the team call", session.VoiceState(),
                           llm=model("delete"))
    assert (reply.kind, reply.file) == ("confirm_delete", "team_call.wav")


def test_list_files():
    reply = session.handle(FakePipe(), "What files do I have?", session.VoiceState(),
                           llm=model("list"))
    assert reply.kind == "info" and "7 files" in reply.text


def test_answers_are_remembered_for_follow_ups():
    state = session.VoiceState()
    for i in range(5):
        session.handle(FakePipe(), f"Question {i} about meetings?", state, llm=model("answer"))
    assert len(state.history) == 3 and state.history[-1][0] == "Question 4 about meetings?"


def test_play_finds_and_cuts_the_right_clip(monkeypatch, make_chunk):
    chunks = [make_chunk("The budget is 500 euros, due by Friday.", score=0.9,
                         source_file="team_call.wav", modality="audio", t_start=11.0, t_end=17.0),
              make_chunk("Welcome to the demo.", score=0.2, source_file="aurora_demo.mp4",
                         modality="video", t_start=0.0, t_end=4.0)]
    cut = []
    monkeypatch.setattr(clips, "cut", lambda media, a, b: cut.append((media, a, b)) or b"WAV")
    reply = session.handle(FakePipe(chunks=chunks), "Play the part about the budget",
                           session.VoiceState(), llm=model("play"))
    assert reply.kind == "clip" and reply.clip == b"WAV"
    assert cut == [("media/team_call.wav", 11.0, 17.0)]
    assert reply.clip_label == "team_call.wav (00:11 – 00:17)"


def test_play_a_named_file_from_the_start(monkeypatch):
    monkeypatch.setattr(clips, "cut", lambda media, a, b: b"WAV")
    reply = session.handle(FakePipe(), "Play the demo video", session.VoiceState(),
                           llm=model("play"))
    assert reply.kind == "clip" and reply.clip_label.startswith("aurora_demo.mp4 (00:00")


def test_play_without_recordings():
    files = [{"source_file": "notes.txt", "modality": "text"}]
    reply = session.handle(FakePipe(files), "Play the part about money", session.VoiceState(),
                           llm=model("play"))
    assert reply.kind == "info" and "no audio or video" in reply.text


def test_clip_topic():
    assert clips.topic("Can you play the part about the money?") == "the money"
    assert clips.topic("Play the demo video", "aurora_demo.mp4") == "the"
    assert clips.topic("Play the recording about rent") == "the rent"


def test_cut_needs_ffmpeg(monkeypatch):
    from pathlib import Path

    from src.errors import PipelineError
    monkeypatch.setattr(clips.shutil, "which", lambda name: None)
    with pytest.raises(PipelineError, match="ffmpeg"):
        clips.cut(Path("a.wav"), 0, 1)


# ── speech ─────────────────────────────────────────────────────────────────────

def test_text_is_cleaned_before_reading_aloud():
    assert speech.speakable("**Bold** answer:\n- one\n- two") == "Bold answer: one two"
    long = "This is a sentence. " * 60
    spoken = speech.speakable(long)
    assert len(spoken) < 650 and spoken.endswith("The rest is on screen.")


def test_windows_voice_is_used_without_piper(monkeypatch):
    def no_piper(text):
        raise ImportError("piper isn't installed")
    monkeypatch.setattr(speech, "_speak_piper", no_piper)
    monkeypatch.setattr(speech, "_speak_windows", lambda text: b"RIFF" + text.encode())
    assert speech.speak("Hello there.") == b"RIFFHello there."


def test_nothing_to_say_is_an_error():
    from src.errors import PipelineError
    with pytest.raises(PipelineError):
        speech.speak("**  **")


def test_spoken_question_is_transcribed_in_english(monkeypatch):
    seen = {}

    class FakeWhisper:
        def __init__(self, size, **kwargs):
            seen["size"] = size

        def transcribe(self, path, **kwargs):
            seen.update(kwargs, audio=open(path, "rb").read())
            return [types.SimpleNamespace(text=" Where is the "), types.SimpleNamespace(text="review? ")], None

    monkeypatch.setitem(__import__("sys").modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(speech, "_WHISPER", None)
    assert speech.transcribe_question(b"RIFFfake") == "Where is the review?"
    assert seen["size"] == speech.config.VOICE_WHISPER_MODEL
    assert seen["language"] == "en" and seen["audio"] == b"RIFFfake"
    speech.release_whisper()


def test_windows_voice_failure_is_a_clear_error(monkeypatch):
    from src.errors import PipelineError

    monkeypatch.setattr(speech.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=1, stderr="no voices"))
    with pytest.raises(PipelineError, match="no voices"):
        speech._speak_windows("Hello.")


def test_windows_voice_returns_the_wav(monkeypatch):
    def run(cmd, env, **kwargs):
        from pathlib import Path
        Path(env["TTS_OUT"]).write_bytes(b"RIFF" + env["TTS_TEXT"].encode())
        return types.SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(speech.subprocess, "run", run)
    assert speech._speak_windows("Hi.") == b"RIFFHi."
