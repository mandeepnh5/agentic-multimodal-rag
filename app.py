"""Streamlit app: add files, ask questions, and see where each answer came from.

Run:  streamlit run app.py
"""

from __future__ import annotations

import re
import tempfile
from collections import defaultdict
from pathlib import Path

import streamlit as st

import config
from src.errors import PipelineError
from src.pipeline import get_pipeline
from src.tools.web_search import WebBudget, clear_cache
from src.voice.session import VoiceState

st.set_page_config(page_title="Multimodal RAG", page_icon=":material/manage_search:",
                   layout="wide")

ACCEPTED = sorted(e.lstrip(".") for exts in config.SUPPORTED_EXTENSIONS.values() for e in exts)
SAMPLE_DIR = config.PROJECT_ROOT / "eval" / "sample_docs"
SAMPLES = ["aurora_handbook.txt", "aurora_sign.png", "aurora_brief.wav",
           "aurora_demo.mp4", "sample-10-page-pdf-a4-size.pdf"]
EXAMPLES = ["What is the SR-7's maximum payload?", "What is the visitor WiFi password?",
            "When is the all-hands meeting?", "What is the market size for the SmartHome Hub?"]

FILE_ICONS = {"pdf": ":material/picture_as_pdf:", "text": ":material/description:",
              "image": ":material/image:", "audio": ":material/graphic_eq:",
              "video": ":material/movie:"}
CONFIDENCE = {"High": ("green", ":material/check_circle:"),
              "Medium": ("orange", ":material/info:"),
              "Low": ("red", ":material/warning:")}
SOURCE_TYPE = {"Knowledge Base": ":material/folder_open:", "Internet": ":material/public:",
               "Both": ":material/join:"}
_LOCATED = re.compile(r"^(.*) \(([^()]*)\)$")   # "report.pdf (Page 3)"


@st.cache_resource(show_spinner="Loading the knowledge base...")
def pipeline():
    return get_pipeline()


@st.cache_data(ttl=20, show_spinner=False)
def ollama_status() -> list[tuple[str, bool, str]]:
    return config._check_ollama()


def web_available() -> bool:
    return config.ENABLE_WEB_SEARCH and config.TAVILY_API_KEY.startswith("tvly-")


def md(text: str) -> str:
    """Show text literally: "$50 and $20" would otherwise render as maths."""
    return text.replace("\\", "\\\\").replace("$", "\\$")


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def notify(kind: str, message: str) -> None:
    """Keep a message until the next page load (st.rerun would erase a toast)."""
    st.session_state.setdefault("notices", []).append((kind, message))


# ── adding and removing files ───────────────────────────────────────────────

def add_file(name: str, data: bytes) -> None:
    """Index one file. Its own temporary folder keeps the real name for citations."""
    name = Path(name).name
    # A spinner disappears when done; the result is shown once, as a notice.
    with st.spinner(f"Adding {name}... Audio and video can take a few minutes."):
        try:
            with tempfile.TemporaryDirectory(prefix="upload_") as tmp:
                path = Path(tmp) / name
                path.write_bytes(data)
                summary = pipeline().ingest(str(path))
        except PipelineError as exc:
            notify("error", f"**{md(name)}** wasn't added. {md(str(exc))}")
            return
        except Exception as exc:  # unexpected: show it instead of a traceback
            notify("error", f"**{md(name)}** wasn't added because of an unexpected error: "
                            f"{type(exc).__name__}: {md(str(exc))}")
            return
    detail = f"{plural(summary['n_chunks'], 'passage')} in {summary['ingest_sec']:.0f} s"
    notify("success", f"Added **{md(name)}** ({detail}).")
    for note in summary.get("notes", []):
        notify("warning", f"**{md(name)}:** {md(note)}")


def add_uploads(files) -> None:
    for f in files:
        add_file(f.name, f.getvalue())
    # A new key empties the uploader, so the same files aren't added again.
    st.session_state.uploader += 1


def add_samples() -> None:
    for name in SAMPLES:
        add_file(name, (SAMPLE_DIR / name).read_bytes())


# ── sidebar ─────────────────────────────────────────────────────────────────

def sidebar(stats: list[dict]) -> None:
    pipe = pipeline()
    with st.sidebar:
        st.subheader("Your files")
        files = st.file_uploader(
            "Add files", type=ACCEPTED, accept_multiple_files=True,
            key=f"uploader-{st.session_state.uploader}",
            help="Adding a file with the same name as one already added replaces it.")
        if st.button("Add to library", type="primary", icon=":material/upload:",
                     disabled=not files, width="stretch"):
            add_uploads(files)
            st.rerun()

        if not stats:
            st.caption("No files yet.")
        for row in stats:
            name, icon = row["source_file"], FILE_ICONS.get(row["modality"], ":material/draft:")
            left, right = st.columns([5, 1], vertical_alignment="center")
            left.markdown(f"{icon} {md(name)}  \n:gray[{plural(row['chunks'], 'passage')}]")
            if right.button(":material/delete:", key=f"delete-{name}", help=f"Remove {name}",
                            type="tertiary"):
                pipe.delete_source(name)
                notify("info", f"Removed **{md(name)}**.")
                st.rerun()

        if stats:
            with st.popover("Remove all files", icon=":material/delete_sweep:", width="stretch"):
                st.write("Remove every file from the library? This can't be undone.")
                if st.button("Yes, remove all", type="primary"):
                    pipe.clear()
                    clear_cache()  # saved web results, too
                    notify("info", "Removed all files and saved web results.")
                    st.rerun()

        st.divider()
        st.subheader("Settings")
        available = web_available()
        st.toggle("Search the web when needed", key="web", disabled=not available,
                  help="When your files don't have the answer, the question is sent to Tavily."
                  if available else "Add a Tavily key to .env and set ENABLE_WEB_SEARCH=1.")
        if st.session_state.web:
            st.caption("When your files don't have the answer, your question is sent to "
                       "Tavily. Turn this off for private files.")
        st.toggle("Voice mode", key="voice",
                  help="Ask by speaking, hear answers, and play parts of your recordings. "
                       "Everything runs on this PC.")
        if st.session_state.voice:
            st.toggle("Read answers aloud", key="speak")
        # Not disabled when the chat is empty: the sidebar is drawn before a new
        # answer is added, so it would stay greyed out after the first question.
        if st.button("Clear chat", icon=":material/chat_error:", width="stretch"):
            st.session_state.messages = []
            st.session_state.voice_state = VoiceState()
            st.rerun()

        st.divider()
        with st.expander("System status", icon=":material/monitor_heart:"):
            for label, ok, message in ollama_status():
                st.markdown(f"{':material/check:' if ok else ':material/close:'} "
                            f"**{md(label)}**: {md(message)}")
            st.markdown(f"Reranker: {'on' if config.USE_RERANKER else 'off'}  \n"
                        f"Speech model: Whisper `{config.WHISPER_MODEL}`  \n"
                        f"Voice questions: Whisper `{config.VOICE_WHISPER_MODEL}`")


# ── answers ─────────────────────────────────────────────────────────────────

def source_list(evidence: list[dict]) -> list[str]:
    """One line per file or web page, with every page or time it was cited at."""
    places: dict[str, list[str]] = defaultdict(list)
    links: dict[str, str] = {}
    for ev in evidence:
        if ev["origin"] == "Internet":
            title = ev["citation"].split(" — ")[0]
            links[title] = ev.get("url", "")
            continue
        match = _LOCATED.match(ev["citation"])
        name, where = (match.groups() if match else (ev["citation"], ""))
        if where and where not in places[name]:
            places[name].append(where)
        places.setdefault(name, [])
    lines = [f":material/description: **{md(name)}**"
             + (f" · {md(', '.join(where))}" if where else "")
             for name, where in places.items()]
    lines += [f":material/public: [{md(title)}]({url})" if url else f":material/public: {md(title)}"
              for title, url in links.items()]
    return lines


def show_answer(result: dict) -> None:
    if result["refused"]:
        st.markdown(":material/search_off: " + md(result["answer"]))
        st.caption("Try rewording the question, or add a file that covers it.")
    else:
        st.markdown(md(result["answer"]))

    color, icon = CONFIDENCE.get(result["confidence"], ("gray", None))
    with st.container(horizontal=True, gap="small"):
        if not result["refused"]:
            st.badge(result["source_type"], icon=SOURCE_TYPE.get(result["source_type"]),
                     color="blue")
            st.badge(f"{result['confidence']} confidence", icon=icon, color=color)
        st.badge(f"{result['latency_sec']:.1f} s", icon=":material/timer:", color="gray")

    if result.get("unsupported_numbers"):
        st.warning("Check this answer: "
                   f"{', '.join(result['unsupported_numbers'])} doesn't appear in the sources.",
                   icon=":material/warning:")
    if result.get("web_error"):
        st.caption(f"Web search didn't work for this question: {md(result['web_error'])}")

    evidence = result.get("evidence", [])
    if evidence and not result["refused"]:
        with st.expander(f"Sources ({len(source_list(evidence))})", icon=":material/link:"):
            st.markdown("  \n".join(source_list(evidence)))
            st.caption("Everything the model was given. It may not have used all of it.")
        with st.expander("Passages", icon=":material/format_quote:"):
            for ev in evidence:
                st.markdown(f"**{md(ev['citation'])}** :gray[· score {ev['score']:.2f}]")
                st.text(ev["text"][:1200])
    with st.expander("How this was answered", icon=":material/account_tree:"):
        st.code("\n".join(result["trace"]), language=None, wrap_lines=True)


def ask(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(md(question))
    with st.chat_message("assistant"):
        with st.status("Working...", expanded=False) as status:
            try:
                result = pipeline().ask(question, allow_web=st.session_state.web,
                                        on_step=lambda step: status.update(label=step),
                                        web_budget=st.session_state.web_budget)
                reply = {"role": "assistant", "result": result}
            except PipelineError as exc:
                reply = {"role": "assistant", "error": str(exc)}
            except Exception as exc:
                reply = {"role": "assistant",
                         "error": f"Unexpected error: {type(exc).__name__}: {exc}"}
    # Errors are kept in the chat too, so they're still there after the next action.
    st.session_state.messages.append(reply)
    # Draw the page again so the sidebar, example buttons and chat all reflect the
    # new answer (the sidebar was drawn before it existed).
    st.rerun()


# ── voice mode (optional) ───────────────────────────────────────────────────

def voice_turn(audio: bytes) -> None:
    """Transcribe a spoken command, carry it out, and add the exchange to the chat."""
    from src.voice.session import handle
    from src.voice.speech import speak, transcribe_question

    heard, reply = "", None
    with st.chat_message("assistant"):
        with st.status("Listening... (the first time downloads the speech model)",
                       expanded=False) as status:
            try:
                heard = transcribe_question(audio)
                if heard:
                    status.update(label=f'Heard: "{heard}"')
                    reply = handle(pipeline(), heard, st.session_state.voice_state,
                                   allow_web=st.session_state.web,
                                   web_budget=st.session_state.web_budget,
                                   on_step=lambda step: status.update(label=step))
            except PipelineError as exc:
                message = {"role": "assistant", "error": str(exc)}
            except Exception as exc:
                message = {"role": "assistant",
                           "error": f"Unexpected error: {type(exc).__name__}: {exc}"}
            else:
                message = voice_message(reply) if reply else {
                    "role": "assistant", "error": "I didn't catch that. Please try again."}
            if reply and st.session_state.speak and reply.kind != "clip":
                try:
                    message["speech"] = speak(reply.text)
                    message["autoplay"] = True
                except Exception as exc:  # reading aloud is a bonus; never block the answer
                    message["note"] = f"Couldn't read the answer aloud: {exc}"
    st.session_state.messages += [{"role": "user", "content": heard or "(no speech heard)",
                                   "voice": True}, message]
    st.session_state.mic += 1   # a fresh recorder for the next question
    st.rerun()


def voice_message(reply) -> dict:
    message = {"role": "assistant", "kind": reply.kind, "text": reply.text}
    if reply.kind == "answer":
        message["result"] = reply.result
    elif reply.kind == "clip":
        message.update(clip=reply.clip, clip_label=reply.clip_label, autoplay=True)
    elif reply.kind == "confirm_delete":
        message["file"] = reply.file
    return message


def show_voice_message(message: dict, index: int) -> None:
    kind = message.get("kind")
    if kind == "answer":
        show_answer(message["result"])
    elif kind == "clip":
        st.markdown(f":material/play_circle: **{md(message['clip_label'])}**")
        st.audio(message["clip"], format="audio/wav", autoplay=message.pop("autoplay", False))
        if message["text"]:
            st.caption(f"Automatic transcript: {md(message['text'])}")
    elif kind == "confirm_delete":
        st.markdown(md(message["text"]))
        if "done" in message:
            st.caption(message["done"])
        else:
            with st.container(horizontal=True, gap="small"):
                yes = st.button("Yes, remove", key=f"confirm-{index}", type="primary")
                no = st.button("Cancel", key=f"cancel-{index}")
            if yes:
                pipeline().delete_source(message["file"])
                message["done"] = f"Removed {message['file']}."
                st.rerun()
            if no:
                message["done"] = "Kept it."
                st.rerun()
    else:
        st.markdown(md(message["text"]))
    if "speech" in message:
        st.audio(message["speech"], format="audio/wav", autoplay=message.pop("autoplay", False))
    if "note" in message:
        st.caption(md(message["note"]))


# ── page ────────────────────────────────────────────────────────────────────

def welcome() -> None:
    with st.container(border=True):
        st.markdown("#### Start by adding some files")
        st.markdown("Add PDFs, text files, images, audio or video in the sidebar. "
                    "Text in images and video frames is read with OCR, and speech is "
                    "transcribed, so you can ask about all of them together.")
        st.button("Try the sample files", icon=":material/science:", on_click=add_samples,
                  help="A company handbook, a sign, a voice memo, a short video and a "
                       "10-page PDF. Takes about a minute.")


def main() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("uploader", 0)
    # Off until the user turns it on in this session: a question may go to Tavily.
    st.session_state.setdefault("web", False)
    st.session_state.setdefault("web_budget", WebBudget())
    st.session_state.setdefault("voice", False)
    st.session_state.setdefault("speak", True)
    st.session_state.setdefault("voice_state", VoiceState())
    st.session_state.setdefault("mic", 0)

    pipe = pipeline()
    stats = pipe.source_stats()
    sidebar(stats)

    st.title("Ask your files", anchor=False)
    st.caption("Answers come with their sources. Everything runs on this PC with Ollama"
               + (", and the web is searched when your files don't have the answer."
                  if st.session_state.web else "."))

    down = [msg for label, ok, msg in ollama_status() if not ok and "Ollama" in label]
    if down:
        st.error(f"Ollama isn't running, so questions can't be answered. {md(down[0])}",
                 icon=":material/power_off:")

    if not stats:
        welcome()

    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown((":material/mic: " if message.get("voice") else "")
                            + md(message["content"]))
            elif "error" in message:
                st.error(md(message["error"]), icon=":material/error:")
            elif "kind" in message:
                show_voice_message(message, index)
            else:
                show_answer(message["result"])

    # Notices go here, next to the chat box, where the user is looking.
    for kind, message in st.session_state.pop("notices", []):
        getattr(st, kind)(message)

    can_ask = bool(stats) or st.session_state.web
    question = None
    samples_loaded = set(SAMPLES) <= {row["source_file"] for row in stats}
    if samples_loaded and not st.session_state.messages:
        question = st.pills("Try asking", EXAMPLES, key="example", label_visibility="visible")
    # Never disabled, and the same text and key on every run: another tab may have
    # removed every file after this page was drawn. A disabled box, or one whose
    # text changed (Streamlit then treats it as a new box), drops the question.
    if st.session_state.voice:
        spoken = st.audio_input("Ask by voice", key=f"mic-{st.session_state.mic}")
        if spoken is not None:
            if can_ask:
                voice_turn(spoken.getvalue())
            st.session_state.mic += 1
            st.session_state.messages += [
                {"role": "user", "content": "(spoken question)", "voice": True},
                {"role": "assistant", "error": "There are no files yet. Add a file in the "
                                               "sidebar, or turn on web search."}]
            st.rerun()
    typed = st.chat_input("Ask about your files...", key="question")
    question = typed or question
    if question:
        st.session_state.pop("example", None)
        if can_ask:
            ask(question.strip())
        st.session_state.messages += [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "error": "There are no files yet. Add a file in the "
                                           "sidebar, or turn on web search."}]
        st.rerun()
    if st.session_state.messages:
        st.caption("Spoken follow-ups use the last few exchanges; typed questions are "
                   "answered on their own." if st.session_state.voice else
                   "Each question is answered on its own: earlier messages aren't used.")


main()
