"""End-to-end check of the Streamlit app in Microsoft Edge, the way a user uses it.

Starts the app on a temporary database (your files aren't touched), adds the sample
files, asks questions, uploads, deletes and clears, and checks the results. Web
search is only tested with --web, which sends one generic question to Tavily. With
--voice it also tests voice mode: spoken questions are generated with the app's own
text-to-speech and given to Edge as its microphone.

Needs Playwright (no browser download: it drives the installed Edge):
    pip install playwright
    python eval\\app_check.py            # add --web for web search, --voice for voice mode
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PORT = 8599
URL = f"http://127.0.0.1:{PORT}"
problems: list[str] = []


def check(label: str, ok: bool) -> None:
    print(("  ok    " if ok else "  FAIL  ") + label, flush=True)
    if not ok:
        problems.append(label)


def idle(page, timeout: int = 600_000) -> None:
    """Wait until Streamlit has finished running the script."""
    page.wait_for_timeout(700)
    expect(page.get_by_test_id("stApp")).to_have_attribute(
        "data-test-script-state", "notRunning", timeout=timeout)
    page.wait_for_timeout(300)


def ask(page, question: str) -> str:
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(question)
    box.press("Enter")
    idle(page)
    return page.get_by_test_id("stChatMessage").last.inner_text()


def start_app(work: Path) -> subprocess.Popen:
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    python = str(venv_python if venv_python.exists() else sys.executable)
    env = {**os.environ, "CHROMA_DIR": str(work / "kb"), "WEB_CACHE_DIR": str(work / "web"),
           "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    proc = subprocess.Popen(
        [python, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
         "--server.headless", "true"],
        cwd=PROJECT_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(90):
        try:
            urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2)
            return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    raise SystemExit("The app didn't start on port 8599.")


def run(web: bool, policy: Path) -> None:
    sidebar = lambda page: page.get_by_test_id("stSidebar")  # noqa: E731
    switch = lambda page: sidebar(page).get_by_role(  # noqa: E731
        "switch", name="Search the web when needed")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1400, "height": 950})
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        print("First visit", flush=True)
        page.goto(URL)
        idle(page)
        check("welcome card shown", page.get_by_text("Start by adding some files").is_visible())
        check("web search off in a new session", not switch(page).is_checked())
        check("no Tavily notice while web search is off",
              page.get_by_text("sent to Tavily").count() == 0)

        print("Sample files", flush=True)
        page.get_by_role("button", name="Try the sample files").click()
        idle(page)
        for name in ("aurora_handbook.txt", "aurora_sign.png", "aurora_brief.wav",
                     "aurora_demo.mp4", "sample-10-page-pdf-a4-size.pdf"):
            check(f"{name} listed", sidebar(page).get_by_text(name).count() > 0)

        print("Questions", flush=True)
        page.get_by_test_id("stButtonGroup").get_by_text("What is the SR-7's maximum payload?").click()
        idle(page)
        answer = page.get_by_test_id("stChatMessage").last
        check("payload answer says 85 kg", "85" in answer.inner_text())
        check("example buttons hidden after the first answer",
              page.get_by_test_id("stButtonGroup").count() == 0)
        page.get_by_text(re.compile(r"^Sources \(\d+\)$")).last.click()
        page.wait_for_timeout(500)
        sources = page.get_by_test_id("stChatMessage").last.inner_text()
        check("cites the handbook, not unrelated files",
              "aurora_handbook.txt" in sources and "aurora_sign.png" not in sources)
        check("audio answer mentions March 3", "March 3" in ask(page, "When is the all-hands meeting?"))
        check("$ shown as text, not maths",
              "$50" in ask(page, "What is the market size for the SmartHome Hub?"))
        check("question outside the files is declined",
              "Insufficient information" in ask(page, "Who wrote Hamlet?"))
        ask(page, "Summarize the handbook.")
        page.get_by_text(re.compile(r"^Sources \(\d+\)$")).last.click()
        page.wait_for_timeout(500)
        summary = page.get_by_test_id("stChatMessage").last.inner_text()
        check("summary cites only the handbook",
              "aurora_handbook.txt" in summary and "sample-10-page" not in summary)

        print("Upload and delete", flush=True)
        sidebar(page).locator("input[type=file]").set_input_files(str(policy))
        page.wait_for_timeout(1500)
        page.get_by_role("button", name="Add to library").click()
        idle(page)
        check("uploaded file listed", sidebar(page).get_by_text(policy.name).count() > 0)
        check("uploader emptied", sidebar(page).get_by_test_id("stFileUploaderFile").count() == 0)
        check("answer from the uploaded file",
              "director" in ask(page, "Who must sign claims above 900 euros?").lower())
        page.reload()
        idle(page)
        check("reload doesn't add files again",
              page.get_by_test_id("stAlertContentSuccess").count() == 0)
        check("web search still off after reload", not switch(page).is_checked())
        page.locator(f'[class*="st-key-delete-{policy.stem}"] button').first.click()
        idle(page)
        check("deleted file removed from the list",
              sidebar(page).get_by_text(policy.name, exact=True).count() == 0)

        if web:
            print("Web search", flush=True)
            sidebar(page).get_by_text("Search the web when needed").click()
            idle(page)
            check("Tavily notice shown while web search is on",
                  page.get_by_text("sent to Tavily").count() > 0)
            reply = ask(page, "What is the latest stable version of Python?")
            check("web answer cites a web page", "Internet" in reply or "Both" in reply)
            reply = ask(page, "What is the visitor WiFi password?")
            check("file answer kept with web search on",
                  "AuroraGuest2024" in reply and "Internet" not in reply)
            sidebar(page).get_by_text("Search the web when needed").click()
            idle(page)

        print("Two tabs", flush=True)
        other = context.new_page()
        other.goto(URL)
        idle(other)
        other.get_by_role("button", name="Remove all files").click()
        other.get_by_role("button", name="Yes, remove all").click()
        idle(other)
        check("welcome card back after removing all",
              other.get_by_text("Start by adding some files").is_visible())
        check("question in the out-of-date tab is answered, not dropped",
              "There are no files yet" in ask(page, "What is the SR-7's maximum payload?"))
        page.get_by_role("button", name="Clear chat").click()
        idle(page)
        check("chat cleared", page.get_by_test_id("stChatMessage").count() == 0)
        check("no JavaScript errors", not errors)
        browser.close()

    print("Network", flush=True)
    lan_ip = socket.gethostbyname(socket.gethostname())
    try:
        urllib.request.urlopen(f"http://{lan_ip}:{PORT}", timeout=3)
        check(f"app not reachable from {lan_ip}", False)
    except (urllib.error.URLError, OSError):
        check(f"app not reachable from {lan_ip}", True)


VOICE_QUESTIONS = [
    ("payload", "What is the maximum payload of the SR-7 robot?"),
    ("play", "Play the part about the all-hands meeting."),
    ("delete", "Delete the sign image."),
]


def speak_into_mic(context_args: dict, wav: Path, seconds: float):
    """A browser whose microphone "hears" `wav`."""
    return dict(context_args, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={wav}"])


def run_voice(work: Path) -> None:
    sys.path.insert(0, str(PROJECT_ROOT))
    import wave

    from src.voice.speech import speak

    with sync_playwright() as p:
        print("Voice mode", flush=True)
        for name, question in VOICE_QUESTIONS:
            wav = work / f"{name}.wav"
            wav.write_bytes(speak(question))
            with wave.open(str(wav)) as w:
                seconds = w.getnframes() / w.getframerate()
            browser = p.chromium.launch(**speak_into_mic(
                {"channel": "msedge", "headless": True}, wav, seconds))
            page = browser.new_context(permissions=["microphone"],
                                       viewport={"width": 1400, "height": 950}).new_page()
            page.goto(URL)
            idle(page)
            if name == "payload":
                page.get_by_role("button", name="Try the sample files").click()
                idle(page)
            page.get_by_test_id("stSidebar").get_by_text("Voice mode").click()
            idle(page)
            page.get_by_role("button", name="Record").click()
            page.wait_for_timeout(int(seconds * 1000) + 1200)
            page.get_by_test_id("stAudioInputActionButton").click()
            idle(page)
            reply = page.get_by_test_id("stChatMessage").last
            text = reply.inner_text()
            heard = page.get_by_test_id("stChatMessage").nth(-2).inner_text()
            if name == "payload":
                check("spoken question transcribed", "payload" in heard.lower())
                check("spoken answer says 85 kg", "85" in text)
                check("answer is read aloud", reply.locator("audio").count() > 0)
            elif name == "play":
                check("plays a clip from the voice memo", "aurora_brief.wav" in text
                      and reply.locator("audio").count() > 0)
            else:
                check("delete asks for confirmation",
                      reply.get_by_role("button", name="Yes, remove").count() == 1)
                reply.get_by_role("button", name="Yes, remove").click()
                idle(page)
                check("confirmed delete removes the file",
                      page.get_by_test_id("stSidebar").get_by_text("aurora_sign.png").count() == 0)
            browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--web", action="store_true", help="Also test web search (uses Tavily).")
    ap.add_argument("--voice", action="store_true", help="Also test voice mode.")
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="app_check_"))
    policy = work / "expense_policy.txt"
    policy.write_text("Expense Policy\n\nEmployees track expenses in the Zeta portal. "
                      "The finance director must sign every claim above 900 euros.",
                      encoding="utf-8")
    app = start_app(work)
    try:
        run(args.web, policy)
        if args.voice:
            run_voice(work)
    finally:
        subprocess.run(["taskkill", "/PID", str(app.pid), "/T", "/F"], capture_output=True)
        app.wait(timeout=30)
        # Windows releases the database files a moment after the app stops.
        for _ in range(20):
            shutil.rmtree(work, ignore_errors=True)
            if not work.exists():
                break
            time.sleep(0.5)
    print("\nAll checks passed." if not problems else f"\n{len(problems)} failed: {problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
