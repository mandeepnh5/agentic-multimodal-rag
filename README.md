# Agentic Multimodal RAG

A question-answering app for files that ordinary search can't read: photos of signs and
posters, meeting recordings, demo videos and tables inside PDFs. Each answer cites the
file, page or timestamp it came from, and when your files don't have the answer, the app
can search the web. You can also talk to it: in voice mode, an agent decides whether to
answer, play the matching part of a recording, summarize a file or remove one.

It's for people who keep work information in private files and don't want to upload them
to a cloud chatbot. The language model, embeddings, speech recognition and OCR all run on
your PC; web search (Tavily) is optional and off until you turn it on.

![The app answering a question from the sample files](docs/app.png)

## Use case

Information is often spread across documents, posters, meeting recordings and demo videos.
This app puts it all in one place you can search with questions. The repo includes 8
sample files (8 MB): a 10-page PDF with a table, a text handbook, a photo of a sign, a
poster, two voice recordings (19 s and 58 s) and two videos (31 s and 2 min 55 s). The app
turns them into 89 searchable passages in about 36 seconds. With the sample files:

| Question | Found in |
|---|---|
| What is the visitor WiFi password? | Photo of a sign (OCR) |
| When is the all-hands meeting? | Audio recording, with timestamps |
| What product is shown in the demo? | Video: speech and on-screen text |
| What is the market size? | Table in a PDF |
| What is the latest version of Python? | Web search (when turned on) |

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["1. Add files"]
        direction TB
        PDF["PDF / text"] --> L1["unstructured + PyMuPDF tables"]
        IMG["Image"] --> L2["Tesseract OCR"]
        AUD["Audio"] --> L3["faster-whisper"]
        VID["Video"] --> L4["ffmpeg: speech + frame OCR"]
        L1 & L2 & L3 & L4 --> CH["Chunks with file, page, timestamp"]
    end

    subgraph Store["2. Store"]
        direction TB
        VEC[("Chroma<br/>vector search")]
        LEX[("SQLite FTS5<br/>keyword search")]
    end

    subgraph Ask["3. Ask"]
        direction TB
        UI["Streamlit app"] --> LG["LangGraph agent"]
        LG --> LLM["Ollama<br/>qwen2.5:3b"]
        LG -. "if needed" .-> WEB["Tavily web search"]
    end

    CH -- "nomic-embed-text" --> VEC
    CH --> LEX
    VEC --> LG
    LEX --> LG
```

### How a question is answered

```mermaid
flowchart LR
    Q(["Question"]) --> A["Analyze"] --> R["Keyword +<br/>vector search"] --> RR["Rerank"]
    RR --> E{"Enough<br/>info?"}
    E -- "Yes / web off" --> F["Combine<br/>evidence"]
    E -- "No" --> W["Web search"] --> F
    F --> G["Write<br/>answer"] --> C["Add sources +<br/>confidence"]
```

- **Reading files:** PDFs and text go through unstructured, one page at a time so every
  passage keeps its page number. PyMuPDF keeps tables as rows and sends scanned pages to
  Tesseract. faster-whisper transcribes audio with timestamps; for video, ffmpeg extracts
  the sound and one frame every 15 seconds for OCR.
- **Search:** keyword search (SQLite FTS5, BM25) and vector search (Chroma with
  `nomic-embed-text`) are combined with reciprocal rank fusion, then the
  `bge-reranker-base` cross-encoder scores how well each passage answers the question.
- **Enough information?** Your files count as having the answer if the reranker scores a
  passage highly, or if a passage contains nearly all the question's key words. The
  reranker scores short text from OCR or speech very low even when it's the exact answer,
  so the key-word check catches those. Otherwise, if web search is on, the app searches
  the web. Words like "current" or "latest" don't trigger a web search on their own.
- **Sources:** built in code from the stored file names, pages and timestamps, so the model
  can't make them up. When there's a strong match, passages that the reranker scores as
  unrelated are left out.
- **Confidence:** High needs a clear match in your files and an answer that stays close
  to its sources. Answers using web results are Medium. Answers from weak matches are Low,
  and so is any answer with a number that isn't in its sources (flagged in the app).
- **Summaries:** "Summarize the handbook" or "summarize the recording" reads that file's
  passages in order instead of searching, and cites only that file.
- **Safety:** passages are given to the model as data, not as instructions. If nothing
  relevant is found, the app declines without calling the model.

## Voice mode

Turn on **Voice mode** in the sidebar, press the microphone and speak. The app shows
what it heard, then carries out the command and reads the reply aloud.

Every spoken command goes to an agent that decides what kind of request it is, rather
than always running a search:

| You say | What happens |
|---|---|
| "What's the SR-7's top speed?" | Answers from your files, with sources and confidence, like a typed question |
| "What about its price?" | Treats it as a follow-up and fills in what "its" refers to from the last few exchanges |
| "Play the part about the deadline" | Finds the matching moment in your recordings by its timestamps and plays that clip |
| "Summarize the handbook" | Summarizes that file; if several files fit ("the video" when there are two), asks which one |
| "Delete the old notes" | Asks for confirmation on screen, then removes the file |
| "Which files do I have?" | Lists the library |

**How the agent decides.** It makes one call to the same local model (`qwen2.5:3b`),
which returns the action, the file the command refers to and, for follow-ups, the
question rewritten to stand on its own. Each part is checked before it's used: the file
must be one the command actually points to, a rewrite must keep every word and number
that was said, and commands that clearly say "delete" or "play" keep that action. If the
model's reply can't be used, word rules decide instead.

**Speech.** Spoken commands are transcribed with Whisper `medium`. On test recordings
of a real voice it understood 7 of 7 short commands, against 4 of 7 for the `base` model
used for audio files, which misheard words in short phrases. Replies are read aloud with
Piper (`pip install -r requirements-voice.txt`), or with the built-in Windows voice if
Piper isn't installed. The first spoken command downloads Whisper `medium` (about 1.5 GB)
and the Piper voice (about 60 MB).

**Results.** On 30 test commands (`eval\voice_commands.jsonl`), the agent chose the right
action and file, or correctly asked which file, for 29; word rules alone got 26. Each
decision took about half a second. The rules were adjusted while looking at these same
commands, so this is a development score. A full spoken turn takes about 5 to 15
seconds, mostly speech recognition and writing the answer.

## Results

Measured on Windows 11 with 16 GB RAM and an RTX 3050 Laptop GPU (4 GB). Ollama uses the
GPU; Whisper and the reranker run on the CPU.

### Answer quality (23 questions)

![Evaluation scores](docs/quality.png)

![Answer correctness by file type](docs/modality.png)

| Measure | Result |
|---|---|
| Confidence error (ECE, lower is better) | 0.25 |
| Median time per question | 5.8 s |
| Peak memory (Python only, not Ollama) | 2.5 GB |

- Every score is an exact check on key words and numbers, with no LLM judge and no
  embedding similarity. An earlier version scored with embedding similarity, which couldn't
  tell a wrong answer from a right one: "June 9, 2019" and "March 3, 2021" score 0.91, and
  "founded by aliens from Mars" counted as faithful to the sources.
- PDF answers depend on a pinned PyMuPDF version: 2.2 silently finds no tables, which
  removed the table rows that hold the PDF's figures. It's pinned below 2.0.
- **Answer correctness** is the share of the expected answer's key words in the answer,
  with every number required. A wrong date, name or number scores near 0. It's strict:
  the correct but terse "27" scores 0.14 against "27 days of paid annual leave per year".
- **Faithfulness:** most of each answer sentence's key words, and all its numbers, appear
  in one source passage.
- **Source precision** is the share of listed sources that contain the answer.
- **Confidence error** comes mostly from correct answers marked Low: they came from weak
  matches, so the app asks you to check them. Low means "check this", not "wrong".
- Web search was off for this test, so it doesn't measure web search.
- Time per question varied between runs (6-15 s median), depending on what else the PC was
  running.

### When to search the web

![Correct web-search decisions](docs/routing.png)

38 separate questions, none of them in the test above: 18 answered by the sample files,
10 related but not answered, and 10 unrelated. This runs the app's real question flow
with web search stubbed out, so nothing is sent. The thresholds were chosen on this set,
so these numbers are optimistic.

This decision was the hardest part to get right. An early bug passed reranker scores
through a sigmoid twice, so unrelated text scored 0.5 and no threshold could separate
anything. After fixing that, requiring two strong passages kept only 2 of the 18
answerable questions with the files, because most answers sit in one passage. The
reranker also scores short OCR and speech text near zero: it gave the sign's exact WiFi
password 0.076. Accepting one strong passage, or a passage containing nearly all the
question's key words, brought it to 16 of 18 (89%). The two still missed need a single
speech segment and a URL. Without the reranker, the app rarely notices when your files
don't have the answer, so keep it on.

### Search settings

![Retrieval quality with and without the reranker](docs/retrieval_ab.png)

On 20 questions, the best ranking came without the reranker (nDCG 0.974, BM25 weight
0.3), but that's the best of 12 settings tried on the same questions. The default (0.5,
reranker on) scores 0.92. Without the reranker, search is much faster (about 50 ms vs
several seconds per question on the CPU), but its scores can't drive the web-search
decision above.

### Scale

![Search time and memory up to 100,000 chunks](docs/scale.png)

At 100,000 chunks, search still found all 6 planted test facts (Hit@4 = 1.0), with a
median time of 211 ms. An earlier version found none of them past about 32,000 chunks:
counting the stored chunks loaded every ID, Chroma rejected the query ("too many SQL
variables"), and search treated the database as empty. Counting directly fixed it: at
100,000 chunks, from 0 of 6 facts in 1,364 ms to 6 of 6 in 211 ms. This shows the index
works at that size, not that ranking is hard: the filler uses random vectors, the planted
facts share no words with it, and the reranker is off.

## Tech stack

| Part | Tool |
|---|---|
| Agent workflow | LangGraph |
| Language model | Ollama, `qwen2.5:3b` |
| Embeddings | Ollama, `nomic-embed-text` |
| Vector search | ChromaDB |
| Keyword search | SQLite FTS5 (BM25) |
| Reranker | `BAAI/bge-reranker-base` |
| PDF and text files | unstructured, PyMuPDF |
| Image text (OCR) | Tesseract |
| Audio and video | faster-whisper, ffmpeg |
| Web search | Tavily |
| App | Streamlit |
| Testing | pytest, Playwright (Edge), GitHub Actions |

Written in Python: about 2,800 lines for the app (`src/`, `app.py`, `config.py`), 1,000
for the evaluation scripts and 2,100 for the tests.

## Setup

For Windows 10/11, using PowerShell. Use Python 3.10, 3.11 or 3.12.

**1. Install the tools**, then open a new terminal:

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Ollama.Ollama
winget install -e --id Gyan.FFmpeg
winget install -e --id UB-Mannheim.TesseractOCR
```

**2. Download the models:**

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

**3. Install the project:**

```powershell
git clone https://github.com/mandeepnh5/agentic-multimodal-rag.git
cd agentic-multimodal-rag
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process Bypass`
and try again.

**4. Optional:** for web search, add a [Tavily](https://tavily.com) key to `.env` as
`TAVILY_API_KEY`.

**5. Check the setup and start the app:**

```powershell
python -m config --check
streamlit run app.py
```

The app opens at http://localhost:8501 and only accepts connections from this PC. Click
**Try the sample files** to load the examples. Web search stays off until you turn it on
in the sidebar. The Whisper and reranker models download
the first time they're needed, so the first upload and first question take longer.

### Use it from Python

```python
from src.pipeline import get_pipeline

pipe = get_pipeline()
pipe.ingest("eval/sample_docs/aurora_handbook.txt")
print(pipe.ask("What is the SR-7's maximum payload?", allow_web=False)["rendered"])
```

## Settings

Change these in `.env`, then restart the app. See [.env.example](.env.example) for more.

| Setting | Default | What it does |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model that writes the answers |
| `WHISPER_MODEL` | `base` | Speech model: `tiny`, `base` or `small` |
| `USE_RERANKER` | `1` | Needed to decide when to search the web; `0` is faster |
| `ENABLE_WEB_SEARCH` | `1` | `0` turns web search off completely, even in the app |
| `WEB_CACHE_HOURS` | `6` | How long a web result is reused |
| `TAVILY_MAX_CALLS_PER_SESSION` | `20` | Web searches allowed per browser session |
| `RETRIEVAL_K` | `4` | Passages sent to the model (`SEGMENT_K`, default 8, for audio/video) |
| `VOICE_WHISPER_MODEL` | `medium` | Speech model for spoken questions in voice mode |
| `PIPER_VOICE` | `en_US-lessac-medium` | Voice used to read answers aloud |

## Privacy

- Files, the index and the models stay on your PC.
- Web search is off in each new app session. When you turn it on, a question your files
  can't answer is sent to Tavily. Saved web results store a hash, not your question, and
  "Remove all files" deletes them.
- Usage statistics and telemetry are turned off for Streamlit, Chroma and unstructured.
- The models are downloaded from Hugging Face and Ollama the first time; after that they
  load from the local cache.
- Audio and video files you add are copied into the library folder (`chroma_db\media`) so
  voice mode can play clips from them. Removing a file removes its copy.

## Tests and evaluation

326 unit tests (95% coverage) run on every push in GitHub Actions, on Windows with Python
3.10, 3.11 and 3.12. Most replace Ollama and the speech and OCR models with stand-ins, so
they need no models; others run against the real Chroma database and real PDFs on your
PC. `eval\app_check.py` uses the app in Microsoft Edge the way a person would: adding
the sample files, asking questions, uploading, deleting, using two tabs, and checking that
other devices can't connect; with `--voice` it also speaks questions into Edge's
microphone and checks the answers, clips and delete confirmation. The app runs locally on Windows; there's no Docker image or
hosted version, because the point is keeping your files on your own PC.

```powershell
pytest                                                   # 326 tests, no models needed
pip install playwright; python eval\app_check.py        # add --web and/or --voice
python eval\voice_eval.py --output eval\voice.json      # voice mode's action choice
python eval\run_eval.py --no-web --output eval\baseline.json
python eval\routing_eval.py --output eval\routing.json
ollama pull mxbai-embed-large                            # used by retrieval_ab.py
python eval\retrieval_ab.py --output eval\retrieval_ab.json
python eval\scale_test.py --output eval\scale.json
python eval\make_charts.py                               # redraw the charts
```

The evaluation scripts use their own temporary database, so your files aren't affected.

## Project structure

```
app.py               Streamlit app
config.py            Settings and setup check
src/
  flow.py            LangGraph workflow
  pipeline.py        ingest() and ask()
  retrieval.py       Combined search and reranking
  vectorstore.py     Chroma storage
  lexical.py         SQLite keyword search
  fusion.py          Combines file and web evidence
  synthesis.py       Sources and confidence
  grounding.py       Checks that an answer's numbers appear in its sources
  loaders/           PDF, image, audio and video loaders
  agents/            Question analysis, web results and answer writing
  tools/             Web search and the "enough information?" check
  voice/             Voice mode: speech, the agent that picks actions, clips
eval/                Evaluation scripts, questions, sample files, results and app_check.py
tests/               Automated tests
docs/                Charts and screenshot
```

## Limitations

- The evaluation sets are small (23 and 38 questions), so treat the scores as a rough guide.
- Some correct answers are marked Low confidence, and a wrong name can still be marked
  High: the number check only covers numbers.
- Typed questions are answered on their own; only voice mode uses earlier messages.
- A summary reads the first 12 passages of the file it names ("summarize the handbook"),
  so long files are only partly summarized.
- Speech recognition can get words wrong. For example, "Claude" became "Cloud" in a test
  video.
- It's designed for one person on one PC, with no logins or separate user accounts.
