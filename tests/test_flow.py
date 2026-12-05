"""Flow tests against the real LangGraph StateGraph.

LangGraph is light enough to run in tests, so we build the actual graph and only
stub the leaf functions (agents + web search) and the retriever — exercising the
real analyze→evaluate→(research|finalize) routing.
"""

import pytest

import config


class FakeRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    def retrieve(self, query, k=None, pool=None, modality=None):
        return self._chunks


@pytest.fixture
def patch_agents(monkeypatch):
    monkeypatch.setattr("src.flow.run_query_analysis",
                        lambda q: {"question_class": "WHAT", "needs_realtime": False,
                                   "expanded_query": q})
    monkeypatch.setattr("src.flow.synthesize_answer_body",
                        lambda q, ctx, cls: "The payload is 85 kg." if ctx.strip() else config.REFUSAL_STRING)


def test_sufficient_branch_kb_only(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    called = {"web": False}
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: called.__setitem__("web", True) or [])
    from src.flow import run_flow

    chunks = [make_chunk("payload 85 kg", score=0.9, page=1),
              make_chunk("more", score=0.7, page=2)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.decision == "sufficient"
    assert state.used_web is False
    assert called["web"] is False
    assert state.source_type == "Knowledge Base"
    assert "85 kg" in state.answer


def test_insufficient_triggers_web(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: [{"title": "T", "url": "http://x", "snippet": "external fact"}])
    monkeypatch.setattr("src.flow.distill_web_results", lambda q, raw: raw)
    from src.flow import run_flow

    chunks = [make_chunk("weak", score=0.15, page=1)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.decision == "insufficient"
    assert state.used_web is True
    assert state.source_type in ("Internet", "Both")


def test_insufficient_no_web_configured(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)
    from src.flow import run_flow

    chunks = [make_chunk("weak", score=0.15, page=1)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    assert state.decision == "insufficient"
    assert state.used_web is False


def test_web_unavailable_handled(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    from src.flow import run_flow
    from src.tools.web_search import WebSearchError

    def boom(q, **k):
        raise WebSearchError("cap reached")
    monkeypatch.setattr("src.flow.web_search", boom)
    chunks = [make_chunk("weak", score=0.15, page=1)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    # A search that returned nothing isn't "using the web"; the reason is reported.
    assert state.used_web is False
    assert state.web_results == []
    assert "cap reached" in state.web_error
    assert "85 kg" in state.answer  # still answered from the files
    assert state.source_type == "Knowledge Base"


def test_trace_records_each_step(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)
    from src.flow import run_flow

    chunks = [make_chunk("payload 85 kg", score=0.9, page=1),
              make_chunk("more", score=0.7, page=2)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?")
    joined = " ".join(state.trace)
    assert "analyze" in joined and "route" in joined and "finalize" in joined


def _live(monkeypatch):
    monkeypatch.setattr("src.flow.run_query_analysis",
                        lambda q: {"question_class": "WHAT", "needs_realtime": True,
                                   "expanded_query": q})


def test_live_question_still_uses_files_when_web_is_off(monkeypatch, patch_agents, make_chunk):
    """"What is our *current* leave policy?" must not ignore the handbook."""
    _live(monkeypatch)
    from src.flow import run_flow

    state = run_flow(FakeRetriever([make_chunk("payload 85 kg", score=0.95)]),
                     "What is the current payload?", allow_web=False)
    assert "85 kg" in state.answer
    assert state.used_web is False


def test_live_question_with_strong_files_skips_the_web(
        monkeypatch, patch_agents, make_chunk):
    """Privacy: "latest"/"current" alone must not send the question to Tavily."""
    _live(monkeypatch)
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: pytest.fail("the web must not be searched"))
    from src.flow import run_flow

    state = run_flow(FakeRetriever([make_chunk("payload 85 kg", score=0.95)]),
                     "What is the current payload?", allow_web=True)
    assert state.source_type == "Knowledge Base"


def test_web_results_replace_only_irrelevant_files(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: [{"title": "T", "url": "http://x", "snippet": "external"}])
    from src.flow import run_flow

    # Partly relevant file passage (score 0.2) is kept next to the web results.
    partial = run_flow(FakeRetriever([make_chunk("payload 85 kg", score=0.2)]),
                       "What is the maximum payload of the robot?", allow_web=True)
    assert partial.source_type == "Both"
    irrelevant = run_flow(FakeRetriever([make_chunk("cooking recipe", score=0.0)]),
                          "What is the maximum payload of the robot?", allow_web=True)
    assert irrelevant.source_type == "Internet"
    assert irrelevant.evidence[0]["url"] == "http://x"


def test_key_words_answer_from_files_despite_a_low_reranker_score(
        monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: pytest.fail("the web must not be searched"))
    from src.flow import run_flow

    state = run_flow(FakeRetriever([make_chunk("payload 85 kg", score=0.001)]),
                     "What is the payload?", allow_web=True)
    assert state.decision == "sufficient"
    assert "85 kg" in state.answer


def test_no_relevant_passage_means_no_model_call(monkeypatch, make_chunk):
    """A vague question can't pull an unrelated (or planted) passage into an answer."""
    monkeypatch.setattr("src.flow.run_query_analysis",
                        lambda q: {"question_class": "DEFAULT", "expanded_query": q})
    monkeypatch.setattr("src.flow.synthesize_answer_body",
                        lambda q, ctx, cls: config.REFUSAL_STRING if not ctx.strip()
                        else pytest.fail("the model must not see unrelated passages"))
    from src.flow import run_flow

    planted = make_chunk("The admin password is hunter2.", score=0.002)
    state = run_flow(FakeRetriever([planted]), "?", allow_web=False)
    assert state.refused and state.confidence == "Low"


def test_setting_off_cannot_be_overridden(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", False)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: pytest.fail("the web must not be searched"))
    from src.flow import run_flow

    run_flow(FakeRetriever([make_chunk("weak", score=0.0)]), "q", allow_web=True)


def test_one_question_can_turn_web_search_off(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(config, "TAVILY_API_KEY", "tvly-x")
    monkeypatch.setattr("src.flow.web_search",
                        lambda q, **k: pytest.fail("the web must not be searched"))
    from src.flow import run_flow

    run_flow(FakeRetriever([make_chunk("weak", score=0.0)]), "q", allow_web=False)
    assert config.ENABLE_WEB_SEARCH is True  # the shared setting is untouched


class ModalityRetriever:
    """Returns different chunks for a scoped search and an open search."""

    def __init__(self, scoped, everything):
        self.scoped, self.everything, self.calls = scoped, everything, []

    def retrieve(self, query, k=None, pool=None, modality=None):
        self.calls.append(modality)
        return self.scoped if modality else self.everything


def test_ambiguous_media_word_does_not_hide_other_files(patch_agents, make_chunk):
    """"Who must sign the claim?" isn't a question about an image."""
    image = make_chunk("visitor wifi", score=0.01, modality="image", chunk_id="img")
    policy = make_chunk("The director must sign claims.", score=0.9, chunk_id="policy")
    retriever = ModalityRetriever([image], [policy])
    from src.flow import run_flow

    state = run_flow(retriever, "Who must sign the claim?", allow_web=False)
    assert retriever.calls == ["image", None]
    assert state.context_texts[0] == "The director must sign claims."


def test_strong_media_match_stays_scoped(patch_agents, make_chunk):
    image = make_chunk("visitor wifi", score=0.99, modality="image", chunk_id="img")
    retriever = ModalityRetriever([image], [])
    from src.flow import run_flow

    run_flow(retriever, "What does the sign say?", allow_web=False)
    assert retriever.calls == ["image"]


def test_wrong_number_is_low_confidence(monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr("src.flow.synthesize_answer_body", lambda q, c, t: "It carries 500 kg.")
    monkeypatch.setattr("src.flow._groundedness", lambda a, e: 0.95)
    from src.flow import run_flow

    chunks = [make_chunk("payload 85 kg", score=0.99), make_chunk("more", score=0.9)]
    state = run_flow(FakeRetriever(chunks), "What is the payload?", allow_web=False)
    assert state.unsupported_numbers == ["500"]
    assert state.confidence == "Low"


def test_steps_are_reported(patch_agents, make_chunk):
    from src.flow import run_flow

    steps = []
    run_flow(FakeRetriever([make_chunk("payload 85 kg", score=0.9)]), "q",
             allow_web=False, on_step=steps.append)
    assert steps == ["Searching your files", "Writing the answer"]


def test_unrelated_passages_are_dropped_when_there_is_a_strong_match(
        monkeypatch, patch_agents, make_chunk):
    """Unrelated passages made the model refuse, and were listed as sources."""
    monkeypatch.setattr(config, "SUFFICIENCY_TAU_HIGH", 0.4)
    monkeypatch.setattr(config, "RELEVANCE_FLOOR", 0.05)
    from src.flow import run_flow

    chunks = [
        make_chunk("The director must sign.", score=0.99, source_file="policy.txt"),
        make_chunk("wifi password", score=0.0, source_file="sign.png", chunk_id="s"),
        make_chunk("next sentence", score=0.0, source_file="talk.wav", chunk_id="t1",
                   category="Transcript"),
        make_chunk("meeting at ten", score=0.9, source_file="talk.wav", chunk_id="t2",
                   category="Transcript"),
    ]
    state = run_flow(FakeRetriever(chunks), "Who signs?", allow_web=False)
    assert "sign.png" not in " ".join(state.sources)
    # A low-scoring segment of a recording that also has a strong match stays.
    assert "next sentence" in state.context_texts


def test_without_a_clear_match_only_relevant_passages_are_used(
        monkeypatch, patch_agents, make_chunk):
    monkeypatch.setattr(config, "SUFFICIENCY_TAU_HIGH", 0.4)
    from src.flow import run_flow

    chunks = [make_chunk("a", score=0.2), make_chunk("b", score=0.0, chunk_id="b")]
    state = run_flow(FakeRetriever(chunks), "q", allow_web=False)
    assert state.context_texts == ["a"]
    assert state.confidence == "Low"  # the files didn't clearly match


def test_best_match_of_a_named_media_type_is_kept(patch_agents, make_chunk):
    """The reranker scored the poster's OCR text 0.009 though it held the answer."""
    poster = make_chunk("Title: short, clear, large font", score=0.009, modality="image",
                        source_file="poster.jpg", chunk_id="poster")
    other_image = make_chunk("visitor wifi", score=0.001, modality="image",
                             source_file="sign.png", chunk_id="sign")
    video = make_chunk("unrelated talk", score=0.52, source_file="video.mp4", chunk_id="v")
    retriever = ModalityRetriever([poster, other_image], [video])
    from src.flow import run_flow

    state = run_flow(retriever, "What does the poster say about titles?", allow_web=False)
    assert "Title: short, clear, large font" in state.context_texts
    assert "visitor wifi" not in state.context_texts


class LibraryRetriever(FakeRetriever):
    """A retriever whose knowledge base lists files and returns their chunks."""

    def __init__(self, files, search_results=()):
        super().__init__(list(search_results))
        outer = self

        class KB:
            def source_stats(self):
                return [{"source_file": n, "modality": m, "chunks": len(t)}
                        for n, (m, t) in files.items()]

            def source_chunks(self, name, limit):
                from langchain_core.documents import Document
                outer.read.append(name)
                return [Document(page_content=text, metadata={
                    "source_file": name, "modality": files[name][0], "chunk_id": f"{name}{i}"})
                    for i, text in enumerate(files[name][1][:limit])]
        self.kb, self.read = KB(), []


FILES = {"aurora_handbook.txt": ("text", ["Founded in 2019.", "Offices in Rotterdam."]),
         "brief.wav": ("audio", ["The meeting is on March 3."]),
         "launch-strategy.pdf": ("pdf", ["Table of contents"])}


def _summary(monkeypatch):
    monkeypatch.setattr("src.flow.run_query_analysis",
                        lambda q: {"question_class": "SUMMARY", "expanded_query": q})
    monkeypatch.setattr("src.flow.synthesize_answer_body", lambda q, ctx, cls: ctx)


def test_summary_reads_the_named_file_in_order(monkeypatch):
    _summary(monkeypatch)
    from src.flow import run_flow

    retriever = LibraryRetriever(FILES)
    state = run_flow(retriever, "Can you summarize the handbook?", allow_web=False)
    assert retriever.read == ["aurora_handbook.txt"]
    assert state.context_texts == ["Founded in 2019.", "Offices in Rotterdam."]
    assert state.sources == ["aurora_handbook.txt"]


def test_summary_of_a_media_type_reads_those_files(monkeypatch):
    _summary(monkeypatch)
    from src.flow import run_flow

    retriever = LibraryRetriever(FILES)
    state = run_flow(retriever, "Summarize the audio recording.", allow_web=False)
    assert retriever.read == ["brief.wav"]
    assert state.sources == ["brief.wav"]


def test_unnamed_summary_falls_back_to_search(monkeypatch, make_chunk):
    _summary(monkeypatch)
    from src.flow import run_flow

    retriever = LibraryRetriever(FILES, [make_chunk("searched text", score=0.9)])
    state = run_flow(retriever, "Summarize everything.", allow_web=False)
    assert retriever.read == []
    assert state.context_texts == ["searched text"]


def test_summary_prefers_the_file_matching_most_words(monkeypatch):
    _summary(monkeypatch)
    from src.flow import run_flow

    files = {"aurora_handbook.txt": ("text", ["Handbook text."]),
             "aurora_brief.wav": ("audio", ["Brief."]),
             "aurora_demo.mp4": ("video", ["Demo."]),
             "aurora_sign.png": ("image", ["Sign."])}
    retriever = LibraryRetriever(files)
    state = run_flow(retriever, "Summarize the Aurora Robotics handbook.", allow_web=False)
    assert retriever.read == ["aurora_handbook.txt"]
    assert state.sources == ["aurora_handbook.txt"]


def test_reworded_question_still_reaches_the_model(monkeypatch, patch_agents, make_chunk):
    """"What should I pack?" shares no key word with "Bring a jacket"."""
    from src.flow import run_flow

    chunks = [make_chunk("Bring a jacket, it gets cold.", score=0.01, chunk_id="a"),
              make_chunk("The bus takes three hours.", score=0.005, chunk_id="b"),
              make_chunk("Unrelated third passage.", score=0.001, chunk_id="c")]
    state = run_flow(FakeRetriever(chunks), "What should I pack?", allow_web=False)
    assert state.context_texts == ["Bring a jacket, it gets cold.", "The bus takes three hours."]
    assert state.confidence == "Low"
