from src.fusion import fuse_context


def test_kb_priority_ordering(make_chunk):
    kb = [make_chunk("knowledge base unique passage about robots", page=1)]
    web = [{"title": "T", "url": "http://x", "snippet": "a totally different web passage"}]
    out = fuse_context(kb, web)
    assert out[0].origin == "Knowledge Base"
    assert out[1].origin == "Internet"


def test_near_duplicates_dropped(make_chunk):
    kb = [make_chunk("the sr7 robot carries eighty five kilograms of payload", page=1)]
    web = [{"title": "T", "url": "u", "snippet": "the sr7 robot carries eighty five kilograms of payload"}]
    out = fuse_context(kb, web)
    assert len(out) == 1  # web dup removed


def test_char_budget_trims(make_chunk):
    kb = [make_chunk("x" * 100, page=i) for i in range(50)]
    out = fuse_context(kb, [], char_budget=250)
    assert sum(len(e.text) for e in out) <= 300
    assert len(out) < 50


def test_empty_text_skipped(make_chunk):
    kb = [make_chunk("   ", page=1), make_chunk("real content here", page=2)]
    out = fuse_context(kb, [])
    assert len(out) == 1


def test_contradicting_web_dropped(make_chunk):
    # KB says 85 kg; web says 90 kg for the same SR-7 payload -> web dropped (KB wins).
    kb = [make_chunk("The SR-7 robot has a maximum payload of 85 kilograms.", page=1)]
    web = [{"title": "Spec", "url": "u",
            "snippet": "The SR-7 robot has a maximum payload of 90 kilograms."}]
    out = fuse_context(kb, web)
    assert len(out) == 1
    assert out[0].origin == "Knowledge Base"


def test_noncontradicting_web_kept(make_chunk):
    # Different topic entirely -> web kept.
    kb = [make_chunk("The SR-7 robot has a maximum payload of 85 kilograms.", page=1)]
    web = [{"title": "News", "url": "u",
            "snippet": "Rotterdam port handled 14 million containers in 2023."}]
    out = fuse_context(kb, web)
    assert len(out) == 2
