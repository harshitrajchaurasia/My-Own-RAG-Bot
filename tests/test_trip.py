"""Offline checks of the answer pipeline the UI draws as a train (fake models, no keys, no spend).
Run: docker run --rm -v $PWD/app:/app/app:ro -v $PWD/tests:/app/tests:ro -e PYTHONPATH=/app -e ANTHROPIC_API_KEY=x -e XAI_API_KEY=x -e BUDGET_FILE=/tmp/b.json quillshift:local python tests/test_trip.py"""
import asyncio

import app.rag as rag

QUOTE = "Every LLM call is metered against a fixed dollar budget, with a daily cap"


async def fake_claude(model, system, messages, web):
    assert "[1] (QuillShift-Architecture.md)" in system, "passages must be numbered with their file"
    assert ("Web search is available" in system) == web
    yield {"kind": "thinking", "text": "The budget is in Key Features."}
    if web:
        yield {"kind": "search", "query": "anthropic web search price"}
        yield {"kind": "results", "results": [{"title": "Pricing", "url": "https://example.com/p"}]}
    for t in ["Spend is capped [1].\n\n", f"> {QUOTE} [1]\n\n", "> This sentence is not in the document at all [2]\n\n", "See [9]."]:
        yield {"kind": "text", "text": t}
    if web:
        yield {"kind": "cited", "sources": [{"url": "https://example.com/p", "title": "Pricing"}]}
    cost = rag.record_usage(model, 2000, 100, 1 if web else 0)
    yield {"kind": "final", "input_tokens": 2000, "output_tokens": 100, "searches": 1 if web else 0,
           "cost": cost, "truncated": False}


async def declining_claude(model, system, messages, web):
    yield {"kind": "text", "text": "Partial "}
    raise rag._Declined(model)


async def fake_grok(entry, prompt_value):
    yield {"kind": "text", "text": "Grok answer [1]."}
    yield {"kind": "final", "input_tokens": 900, "output_tokens": 5, "searches": 0, "cost": 0.0, "truncated": False}


async def run(question, **kw):
    sid = rag.new_session()
    rag.load_demo(sid)
    return [e async for e in rag.chat_stream(sid, question, **kw)]


def test_hybrid_and_checks():
    sid = rag.new_session()
    rag.load_demo(sid)
    s = rag._sessions[sid]
    docs, scores, via = rag._retrieve_scored(s, "What is the daily cap on spend?")
    assert len(docs) == len(scores) == len(via) and all(0 <= x <= 1 for x in scores)
    assert any("daily cap" in d.page_content for d in docs)
    c = rag.check_answer(f'> {QUOTE.upper()} [1]\n\nIt says "nothing like this appears in the document text". [2][7]',
                         s["plain"], 3)
    assert c["quotes_found"] and len(c["quotes_missing"]) == 1, c
    assert c["citations"] == 3 and c["bad_citations"] == [7], c
    # "..." splits a quote into parts, each must be found
    assert rag.check_answer("> Every LLM call is metered ... with a daily cap", s["plain"], 1)["quotes_found"]


def test_train_with_web():
    rag._stream_claude = fake_claude
    ev = asyncio.run(run("How is spend kept in check?", model="claude-sonnet-5-5", web=True))
    plan = [s["id"] for s in ev[0]["stops"]]
    assert plan == ["read", "search", "gather", "think", "web", "write", "check", "done"], plan
    steps = [e["id"] for e in ev if e["type"] == "step"]
    assert list(dict.fromkeys(steps)) == ["read", "search", "gather", "think", "web", "write", "check", "done"], steps
    assert any(e.get("thought") for e in ev), "thinking summary must reach the train"
    assert any(e.get("web_hits") for e in ev)
    done = ev[-1]
    assert done["type"] == "done" and done["answer"].endswith("[W1]"), done["answer"]
    assert done["web_sources"] == [{"url": "https://example.com/p", "title": "Pricing"}]
    assert done["check"]["quotes_found"] and done["check"]["quotes_missing"] and done["check"]["bad_citations"] == [9]
    # 2000 in at $2/M + 100 out at $10/M + one search at 1 cent = $0.015
    assert done["stats"]["cents"] == 1.5, done["stats"]


def test_no_web_for_grok_and_fallback():
    rag._stream_claude, rag._stream_langchain = fake_claude, fake_grok
    ev = asyncio.run(run("How is spend kept in check?", model=rag.get_model_choices()[-1]["id"], web=True))
    assert "web" not in [s["id"] for s in ev[0]["stops"]], "Grok has no web search"
    rag._stream_claude, rag._stream_langchain = declining_claude, fake_grok
    ev = asyncio.run(run("Anything?", model="claude-haiku-5-5"))
    assert {"type": "reset"} in ev, "partial text from the declined model must be dropped"
    assert ev[-1]["answer"] == "Grok answer [1]." and ev[-1]["model"].startswith("grok")


def test_unknown_model_rejected():
    try:
        asyncio.run(run("x", model="gpt-9"))
    except ValueError:
        return
    raise AssertionError("unknown model accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
