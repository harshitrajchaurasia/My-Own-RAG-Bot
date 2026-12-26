"""Offline check of the streamed steps the UI draws as a train (fake model, no keys, no spend).
Run: docker run --rm -v $PWD/app:/app/app:ro -v $PWD/tests:/app/tests:ro -e PYTHONPATH=/app -e ANTHROPIC_API_KEY=x -e BUDGET_FILE=/tmp/b.json quillshift:local python tests/test_trip.py"""
import asyncio
import types

import app.rag as rag


class FakeLLM:
    def __init__(self, model):
        self.callbacks = [rag._Meter(model)]

    async def astream(self, prompt):
        for w in ["Budget ", "is ", "$5."]:
            yield types.SimpleNamespace(text=w)
        msg = types.SimpleNamespace(usage_metadata={"input_tokens": 1000, "output_tokens": 10})
        self.callbacks[0].on_llm_end(types.SimpleNamespace(generations=[[types.SimpleNamespace(message=msg)]]))


async def run():
    rag._get_llm = lambda **k: FakeLLM("claude-sonnet-5-5")
    sid = rag.new_session()
    rag.load_demo(sid)
    events = [e async for e in rag.chat_stream(sid, "What is the budget?")]
    steps = [e["id"] for e in events if e["type"] == "step"]
    assert list(dict.fromkeys(steps)) == ["read", "search", "gather", "ask", "write", "done"], steps
    hits = next(e["hits"] for e in events if e.get("id") == "gather")
    assert hits and all(0 <= h["score"] <= 1 for h in hits), hits
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    done = events[-1]
    assert done["type"] == "done" and done["answer"] == "Budget is $5."
    # 1000 in at $2/M + 10 out at $10/M = $0.0021 = 0.21 cents
    assert done["stats"]["cents"] == 0.21 and done["stats"]["output_tokens"] == 10, done["stats"]
    print("ok", steps)


asyncio.run(run())
