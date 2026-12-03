"""Grep agent (D1b): grep and open pick the evidence; the shared spine answers."""

import asyncio
from types import SimpleNamespace

import pytest
from aieng.advanced_rag.corpora.musique import Passage
from aieng.advanced_rag.retrieval.interface import ScopeUnsupported
from synthesis_lab.grep_agent import GREP_AGENT_ARM, GrepAgentAnswerer


PASSAGES = [Passage(f"p{i}", f"Title {i}", f"Filler passage number {i}.") for i in range(8)]
PASSAGES[2] = Passage("p2", "Beacon", "Mira wrote Beacon.")
PASSAGES[5] = Passage("p5", "Mira", "Mira was born in Oslo.")


def _complete(prompts):
    def complete(prompt):
        prompts.append(prompt)
        return '{"answer":"Oslo","sources":[1,2],"not_stated":false}'

    return complete


def _agent(calls, *, exhausted=False):
    """Return a stand-in for arun_session that drives the session's real tools."""

    async def run_session(question, session, *, model, corpus_description, **options):
        for name, arguments in calls:
            session.call(name, arguments)
        return SimpleNamespace(
            answer="Oslo (agent)",
            read_ids=session.trace.read_ids,
            seen_ids=session.trace.seen_ids,
            trace=session.trace.to_list(),
            model_calls=len(calls) + 1,
            tool_calls=len(calls),
            exhausted=exhausted,
            nudged=False,
            options=options,
        )

    return run_session


def test_opened_passages_go_to_the_shared_spine():
    prompts = []
    calls = [
        ("grep", {"pattern": "Beacon"}),
        ("open", {"doc_id": "p2"}),
        ("grep", {"pattern": "Mira was born"}),
        ("open", {"doc_id": "p5"}),
    ]
    agent = GrepAgentAnswerer(PASSAGES, _complete(prompts), _agent(calls), model="m")
    result = agent.answer("q1", "Where was Beacon's author born?")
    trace = agent.traces["q1"]
    assert result.answer.text == "Oslo"  # the spine's answer, not the agent's
    assert trace["agent_answer"] == "Oslo (agent)"
    assert trace["read_ids"] == ["p2", "p5"] and trace["generation_ids"] == ["p2", "p5"]
    assert trace["retrieved_ids"][:2] == ["p2", "p5"]
    assert set(trace["generation_ids"]) <= set(trace["retrieved_ids"])
    assert trace["stop_reason"] == "answered"
    assert any("Mira was born in Oslo." in p for p in prompts)


def test_previews_top_up_the_opened_passages():
    # Opened first, then passages seen in grep previews, up to five.
    calls = [("grep", {"pattern": "Filler passage number [0-3]"}), ("open", {"doc_id": "p5"})]
    agent = GrepAgentAnswerer(PASSAGES, _complete([]), _agent(calls), model="m")
    agent.answer("q", "Where?")
    trace = agent.traces["q"]
    assert trace["read_ids"] == ["p5"]
    assert trace["generation_ids"] == ["p5", "p0", "p1", "p3"]


def test_previews_stand_in_when_nothing_was_opened():
    agent = GrepAgentAnswerer(PASSAGES, _complete([]), _agent([("grep", {"pattern": "Oslo"})]), model="m")
    agent.answer("q", "Where?")
    assert agent.traces["q"]["read_ids"] == []
    assert agent.traces["q"]["generation_ids"] == ["p5"]


def test_no_evidence_abstains_and_the_limit_is_recorded():
    agent = GrepAgentAnswerer(PASSAGES, _complete([]), _agent([("grep", {"pattern": "Atlantis"})]), model="m")
    result = agent.answer("q", "Where is Atlantis?")
    assert result.abstained and agent.traces["q"]["stop_reason"] == "no_evidence"
    limited = GrepAgentAnswerer(
        PASSAGES, _complete([]), _agent([("open", {"doc_id": "p5"})], exhausted=True), model="m"
    )
    limited.answer("q", "Where?")
    assert limited.traces["q"]["stop_reason"] == "model_call_limit"


def test_evidence_budget_caps_the_generation_context():
    calls = [("open", {"doc_id": f"p{i}"}) for i in range(7)]
    agent = GrepAgentAnswerer(PASSAGES, _complete([]), _agent(calls), model="m")
    agent.answer("q", "Where?")
    assert agent.traces["q"]["generation_ids"] == ["p0", "p1", "p2", "p3", "p4"]


def test_arm_scope_and_options():
    assert GREP_AGENT_ARM.tools == ("grep", "open") and GREP_AGENT_ARM.max_model_calls == 10
    seen = {}

    async def run_session(question, session, *, model, corpus_description, **options):
        seen.update(options, model=model, tools=sorted(f.__name__ for f in session.tools))
        return SimpleNamespace(
            answer="", read_ids=[], seen_ids=[], trace=[], model_calls=1, tool_calls=0, exhausted=False, nudged=False
        )

    agent = GrepAgentAnswerer(PASSAGES, _complete([]), run_session, model="qwen", session_options={"max_tokens": 9})
    asyncio.run(agent.aanswer("q", "Where?"))
    assert seen["model"] == "qwen" and seen["max_tokens"] == 9
    assert seen["tools"] == ["grep", "open"]  # no vector search in this arm
    with pytest.raises(ScopeUnsupported):
        agent.answer("q", "Where?", scope="doc")
    with pytest.raises(ValueError, match="duplicate"):
        GrepAgentAnswerer([PASSAGES[0], PASSAGES[0]], _complete([]), run_session, model="m")
