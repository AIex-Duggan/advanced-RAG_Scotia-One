"""Token budget (D2): every method fills its context in rank order up to the budget."""

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest
from aieng.advanced_rag.corpora.musique import Passage
from synthesis_lab.budget import BUDGET_RETRIEVAL_DEPTH, TokenBudget
from synthesis_lab.decomposition import DecompositionAnswerer
from synthesis_lab.grep_agent import GrepAgentAnswerer
from synthesis_lab.ircot import IRCoTAnswerer
from synthesis_lab.methods import DenseAnswerer


ANSWER = '{"answer":"Oslo","sources":[1],"not_stated":false}'

#: Fifty passages; passage i has i % 4 + 2 words of text, so sizes vary.
PASSAGES = [Passage(f"p{i}", f"T{i}", " ".join(["Oslo"] * (i % 4 + 2))) for i in range(50)]


def words(text):
    return len(text.split())


def budget(tokens):
    return TokenBudget.for_passages(tokens, PASSAGES, words, tokenizer="words")


def ranked_vectors():
    """Return unit vectors that rank p0, p1, p2, ... against the query [1, 0]."""
    return np.asarray([[math.cos(i * 0.01), math.sin(i * 0.01)] for i in range(len(PASSAGES))], dtype=np.float32)


def encode(queries):
    return [[1.0, 0.0] for _ in queries]


def recording(prompts):
    def complete(prompt):
        prompts.append(prompt)
        return ANSWER

    return complete


def test_fit_takes_a_prefix_and_stops_at_the_first_passage_that_does_not_fit():
    rule = TokenBudget(10, {"a": 4, "b": 5, "c": 3, "d": 1})
    assert rule.fit(["a", "b", "c", "d"]) == ["a", "b"]  # c would make 12; d is not skipped to
    assert rule.used(["a", "b"]) == 9
    assert TokenBudget(2, {"a": 4, "b": 1}).fit(["a", "b"]) == ["a"]  # the first always goes in
    assert rule.fit([]) == []
    with pytest.raises(ValueError, match="positive"):
        TokenBudget(0, {})


def test_counts_are_title_and_text_as_the_reader_sees_them():
    # passage_text is "title\ntext": one title word plus the text's words.
    assert budget(100).counts["p0"] == 1 + 2 and budget(100).counts["p3"] == 1 + 5
    assert budget(100).describe()["tokens"] == 100


def test_dense_fills_the_context_up_to_the_budget():
    prompts = []
    rule = budget(20)
    dense = DenseAnswerer(PASSAGES, ranked_vectors(), encode, recording(prompts), budget=rule)
    result = dense.answer("q", "Where?")
    trace = dense.traces["q"]
    # p0..p3 cost 3, 4, 5, 6 = 18; p4 (3 more) would make 21.
    assert trace["generation_ids"] == ["p0", "p1", "p2", "p3"]
    assert trace["generation_tokens"] == 18
    assert len(result.retrieved_ids) == BUDGET_RETRIEVAL_DEPTH
    assert "T3\n" in prompts[0] and "T4\n" not in prompts[0]


def test_without_a_budget_dense_still_sends_five():
    dense = DenseAnswerer(PASSAGES, ranked_vectors(), encode, recording([]))
    dense.answer("q", "Where?")
    assert dense.traces["q"]["generation_ids"] == ["p0", "p1", "p2", "p3", "p4"]
    assert "generation_tokens" not in dense.traces["q"]


def test_corrective_arms_refuse_a_budget():
    with pytest.raises(ValueError, match="single-pass"):
        DenseAnswerer(PASSAGES, ranked_vectors(), encode, recording([]), corrective=True, budget=budget(20))


def test_decomposition_fills_its_pooled_ranking_up_to_the_budget():
    answerer = DecompositionAnswerer(
        PASSAGES,
        ranked_vectors(),
        encode,
        lambda _: '{"subquestions": []}',
        recording([]),
        retrieval_depth=BUDGET_RETRIEVAL_DEPTH,
        budget=budget(20),
    )
    answerer.answer("q", "Where?")
    assert answerer.traces["q"]["generation_ids"] == ["p0", "p1", "p2", "p3"]
    assert answerer.traces["q"]["generation_tokens"] == 18


def test_ircot_fills_its_ranking_up_to_the_budget():
    def factory(functions):
        update, _ = functions

        async def run(prompt):
            update([{"text": "Oslo.", "passage_ids": ["p2"]}], ["p2"], "", "sufficient")

        return SimpleNamespace(arun=run)

    answerer = IRCoTAnswerer(PASSAGES, ranked_vectors(), encode, recording([]), factory, budget=budget(20))
    answerer.answer("q", "Where?")
    # The agent's selection first, then the rest of what it saw, in rank order.
    assert answerer.traces["q"]["generation_ids"] == ["p2", "p0", "p1", "p3"]
    assert answerer.traces["q"]["generation_tokens"] == 18


def test_agent_fills_what_it_read_and_saw_up_to_the_budget():
    calls = [("open", {"doc_id": f"p{i}"}) for i in (9, 1, 2, 3, 4)]

    async def run_session(question, session, *, model, corpus_description, **options):
        for name, arguments in calls:
            session.call(name, arguments)
        return SimpleNamespace(
            answer="",
            read_ids=session.trace.read_ids,
            seen_ids=session.trace.seen_ids,
            trace=[],
            model_calls=1,
            tool_calls=len(calls),
            exhausted=False,
            nudged=False,
        )

    agent = GrepAgentAnswerer(PASSAGES, recording([]), run_session, model="m", budget=budget(12))
    asyncio.run(agent.aanswer("q", "Where?"))
    # p9 (4) + p1 (4) = 8; p2 (5) would make 13.
    assert agent.traces["q"]["generation_ids"] == ["p9", "p1"]
    assert agent.traces["q"]["generation_tokens"] == 8
