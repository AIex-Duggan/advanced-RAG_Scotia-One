"""A grep agent: tools choose the evidence, the shared spine answers.

The agent sees only ``grep`` and ``open`` over the corpus passages (RI #5's arm
C5, no vector index) and decides for itself what to match and what to read. Like
:class:`~synthesis_lab.ircot.IRCoTAnswerer`, it only picks evidence: the
passages it opened go to the same :class:`AdvancedRagSpine` and answer template
as every other method, so a comparison measures the retrieval strategy, not a
different answer prompt. The agent's own final reply is kept in the trace.

Documents are the passages of the loaded corpus, so a chunk config changes what
the agent greps exactly as it changes what dense retrieval ranks, and evidence
spans score both the same way. The generation context is the passages opened in
full, in reading order, topped up with passages named in grep previews, in the
order they appeared, to ``evidence_budget`` (five, as every method gets):
previews are how a grep agent reads, and an agent that saw three keywords in
previews but opened one passage answered from all three. An agent that saw
nothing abstains.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from aieng.advanced_rag.agents.corpus_tools import STANDARD_ARMS, ArmConfig, Corpus, CorpusToolServer
from aieng.advanced_rag.corpora.musique import Passage
from aieng.advanced_rag.pipeline.answering import SingleShotPolicy
from aieng.advanced_rag.pipeline.generate import GroundedAnswer
from aieng.advanced_rag.pipeline.grading import HeuristicGrader
from aieng.advanced_rag.pipeline.spine import AdvancedRagSpine, SpineConfig, SpineResult
from aieng.advanced_rag.retrieval.interface import ScopeUnsupported

from .budget import TokenBudget
from .dense_baseline import ANSWER_TEMPLATE, DensePassageRetriever


#: The grep agent's arm: grep and open only, with IRCoT's model-call bound.
GREP_AGENT_ARM = STANDARD_ARMS["C5"].with_(max_model_calls=10)

#: The hybrid arm: search 20, grep inside what search returned, then open.
HYBRID_AGENT_ARM = STANDARD_ARMS["C7"].with_(max_model_calls=10)

#: What the agent's instruction calls the corpus.
CORPUS_DESCRIPTION = "FINTRAC strategic intelligence publications, split into passages; each document is one passage"


def ordered_unique(ids: Sequence[str]) -> list[str]:
    """Return ``ids`` without repeats, first occurrence kept."""
    return list(dict.fromkeys(ids))


class GrepAgentAnswerer:
    """Shared Answerer adapter: a grep/open agent picks evidence, the spine answers.

    Parameters
    ----------
    passages : sequence of Passage
        The corpus passages; each is one document the agent can grep and open.
    complete : callable
        The answer model, as every other method uses it.
    run_session : callable
        ``await run_session(question, session, model=..., **options)`` returning
        an :class:`~aieng.advanced_rag.agents.records.AgentRun`; normally
        :func:`aieng.advanced_rag.agents.session_loop.arun_session`.
    model : str
        The model the agent runs on.
    session_options : mapping, optional
        Passed to ``run_session``: endpoint, token limits, thinking switch.
    arm : ArmConfig, optional
        The tools and bounds; :data:`GREP_AGENT_ARM` by default.
    search : callable, optional
        ``search(query, k)`` for arms that offer ``search``.
    evidence_budget : int, optional
        Opened passages handed to the answer spine, as every method gets five.
    budget : TokenBudget, optional
        D2: fill the context in the same order up to a token budget instead.
    timeout : float, optional
        Seconds before a question's agent run is abandoned as a failure.
    """

    def __init__(
        self,
        passages: Sequence[Passage],
        complete: Callable[[str], str],
        run_session: Callable[..., Any],
        *,
        model: str,
        session_options: Mapping[str, Any] | None = None,
        arm: ArmConfig = GREP_AGENT_ARM,
        search: Callable[[str, int], list[tuple[str, float]]] | None = None,
        evidence_budget: int = 5,
        budget: TokenBudget | None = None,
        timeout: float = 300,
    ) -> None:
        if len({p.passage_id for p in passages}) != len(passages):
            raise ValueError("duplicate passage IDs")
        self.passages = passages
        self.server = CorpusToolServer(Corpus.from_passages(passages, "fintrac"), search=search)
        self.complete, self.run_session = complete, run_session
        self.model, self.arm = model, arm
        self.session_options = dict(session_options or {})
        self.evidence_budget, self.budget, self.timeout = evidence_budget, budget, timeout
        self.traces: dict[str, dict[str, Any]] = {}

    def answer(self, query_id: str, question: str, scope: str | None = None) -> SpineResult:
        """Run the shared interface for callers outside an event loop."""
        return asyncio.run(self.aanswer(query_id, question, scope))

    async def aanswer(self, query_id: str, question: str, scope: str | None = None) -> SpineResult:
        """Run one fresh agent session without access to gold annotations."""
        if scope is not None:
            raise ScopeUnsupported("the grep agent searches the entire corpus")
        session = self.server.session(self.arm)
        run = await asyncio.wait_for(
            self.run_session(
                question,
                session,
                model=self.model,
                corpus_description=CORPUS_DESCRIPTION,
                **self.session_options,
            ),
            timeout=self.timeout,
        )
        read = ordered_unique(run.read_ids)
        seen = ordered_unique(run.seen_ids)
        ranking = ordered_unique([*read, *seen])
        selected = self.budget.fit(ranking) if self.budget is not None else ranking[: self.evidence_budget]
        stop = "model_call_limit" if run.exhausted else ("answered" if selected else "no_evidence")
        if not selected:
            result = SpineResult(query_id, question, GroundedAnswer.abstain(query_id, stop), evidence=())
        else:
            spine = AdvancedRagSpine(
                DensePassageRetriever(self.passages, {question: selected}),
                HeuristicGrader(),
                self.complete,
                config=SpineConfig(top_k=len(selected), evidence_budget=len(selected), max_attempts=1),
                policy=SingleShotPolicy(),
                template=ANSWER_TEMPLATE,
                max_chars=None,
            )
            result = await asyncio.to_thread(spine.answer, query_id, question)
        self.traces[query_id] = {
            "steps": run.trace,
            "stop_reason": stop,
            "retrieved_ids": ranking,
            "generation_ids": selected,
            **({"generation_tokens": self.budget.used(selected)} if self.budget is not None else {}),
            "read_ids": read,
            "seen_ids": seen,
            "agent_answer": run.answer,
            "agent_model_calls": run.model_calls,
            "agent_tool_calls": run.tool_calls,
            "agent_read_guard_fired": run.nudged,
            "raw_answer": result.answer.raw,
        }
        return result
