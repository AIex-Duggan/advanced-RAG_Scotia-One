"""Common cited generation and the optional RI #1 corrective policy comparison."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from aieng.advanced_rag.corpora.musique import Passage
from aieng.advanced_rag.graphrag.evidence import Evidence
from aieng.advanced_rag.pipeline.answering import CorrectivePolicy, SingleShotPolicy
from aieng.advanced_rag.pipeline.grading import GradingThresholds, HeuristicGrader, LLMGrader
from aieng.advanced_rag.pipeline.rewrite import LLMRewriter
from aieng.advanced_rag.pipeline.spine import AdvancedRagSpine, SpineConfig, SpineResult
from aieng.advanced_rag.retrieval.index import DenseIndex
from aieng.advanced_rag.retrieval.interface import ScopeUnsupported

from .budget import BUDGET_RETRIEVAL_DEPTH, TokenBudget
from .dense_baseline import ANSWER_TEMPLATE, DensePassageRetriever


class DenseAnswerer:
    """Search locally; use the same spine for the single-pass and corrective arms.

    With a token ``budget`` (D2, single pass only) the top
    :data:`~synthesis_lab.budget.BUDGET_RETRIEVAL_DEPTH` passages are ranked and
    the context is filled in that order up to the budget, instead of the top five.
    """

    def __init__(
        self,
        passages: Sequence[Passage],
        vectors: np.ndarray,
        encode: Callable[[Sequence[str]], list[list[float]]],
        complete: Callable[[str], str],
        *,
        corrective: bool = False,
        graded_control: bool = False,
        grade: Callable[[str], str] | None = None,
        rewrite: Callable[[str], str] | None = None,
        budget: TokenBudget | None = None,
    ) -> None:
        if budget is not None and (corrective or graded_control):
            raise ValueError("a token budget applies to the single-pass method only")
        self.passages, self.encode, self.complete, self.budget = passages, encode, complete, budget
        self.index = DenseIndex([p.passage_id for p in passages], vectors)
        self.traces: dict[str, dict[str, Any]] = {}
        thresholds = GradingThresholds(sufficient=0.6, insufficient=0.0)
        self.spine = AdvancedRagSpine(
            self.retrieve,
            LLMGrader(grade if grade is not None else complete, thresholds=thresholds, max_chunks=5, max_chars=None)
            if corrective or graded_control
            else HeuristicGrader(),
            complete,
            rewriter=LLMRewriter(rewrite if rewrite is not None else complete, variants=1) if corrective else None,
            config=SpineConfig(top_k=min(20, len(passages)), evidence_budget=5, max_attempts=2 if corrective else 1),
            policy=CorrectivePolicy(thresholds) if corrective else SingleShotPolicy(),
            template=ANSWER_TEMPLATE,
            max_chars=None,
        )

    def rank(self, question: str, k: int) -> list[str]:
        """Return the top ``k`` passage IDs for ``question``."""
        vectors = np.asarray(self.encode([question]), dtype=np.float32)
        if vectors.shape != (1, self.index.dimension) or not np.isfinite(vectors).all():
            raise ValueError("query vectors must match the index")
        return list(self.index.search(vectors, k=min(k, len(self.passages)))[0])

    def retrieve(self, question: str, scope: str | None = None, k: int = 20) -> Sequence[Evidence]:
        """Rank a new original or corrective query without seeing annotations."""
        if scope is not None:
            raise ScopeUnsupported("dense retrieval searches the full corpus")
        ranking = self.rank(question, k)
        return DensePassageRetriever(self.passages, {question: ranking})(question, k=len(ranking))

    def answer(self, query_id: str, question: str, scope: str | None = None) -> SpineResult:
        """Return the shared answer result and explicit generation evidence."""
        if self.budget is not None:
            return self._answer_within_budget(query_id, question, scope, self.budget)
        result = self.spine.answer(query_id, question, scope)
        self.traces[query_id] = {
            "generation_ids": [] if result.abstained and not result.answer.raw else result.retrieved_ids[:5],
            "raw_answer": result.answer.raw,
            "stop_reason": result.answer.reason or "answered",
        }
        return result

    def _answer_within_budget(
        self, query_id: str, question: str, scope: str | None, budget: TokenBudget
    ) -> SpineResult:
        """Rank once, fill the context up to the budget, answer once."""
        if scope is not None:
            raise ScopeUnsupported("dense retrieval searches the full corpus")
        ranking = self.rank(question, BUDGET_RETRIEVAL_DEPTH)
        chosen = budget.fit(ranking)
        spine = AdvancedRagSpine(
            DensePassageRetriever(self.passages, {question: ranking}),
            HeuristicGrader(),
            self.complete,
            config=SpineConfig(top_k=len(ranking), evidence_budget=len(chosen), max_attempts=1),
            policy=SingleShotPolicy(),
            template=ANSWER_TEMPLATE,
            max_chars=None,
        )
        result = spine.answer(query_id, question)
        sent = [] if result.abstained and not result.answer.raw else chosen
        self.traces[query_id] = {
            "generation_ids": sent,
            "generation_tokens": budget.used(sent),
            "raw_answer": result.answer.raw,
            "stop_reason": result.answer.reason or "answered",
        }
        return result
