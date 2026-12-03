"""A token budget for the generation context (D2).

Without a budget every method sends its top five passages to the reader. Five
passages of 750 characters are about 600 tokens and five of 2,000 about 1,300,
so a chunk-size comparison would also compare how much text the reader got. A
token budget holds that fixed: each method fills the context in its own rank
order until the next passage would not fit.

The rule, the same for every method:

* Count each passage as the reader sees it, title and text
  (:func:`~synthesis_lab.dense_baseline.passage_text`), with one fixed
  tokenizer.
* Take passages in rank order while the running total stays within the budget.
  Stop at the first that does not fit: skipping it for a shorter one further
  down would reorder the ranking, and cutting it would hand the reader half a
  passage.
* Always take the first passage, so a budget smaller than one passage never
  empties the context.

The tokenizer is the embedder's (bge-small), already cached and already the
ruler for the 512-token check. The budget is a ruler for fairness, so what
matters is that it is fixed and shared; it is not the reader's exact count.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from aieng.advanced_rag.corpora.musique import Passage

from .dense_baseline import passage_text


#: The tokenizer every budget counts with.
BUDGET_TOKENIZER = "BAAI/bge-small-en-v1.5"

#: Candidates retrieved when a budget is set: 2,000 tokens is about 17 passages
#: of 750 characters, so the old depth of 20 would leave little to spare.
BUDGET_RETRIEVAL_DEPTH = 40


def tokenizer_counter(model_name: str = BUDGET_TOKENIZER) -> Callable[[str], int]:
    """Return a counter of ``model_name``'s tokens, special tokens excluded."""
    from aieng.advanced_rag.retrieval.tokens import load_tokenizer  # noqa: PLC0415 - heavy import

    tokenizer = load_tokenizer(model_name)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


@dataclass(frozen=True)
class TokenBudget:
    """Fill a generation context in rank order up to ``tokens``.

    Counts for every passage are taken once, up front, so :meth:`fit` is a
    lookup and safe to call from concurrent questions.

    Parameters
    ----------
    tokens : int
        The most tokens the passages in one context may add up to.
    counts : mapping of str to int
        Tokens per passage ID, as :meth:`for_passages` counts them.
    tokenizer : str
        The tokenizer's name, for the experiment spec.
    """

    tokens: int
    counts: dict[str, int] = field(repr=False)
    tokenizer: str = BUDGET_TOKENIZER

    def __post_init__(self) -> None:
        """Reject a budget that could not hold anything."""
        if self.tokens < 1:
            raise ValueError("the token budget must be positive")

    @classmethod
    def for_passages(
        cls,
        tokens: int,
        passages: Iterable[Passage],
        count: Callable[[str], int] | None = None,
        *,
        tokenizer: str = BUDGET_TOKENIZER,
    ) -> TokenBudget:
        """Count each passage as the reader sees it, by default with ``tokenizer``."""
        count = count or tokenizer_counter(tokenizer)
        return cls(tokens, {p.passage_id: count(passage_text(p)) for p in passages}, tokenizer)

    def fit(self, ids: Sequence[str]) -> list[str]:
        """Return the longest prefix of ``ids`` within the budget, at least one ID."""
        chosen: list[str] = []
        used = 0
        for pid in ids:
            size = self.counts[pid]
            if chosen and used + size > self.tokens:
                break
            chosen.append(pid)
            used += size
        return chosen

    def used(self, ids: Iterable[str]) -> int:
        """Return the tokens ``ids`` add up to."""
        return sum(self.counts[pid] for pid in ids)

    def describe(self) -> dict[str, Any]:
        """Return what the experiment spec records about the budget."""
        return budget_spec(self.tokens, self.tokenizer)


def budget_spec(tokens: int, tokenizer: str = BUDGET_TOKENIZER) -> dict[str, Any]:
    """Return the experiment spec's record of a budget, without counting anything."""
    return {"tokens": tokens, "tokenizer": tokenizer, "counts": "title and text, no special tokens"}
