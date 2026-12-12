"""Run matched RI #2 methods with durable records and replayable scores."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from aieng.advanced_rag import spend
from aieng.advanced_rag.agents.tools import ToolFunction
from aieng.advanced_rag.metering import UsageMeter
from aieng.advanced_rag.models import ModelSet, choose_models
from aieng.advanced_rag.proxy import resolve_api_key, resolve_base_url
from aieng.advanced_rag.spend import SpendLimitReached
from aieng.advanced_rag.tracing import RunTracer
from synthesis_lab.budget import BUDGET_RETRIEVAL_DEPTH, TokenBudget, budget_spec
from synthesis_lab.corpora import Corpus, Question, load_corpus, load_rewrites
from synthesis_lab.decomposition import DECOMPOSITION_TEMPLATE, DecompositionAnswerer
from synthesis_lab.dense_baseline import ANSWER_TEMPLATE
from synthesis_lab.evaluation import question_scores, summarize
from synthesis_lab.ircot import IRCOT_INSTRUCTION, IRCoTAnswerer
from synthesis_lab.methods import DenseAnswerer
from synthesis_lab.runtime import (
    DEFAULT_CACHE,
    LAB_DIR,
    MODEL,
    MODEL_REVISION,
    CachedProxyCompletion,
    write_json,
)
from synthesis_lab.vectors import corpus_vectors


#: The per-question scores sent to Langfuse, a subset of ``question_scores``.
#: Answer quality, evidence relevance, source attribution, and abstention: the
#: four things the method comparison is read on.
TRACED_SCORES = (
    "token_f1",
    "exact_match",
    "recall_at_5",
    "recall_at_10",
    "generation_all_supports",
    "answered_with_valid_citations",
    "abstained",
    "failure",
)

#: Scores sent too when the corpus provides them (FINTRAC): the primary answer
#: metric and its companions (decision 10), evidence-span coverage (decision 8),
#: and for a null question, whether it abstained without failing.
OPTIONAL_TRACED_SCORES = (
    "item_recall",
    "item_precision",
    "item_f1",
    "generation_span_coverage",
    "generation_all_spans_covered",
    "correct_abstention",
)


def git_revision() -> str:
    """Return the checked-out commit, with ``-dirty`` when the tree has edits."""
    try:
        done = subprocess.run(
            ["git", "describe", "--always", "--dirty"], cwd=LAB_DIR, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def trace_labels(
    corpus: Corpus,
    method: str,
    models: ModelSet,
    *,
    owner: str | None = None,
    experiment: str | None = None,
    token_budget: int | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Return the Langfuse tags and metadata for one run.

    Tags are what the shared project filters on: ``owner:<name>`` and
    ``exp:<name>`` single out one person's experiment, ``chunks:<key>`` one chunk
    config. Metadata pins what the run read: corpus revision and digests,
    questions and annotations digests, and the code revision. None of it enters
    the experiment spec, so it never changes a run's resume identity.
    """
    provenance = corpus.provenance
    tags = ["ri2", corpus.name, method]
    if owner:
        tags.append(f"owner:{owner}")
    if experiment:
        tags.append(f"exp:{experiment}")
    if provenance.get("chunks"):
        tags.append(f"chunks:{provenance['chunks']}")
    if token_budget is not None:
        tags.append(f"budget:{token_budget}")
    metadata: dict[str, Any] = {
        "corpus": corpus.name,
        "method": method,
        "generation_model": models.generation.model,
        "owner": owner,
        "experiment": experiment,
        "git_revision": git_revision(),
        "token_budget": token_budget,
    }
    for key in ("chunks", "revision", "corpus_sha256", "questions_sha256", "annotations_sha256", "split"):
        if provenance.get(key) is not None:
            metadata[key] = provenance[key]
    return tags, metadata


#: Methods that take --token-budget (D2); corrective arms keep a five-passage grader.
BUDGET_METHODS = ("dense", "decomposition", "ircot", "grep-agent", "hybrid-agent")

#: Methods where a tool-using agent picks the evidence and the shared spine answers.
AGENT_METHODS = ("grep-agent", "hybrid-agent")


def agent_arm(method: str) -> Any:
    """Return the tool arm of an agent method (D1b)."""
    from synthesis_lab.grep_agent import GREP_AGENT_ARM, HYBRID_AGENT_ARM  # noqa: PLC0415

    return GREP_AGENT_ARM if method == "grep-agent" else HYBRID_AGENT_ARM


def planning_prompt(method: str) -> str:
    """Return the prompt that decides retrieval for a method, for the spec digest."""
    if method == "ircot":
        return IRCOT_INSTRUCTION
    if method in AGENT_METHODS:
        from aieng.advanced_rag.agents.records import DEFAULT_INSTRUCTION  # noqa: PLC0415

        return str(DEFAULT_INSTRUCTION)
    return DECOMPOSITION_TEMPLATE


def experiment_spec(
    corpus: Corpus,
    method: str,
    *,
    response_cache: Path | None = None,
    models: ModelSet | None = None,
    token_budget: int | None = None,
) -> dict[str, Any]:
    """Identify input text, executable methods, and shared prompts.

    A ``token_budget`` (D2) deepens retrieval and replaces the five-passage
    context; ``generation_passages`` then only caps what a context can hold.
    Without one the spec is unchanged, so earlier reports still resume.
    """
    models = models or choose_models()
    source_root = LAB_DIR.parents[1] / "aieng-advanced-rag/aieng/advanced_rag"
    paths = [
        *sorted((LAB_DIR / "synthesis_lab").glob("*.py")),
        Path(__file__),
        *(source_root / name for name in ("models.py", "proxy.py", "spend.py", "metering.py")),
        *sorted((source_root / "pipeline").glob("*.py")),
        *sorted((source_root / "agents").glob("*.py")),
    ]
    source_hash = hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()
    spec: dict[str, Any] = {
        "schema_version": 1,
        "corpus": corpus.name,
        "provenance": corpus.provenance,
        "method": method,
        "questions": [{"id": q.question_id, "text": q.question} for q in corpus.questions],
        "model": models.generation.model,
        "model_roles": models.as_dict(),
        "base_url": resolve_base_url(),
        "embedding": [MODEL, MODEL_REVISION],
        "source_sha256": source_hash,
        "temperature": 0,
        "thinking": False,
        "answer_prompt_sha256": hashlib.sha256(ANSWER_TEMPLATE.encode()).hexdigest(),
        "planning_prompt_sha256": hashlib.sha256(planning_prompt(method).encode()).hexdigest(),
        "bounds": {
            "retrieval_depth": 20,
            "generation_passages": 5,
            "ircot_rounds": 4,
            "ircot_exposed_per_round": 5,
            "ircot_model_calls": 10,
            "corrective_attempts": 2,
        },
        **({"agent_arm": agent_arm(method).to_dict()} if method in AGENT_METHODS else {}),
        "corrective_thresholds": {"sufficient": 0.6, "insufficient": 0.0, "tuned_on_musique": False},
    }
    if token_budget is not None:
        spec["bounds"].update(
            retrieval_depth=BUDGET_RETRIEVAL_DEPTH,
            generation_passages=BUDGET_RETRIEVAL_DEPTH,
            token_budget=budget_spec(token_budget),
        )

    if response_cache is not None:
        spec["response_cache_namespace"] = cache_namespace(response_cache)
    return spec


def cache_namespace(response_cache: Path) -> str:
    """Name a response cache by its path under the local cache root.

    The name is part of the resume identity and enters committed reports, so it
    must not carry a home directory or host layout. A cache outside the root is
    named by its final directory.
    """
    resolved = response_cache.resolve()
    root = DEFAULT_CACHE.parent.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else resolved.name


def open_report(path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Reject incompatible resumption and duplicate/unselected result records."""
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if path.exists():
        report: dict[str, Any] = json.loads(path.read_text())
        if report["spec_sha256"] != digest or report["spec"] != spec:
            raise ValueError("report configuration differs; choose another output path")
        ids = [r["question_id"] for r in report["records"]]
        if len(ids) != len(set(ids)) or not set(ids) <= {q["id"] for q in spec["questions"]}:
            raise ValueError("invalid report coverage")
        return report
    return {
        "spec": spec,
        "spec_sha256": digest,
        "completed": False,
        "records": [],
        "cost_note": "Usage is actual execution usage. Cache hits are not cold-run cost; original service cost is unknown unless recorded separately.",
    }


async def run(  # noqa: PLR0915 - metered execution and checkpoint lifecycle
    corpus: Corpus,
    method: str,
    output: Path,
    cache: Path,
    *,
    workers: int = 1,
    response_cache: Path | None = None,
    models: ModelSet | None = None,
    tracer: RunTracer | None = None,
    owner: str | None = None,
    experiment: str | None = None,
    token_budget: int | None = None,
) -> dict[str, Any]:
    """Execute or resume a matched run, retaining failures with zero credit.

    Each question is its own Langfuse trace, named ``<corpus>/<method>/<id>``
    and carrying that question's scores, grouped into one session per run. Pass
    a ``tracer`` to set the session, or leave it None for a new one tagged by
    :func:`trace_labels` (``owner`` and ``experiment`` label the run in the
    shared project). All of it is skipped without Langfuse keys.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    models = models or choose_models()
    if token_budget is not None and method not in BUDGET_METHODS:
        raise ValueError(f"--token-budget applies to {', '.join(BUDGET_METHODS)}")
    spec = experiment_spec(corpus, method, response_cache=response_cache, models=models, token_budget=token_budget)
    report = open_report(output, spec)
    if report["completed"]:
        report["scores"] = summarize(corpus.questions, report["records"])
        return report
    spend.session()
    docs, encode, manifest = corpus_vectors(corpus, cache)
    report["embeddings"] = manifest
    report["workers"] = workers
    meter = UsageMeter()
    completion_cache = response_cache if response_cache is not None else DEFAULT_CACHE
    complete = CachedProxyCompletion(completion_cache, models.generation.model)
    plan = (
        CachedProxyCompletion(completion_cache, models.extraction.model)
        if method in {"decomposition", "corrective"}
        else complete
    )
    budget = TokenBudget.for_passages(token_budget, corpus.passages) if token_budget is not None else None
    depth = {"retrieval_depth": BUDGET_RETRIEVAL_DEPTH} if budget is not None else {}
    if method == "ircot":
        from aieng.advanced_rag.agents.loop import AgentLoop  # noqa: PLC0415 - optional extra

        def loop_factory(tools: Sequence[ToolFunction]) -> AgentLoop:
            return AgentLoop(
                tools,
                model=models.extraction.model,
                base_url=resolve_base_url(),
                api_key=resolve_api_key(),
                instruction=IRCOT_INSTRUCTION,
                max_model_calls=10,
                max_tokens=768,
                enable_thinking=False,
            )

        answerer: Any = IRCoTAnswerer(corpus.passages, docs, encode, complete, loop_factory, budget=budget)
    elif method in AGENT_METHODS:
        answerer = grep_agent_answerer(
            corpus, method, docs=docs, encode=encode, complete=complete, models=models, budget=budget
        )
    elif method == "decomposition":
        answerer = DecompositionAnswerer(corpus.passages, docs, encode, plan, complete, **depth, budget=budget)
    elif method in {"dense", "corrective", "graded-single-pass"}:
        answerer = DenseAnswerer(
            corpus.passages,
            docs,
            encode,
            complete,
            corrective=method == "corrective",
            graded_control=method == "graded-single-pass",
            grade=CachedProxyCompletion(completion_cache, models.judging.model)
            if method in {"corrective", "graded-single-pass"}
            else None,
            rewrite=plan,
            budget=budget,
        )
    else:
        raise ValueError(f"unknown method: {method}")
    done = {r["question_id"] for r in report["records"]}
    semaphore = asyncio.Semaphore(workers)
    started = time.perf_counter()
    # One trace per question, grouped into one Langfuse session for the run.
    # The run-wide tags and metadata are what Langfuse filters methods on.
    tags, metadata = trace_labels(corpus, method, models, owner=owner, experiment=experiment, token_budget=token_budget)
    tracer = tracer or RunTracer(
        f"{corpus.name}/{method}",
        tags=tags,
        metadata=metadata,
        session_id=f"ri2-{corpus.name}-{method}-{time.strftime('%Y%m%d-%H%M%S')}",
    )

    async def one(q: Question) -> None:
        async with semaphore:
            begin = time.perf_counter()
            # Every model call the question makes nests under its trace. The
            # category is what compares single-doc, cross-doc, and multi-hop
            # questions in Langfuse.
            with tracer.question(
                q.question_id,
                question=q.question,
                tags=[q.category, *([f"structure:{q.structure}"] if q.structure else [])],
                metadata={"category": q.category, "wording": q.wording, "structure": q.structure or None},
            ) as traced:
                with meter.question(q.question_id):
                    try:
                        # The reference decomposer keeps its last plan for tracing.
                        # Give each concurrent question a private instance.
                        implementation: Any = (
                            DecompositionAnswerer(corpus.passages, docs, encode, plan, complete, **depth, budget=budget)
                            if method == "decomposition"
                            else answerer
                        )
                        result = (
                            await implementation.aanswer(q.question_id, q.question)
                            if method == "ircot" or method in AGENT_METHODS
                            else await asyncio.to_thread(implementation.answer, q.question_id, q.question)
                        )
                        trace = implementation.traces[q.question_id]
                        row = {
                            "question_id": q.question_id,
                            "answer": result.answer.text,
                            "abstained": result.abstained,
                            "retrieved_ids": trace.get("retrieved_ids", result.retrieved_ids),
                            "generation_ids": trace["generation_ids"],
                            "citation_ids": list(result.answer.chunk_ids),
                            "dropped_citations": list(result.answer.dropped_citations),
                            "stop_reason": trace.get("stop_reason", result.answer.reason or "answered"),
                            "failure": None,
                            "trace": trace,
                            "result": result.to_dict(),
                        }
                    except SpendLimitReached:
                        report["interrupted"] = {"reason": "spend_limit", "question_id": q.question_id}
                        write_json(output, report)
                        raise
                    except Exception as error:
                        row = {
                            "question_id": q.question_id,
                            "answer": "",
                            "abstained": True,
                            "retrieved_ids": [],
                            "generation_ids": [],
                            "citation_ids": [],
                            "stop_reason": "execution_failure",
                            "failure": {"type": type(error).__name__, "message": str(error)[:500]},
                        }
                failure = row.get("failure")
                traced.record(
                    {
                        "answer": row["answer"],
                        "abstained": row["abstained"],
                        "stop_reason": row["stop_reason"],
                        "citation_ids": row["citation_ids"],
                    },
                    error=failure["message"] if failure else None,
                )
                # The same per-question scores that summarize() averages into
                # the report. They are sent when the trace closes.
                scores = question_scores(q, row)
                # A null question has only its abstention scores.
                sent = [name for name in (*TRACED_SCORES, *OPTIONAL_TRACED_SCORES) if name in scores]
                traced.score({name: scores[name] for name in sent}, comment=row["stop_reason"])
            row["usage"] = meter.per_question()[q.question_id].to_dict()
            row["elapsed_seconds"] = time.perf_counter() - begin
            report["records"].append(row)
            write_json(output, report)
            print(
                f"{corpus.name}/{method}: {len(report['records'])}/{len(corpus.questions)} {q.question_id} {row['stop_reason']}",
                flush=True,
            )

    await asyncio.gather(*(one(q) for q in corpus.questions if q.question_id not in done))
    if tracer.session_url:
        print(f"Langfuse session: {tracer.session_url}", flush=True)
    order = {q.question_id: i for i, q in enumerate(corpus.questions)}
    report["records"].sort(key=lambda row: order[row["question_id"]])
    report["scores"] = summarize(corpus.questions, report["records"])
    report["coverage_complete"] = len(report["records"]) == len(corpus.questions)
    report["completed"] = report["coverage_complete"]
    report["execution_success"] = not any(row["failure"] for row in report["records"])
    report["execution_wall_seconds"] = report.get("execution_wall_seconds", 0) + time.perf_counter() - started
    write_json(output, report)
    return report


def select_shared_300(corpus: Corpus) -> Corpus:
    """Return the corpus limited to the shared 300 MuSiQue questions, in corpus order.

    RI #4, RI #5, and the special topics draw the same 150 two-hop, 75 three-hop,
    and 75 four-hop questions with ``stratified_test_set`` and its fixed seed.
    """
    if corpus.name != "musique":
        raise ValueError("the shared 300 questions are a MuSiQue selection")
    from aieng.advanced_rag.corpora.musique import load_musique, stratified_test_set  # noqa: PLC0415

    _, raw_questions = load_musique()
    wanted = {q.question_id for q in stratified_test_set(raw_questions)}
    selected = tuple(q for q in corpus.questions if q.question_id in wanted)
    if len(selected) != len(wanted):
        raise ValueError(f"expected {len(wanted)} shared questions, found {len(selected)}")
    return replace(corpus, questions=selected)


def grep_agent_answerer(
    corpus: Corpus,
    method: str,
    *,
    docs: Any,
    encode: Any,
    complete: Any,
    models: ModelSet,
    budget: TokenBudget | None = None,
) -> Any:
    """Build the grep agent (D1b); the hybrid arm also gets dense search."""
    import numpy as np  # noqa: PLC0415
    from aieng.advanced_rag.agents.session_loop import arun_session  # noqa: PLC0415 - optional extra
    from aieng.advanced_rag.retrieval.index import DenseIndex  # noqa: PLC0415
    from synthesis_lab.grep_agent import GrepAgentAnswerer  # noqa: PLC0415

    search = None
    if method == "hybrid-agent":
        index = DenseIndex([p.passage_id for p in corpus.passages], docs)

        def search(query: str, k: int) -> list[tuple[str, float]]:
            ids = index.search(np.asarray(encode([query]), dtype=np.float32), k=k)[0]
            return [(pid, 1.0 / (rank + 1)) for rank, pid in enumerate(ids)]

    return GrepAgentAnswerer(
        corpus.passages,
        complete,
        arun_session,
        model=models.extraction.model,
        session_options={
            "base_url": resolve_base_url(),
            "api_key": resolve_api_key(),
            "max_tokens": 768,
            "enable_thinking": False,
        },
        arm=agent_arm(method),
        search=search,
        budget=budget,
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for :func:`main`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--corpus",
        choices=(
            "musique",
            "nq",
            "multihop-rag",
            "fintrac",
            "fintrac-train",
            "fintrac-test",
            "fintrac-aml",
            "fintrac-aml-train",
            "fintrac-aml-test",
        ),
        default="musique",
    )
    parser.add_argument(
        "--method",
        choices=("dense", "decomposition", "ircot", "corrective", "graded-single-pass", "grep-agent", "hybrid-agent"),
        default="dense",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE.parent / "ri2-complete")
    parser.add_argument("--per-category", type=int, default=10, help="First N per category; 0 selects all")
    parser.add_argument(
        "--shared-300",
        action="store_true",
        help="Select the bootcamp's shared 300 MuSiQue questions (stratified_test_set); ignores --per-category",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--response-cache-dir",
        type=Path,
        help="Isolated generation/grading cache; namespace is part of resume identity",
    )
    parser.add_argument("--rewrites", type=Path)
    parser.add_argument("--chunk-size", type=int, help="FINTRAC only: passage length in characters (default 1500)")
    parser.add_argument(
        "--chunk-overlap", type=int, help="FINTRAC only: characters repeated across passages (default 0)"
    )
    parser.add_argument("--article-ruling", type=Path)
    parser.add_argument(
        "--owner",
        default=os.environ.get("ADVANCED_RAG_OWNER"),
        help="Langfuse tag owner:<name> to filter your runs in the shared project (default $ADVANCED_RAG_OWNER)",
    )
    parser.add_argument("--experiment", help="Langfuse tag exp:<name>, e.g. E1-dense-baseline")
    parser.add_argument(
        "--token-budget",
        type=int,
        help="D2: fill the generation context in rank order up to this many tokens (bge-small tokenizer) "
        "instead of the top 5 passages; retrieval depth becomes 40",
    )
    return parser


def chunk_config(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Any:
    """Return the FINTRAC chunk config the flags ask for, or None for the default."""
    if args.chunk_size is None and args.chunk_overlap is None:
        return None
    if not args.corpus.startswith("fintrac"):
        parser.error("--chunk-size and --chunk-overlap apply only to FINTRAC corpora")
    from aieng.advanced_rag.corpora.fintrac import MAX_PASSAGE_CHARS, ChunkConfig  # noqa: PLC0415

    try:
        return ChunkConfig(
            MAX_PASSAGE_CHARS if args.chunk_size is None else args.chunk_size,
            0 if args.chunk_overlap is None else args.chunk_overlap,
        )
    except ValueError as error:
        parser.error(str(error))


def main() -> None:
    """Require explicit live execution; saved reports can be inspected offline."""
    parser = build_parser()
    args = parser.parse_args()
    if args.per_category < 0 or args.workers < 1:
        parser.error("selection must be non-negative and workers positive")
    if args.token_budget is not None and (args.token_budget < 1 or args.method not in BUDGET_METHODS):
        parser.error(f"--token-budget must be positive and applies to {', '.join(BUDGET_METHODS)}")
    chunks = chunk_config(parser, args)
    if not args.live:
        report = json.loads(args.output.read_text())
    else:
        corpus = load_corpus(
            args.corpus,
            DEFAULT_CACHE if args.corpus == "musique" else args.cache_dir / args.corpus,
            ruling=args.article_ruling,
            chunks=chunks,
        )
        if args.rewrites:
            corpus = load_rewrites(args.rewrites, corpus)
        if args.shared_300:
            corpus = select_shared_300(corpus)
        elif args.per_category:
            counts: dict[str, int] = {}
            selected = []
            for q in corpus.questions:
                # Keep both rewrite variants together when slicing original IDs.
                key = q.category + "/" + q.wording
                counts[key] = counts.get(key, 0) + 1
                if counts[key] <= args.per_category:
                    selected.append(q)
            corpus = replace(corpus, questions=tuple(selected))
        models = choose_models(show=True)
        try:
            report = asyncio.run(
                run(
                    corpus,
                    args.method,
                    args.output,
                    args.cache_dir,
                    workers=args.workers,
                    response_cache=args.response_cache_dir,
                    models=models,
                    owner=args.owner,
                    experiment=args.experiment,
                    token_budget=args.token_budget,
                )
            )
        finally:
            print(spend.report())
    print(json.dumps({k: report.get(k) for k in ("completed", "coverage_complete", "scores")}, indent=2))


if __name__ == "__main__":
    main()
