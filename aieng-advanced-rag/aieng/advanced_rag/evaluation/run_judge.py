"""Judge an evaluation run's answers with a model, one question at a time.

Token overlap scores an answer by its words, so a correct answer phrased
differently from the reference scores low, and a wrong answer that repeats the
reference's words scores high. :class:`RunJudge` asks a model instead, using the
harness's own :func:`~aieng.advanced_rag.evaluation.answers.judge_answer`, and
turns each verdict into named scores a
:class:`~aieng.advanced_rag.tracing.RunTracer` question can carry.

Besides the three yes/no fields, :class:`RunJudge` asks for a graded
``score`` from 0 to 100 on correctness and completeness, so partly right
answers (three of five items in a list, the right figure for the wrong year)
earn partial credit. The shared ``JUDGE_PROMPT`` is left unchanged, since other
studies and their cached verdicts depend on it; :data:`SCORED_JUDGE_PROMPT`
is that prompt with the score field added. ::

    from aieng.advanced_rag.evaluation.run_judge import RunJudge

    judge = RunJudge(complete, passages={p.passage_id: p.text for p in passages})
    with tracer.question(q.question_id, question=q.question) as traced:
        row = answer(q)
        verdict = judge.judge(
            q.question_id, q.question, row["answer"], q.answers, row["generation_ids"]
        )
        traced.score(RunJudge.scores(verdict))

The judge runs on your side with the completion function you pass, so no model
key is given to Langfuse. With a cached completion function a rerun repeats no
judge calls, and the verdicts are stable for a temperature-0 judge.

**Re-judging a saved report.** :func:`rejudge_report` judges every stored
answer in a ``run_benchmark.py`` report again, without regenerating any
answer, and writes a new report beside it (``ircot_judged.json`` becomes
``ircot_scored.json``), keeping each earlier verdict under ``judge_previous``.
It resumes an interrupted run. Run as a script it does this for whole folders
of reports, loading questions and passages with the cross-document synthesis
lab's corpus loaders::

    export PYTHONPATH=aieng-advanced-rag
    export ADVANCED_RAG_MODEL_FAMILY=onprem    # the free Qwen judge
    python -m aieng.advanced_rag.evaluation.run_judge --live \\
        'Arm Store/ri2-experiments/fintrac-test'

Without ``--live`` it only lists what it would judge and with which model.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..graphrag.evidence import Evidence
from ..provenance import Provenance
from .answers import JUDGE_PROMPT, AnswerJudgement, judge_prompt, parse_judgement


#: The yes/no verdicts :meth:`RunJudge.scores` returns.
JUDGE_VERDICTS = ("judge_correct", "judge_grounded", "judge_abstained")

#: Every score name :meth:`RunJudge.scores` can return, prefixed so they sit
#: apart from the token-overlap scores in Langfuse. ``judge_score`` is 0-100.
JUDGE_SCORES = (*JUDGE_VERDICTS, "judge_score")

_SCORE_FIELD = """  "score": an integer from 0 to 100 for how much of the reference answer the
    system's answer gets right. Judge correctness and completeness only, not
    grounding, wording, or length; extra correct detail costs nothing.
      100: fully correct and complete.
      75: correct, but missing or blurring a minor part of the reference.
      50: about half right, e.g. half of a required list, or the right
          substance with one material error.
      25: mostly wrong or incomplete, with only a small correct part.
      0: wrong, contradicts the reference, or declines to answer.
    Use any integer in between when the answer falls between these levels.
"""

#: The shared judge prompt with the graded ``score`` field added before
#: ``reason``. Every other field and instruction is the shared prompt's own.
SCORED_JUDGE_PROMPT = JUDGE_PROMPT.replace('  "reason":', _SCORE_FIELD + '  "reason":', 1)
if SCORED_JUDGE_PROMPT == JUDGE_PROMPT:  # pragma: no cover - guards a reworded shared prompt
    raise RuntimeError("JUDGE_PROMPT no longer has a reason field to insert the score before")

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class ScoredJudgement(AnswerJudgement):
    """A verdict with the judge's graded score.

    Parameters
    ----------
    score : int or None
        0-100 for correctness and completeness, or None when the reply had no
        usable score (a prompt without the field, or a non-numeric value).
    """

    score: int | None = None


def parse_score(raw: str) -> int | None:
    """Read the 0-100 ``score`` from a judge reply, clamped to that range.

    Returns None when the reply has no JSON object, no ``score``, or a value
    that is not a number, so a missing score is never mistaken for a zero.
    """
    match = _JSON_RE.search(raw or "")
    if match is None:
        return None
    try:
        value = float(json.loads(match.group(0)).get("score"))
    except (TypeError, ValueError, AttributeError):
        return None
    if math.isnan(value):
        return None
    return int(round(min(100.0, max(0.0, value))))


class RunJudge:
    """A model judge for every answer in a run.

    Each answer is judged on four things, separately: whether it says what the
    reference says, whether the evidence the generator was given supports it,
    whether it declined to answer, and a 0-100 score for how much of the
    reference it gets right.

    Parameters
    ----------
    complete : callable
        Takes a prompt and returns the judge model's reply. Supply a cached,
        metered client, such as the run's ``CachedProxyCompletion`` for the
        judging model.
    passages : mapping
        Passage identifier to the text the generator saw, used to show the
        judge the evidence behind an answer.
    model : str, optional
        The judge model's name, recorded by :meth:`spec`.
    template : str, optional
        The judge prompt, as for
        :func:`~aieng.advanced_rag.evaluation.answers.judge_answer`. Defaults
        to :data:`SCORED_JUDGE_PROMPT`; with a prompt that asks for no
        ``score`` the verdicts carry ``score=None``.
    max_chars : int or None, optional
        Truncation applied to each evidence passage in the prompt.
    """

    def __init__(
        self,
        complete: Callable[[str], str],
        passages: Mapping[str, str],
        *,
        model: str | None = None,
        template: str = SCORED_JUDGE_PROMPT,
        max_chars: int | None = 1200,
    ) -> None:
        self.complete = complete
        self.passages = passages
        self.model = model
        self.template = template
        self.max_chars = max_chars

    def spec(self) -> dict[str, Any]:
        """Return what identifies this judge, for a run's configuration.

        A report whose records were judged by one model or prompt should not
        resume under another, so a run puts this in the configuration it
        checks on resume.
        """
        return {
            "model": self.model,
            "prompt_sha256": hashlib.sha256(self.template.encode()).hexdigest(),
            "max_chars": self.max_chars,
        }

    def judge(
        self,
        question_id: str,
        question: str,
        answer: str,
        references: Sequence[str],
        evidence_ids: Sequence[str],
    ) -> ScoredJudgement | None:
        """Judge one answer.

        Parameters
        ----------
        question_id : str
            The question's identifier.
        question : str
            The question asked.
        answer : str
            The system's answer. An abstention is judged like any other answer.
        references : sequence of str
            Accepted answers. The first is the reference and the rest are shown
            as aliases.
        evidence_ids : sequence of str
            The passages the generator was given, in order. An identifier
            missing from ``passages`` is skipped.

        Returns
        -------
        ScoredJudgement or None
            The verdict, or None when the judge's reply held no readable JSON.
            A readable verdict without a usable score has ``score=None``. A
            spend limit or a stopped run still raises.
        """
        evidence = [
            Evidence(
                text=self.passages[pid],
                provenance=Provenance(doc_id=pid, chunk_id=pid),
                retriever="generation",
            )
            for pid in evidence_ids
            if pid in self.passages
        ]
        prompt = judge_prompt(question, answer, _reference(references), evidence, self.max_chars, self.template)
        raw = self.complete(prompt)
        try:
            verdict = parse_judgement(question_id, raw)
        except ValueError:
            # A malformed reply loses this verdict only; the run keeps going.
            return None
        return ScoredJudgement(**asdict(verdict), score=parse_score(raw))

    async def ajudge(
        self,
        question_id: str,
        question: str,
        answer: str,
        references: Sequence[str],
        evidence_ids: Sequence[str],
    ) -> ScoredJudgement | None:
        """Run :meth:`judge` in a worker thread, for an ``asyncio`` run.

        The thread copies the caller's context, so the judge call nests under
        the question's Langfuse trace.
        """
        return await asyncio.to_thread(
            self.judge, question_id, question, answer, references, evidence_ids
        )

    @staticmethod
    def scores(verdict: AnswerJudgement | None) -> dict[str, bool | int]:
        """Return the verdict as named scores, or none when there is no verdict.

        Parameters
        ----------
        verdict : AnswerJudgement or None
            What :meth:`judge` returned.

        Returns
        -------
        dict
            ``judge_correct``, ``judge_grounded``, ``judge_abstained``, and,
            when the verdict has one, ``judge_score`` (0-100). Empty when there
            is no verdict, so a missing verdict or score sends nothing rather
            than zeros.
        """
        if verdict is None:
            return {}
        scores: dict[str, bool | int] = {
            "judge_correct": verdict.correct,
            "judge_grounded": verdict.grounded,
            "judge_abstained": verdict.abstained,
        }
        score = getattr(verdict, "score", None)
        if score is not None:
            scores["judge_score"] = score
        return scores


def _reference(references: Sequence[str]) -> str:
    """Render the accepted answers as one reference for the judge prompt."""
    if not references:
        return "(no reference answer)"
    first, *aliases = references
    return f"{first} (also accepted: {'; '.join(aliases)})" if aliases else first


def judge_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average the judge's verdicts over every question in a run.

    Failed runs and unreadable verdicts stay in the denominator with no credit,
    as the run's other scores treat failures, and are counted in ``unjudged``.
    The 0-100 ``judge_score`` is averaged the same way, with verdicts that
    carry no score counted in ``unscored``; it is omitted when no verdict has a
    score, as in reports judged before the score existed.
    """
    verdicts = [row.get("judge") for row in records]
    judged = [v for v in verdicts if v]
    scored = [v["score"] for v in judged if v.get("score") is not None]
    total = len(records) or 1
    summary: dict[str, Any] = {
        name: sum(bool(v[name.removeprefix("judge_")]) for v in judged) / total for name in JUDGE_VERDICTS
    }
    if scored:
        summary["judge_score"] = sum(scored) / total
    return {
        **summary,
        "judged": len(judged),
        "unjudged": len(records) - len(judged),
        "unscored": len(judged) - len(scored),
    }


# --------------------------------------------------------------------------
# Re-judging a saved report
# --------------------------------------------------------------------------
#: Checkpoint a re-judged report after this many newly judged answers.
CHECKPOINT_EVERY = 10


def rejudged_path(source: Path) -> Path:
    """Name a re-judged report: ``x_judged.json`` -> ``x_scored.json``, else ``x_scored.json``."""
    stem = source.stem
    stem = stem.replace("_judged", "_scored") if "_judged" in stem else f"{stem}_scored"
    return source.with_name(f"{stem}.json")


def _spec_digest(spec: Mapping[str, Any]) -> str:
    """Hash a spec exactly as ``run_benchmark.open_report`` does."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    """Write a complete JSON file via an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _open_rejudged(source: dict[str, Any], source_path: Path, out: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Resume a matching re-judged report, or start one from a copy of the source."""
    digest = _spec_digest(spec)
    if out.exists():
        existing: dict[str, Any] = json.loads(out.read_text())
        if existing.get("spec_sha256") != digest:
            raise ValueError(f"{out} was judged with another configuration; delete it or pass --output")
        return existing
    result = copy.deepcopy(source)
    result.pop("judge_scores", None)
    result.update(spec=spec, spec_sha256=digest, rejudged={"from": source_path.name, "question_ids": []})
    return result


async def rejudge_report(
    source_path: Path,
    out: Path,
    judge: RunJudge,
    questions: Mapping[str, tuple[str, Sequence[str]]],
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Judge every stored answer in a report again and write the result to ``out``.

    Parameters
    ----------
    source_path : Path
        A ``run_benchmark.py`` report. It is read, never modified.
    out : Path
        Where the re-judged report goes. An existing file judged with the same
        configuration is resumed; one judged otherwise is refused.
    judge : RunJudge
        The judge, holding the passage texts the generator saw.
    questions : mapping
        Question identifier to its text and accepted answers.
    workers : int, optional
        Answers judged at once.

    Returns
    -------
    dict
        The re-judged report, with ``judge_scores`` and a ``rejudged`` record
        of the source and how many ``correct`` verdicts changed.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    source = json.loads(source_path.read_text())
    missing = [r["question_id"] for r in source["records"] if r["question_id"] not in questions]
    if missing:
        raise ValueError(f"{source_path}: {len(missing)} question(s) have no reference, e.g. {missing[0]}")
    result = _open_rejudged(source, source_path, out, {**source["spec"], "judge": judge.spec()})
    done = set(result["rejudged"]["question_ids"])
    # A failed run has no answer to judge, as in run_benchmark.
    todo = [r for r in result["records"] if not r.get("failure") and r["question_id"] not in done]
    semaphore = asyncio.Semaphore(workers)
    judged_now = 0

    async def one(record: dict[str, Any]) -> None:
        nonlocal judged_now
        question, references = questions[record["question_id"]]
        async with semaphore:
            verdict = await judge.ajudge(
                record["question_id"], question, record["answer"], references, record["generation_ids"]
            )
        if "judge_previous" not in record:
            record["judge_previous"] = record.get("judge")
        record["judge"] = asdict(verdict) if verdict is not None else None
        result["rejudged"]["question_ids"].append(record["question_id"])
        judged_now += 1
        if judged_now % CHECKPOINT_EVERY == 0:
            _write_json(out, result)
            print(f"  {len(result['rejudged']['question_ids'])}/{len(result['records'])} judged", flush=True)

    try:
        await asyncio.gather(*(one(r) for r in todo))
    except BaseException:
        # A spend limit or a stopped run keeps every verdict already paid for.
        result["interrupted"] = True
        _write_json(out, result)
        raise
    result.pop("interrupted", None)
    result["judge_scores"] = judge_summary(result["records"])
    result["rejudged"]["changed_correct"] = sum(
        1
        for r in result["records"]
        if r.get("judge") and r.get("judge_previous") and r["judge"]["correct"] != r["judge_previous"]["correct"]
    )
    _write_json(out, result)
    return result


def _reports(inputs: Sequence[Path]) -> list[Path]:
    """Expand folders to their ``*_judged.json`` reports."""
    paths: list[Path] = []
    for item in inputs:
        paths.extend(sorted(item.glob("*_judged.json")) if item.is_dir() else [item])
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"no such report: {missing[0]}")
    return list(dict.fromkeys(paths))


def main(argv: Sequence[str] | None = None) -> None:
    """Re-judge ``run_benchmark.py`` reports from the command line.

    Questions, references, and passages come from the cross-document synthesis
    lab (``--lab-dir``), imported only here, so the package itself does not
    depend on the lab.
    """
    default_lab = Path(__file__).resolve().parents[4] / "implementations" / "cross_document_synthesis"
    parser = argparse.ArgumentParser(
        prog="python -m aieng.advanced_rag.evaluation.run_judge",
        description="Judge saved run_benchmark reports again with the scored judge; no answer is regenerated.",
    )
    parser.add_argument("reports", nargs="+", type=Path, help="report files, or folders of *_judged.json")
    parser.add_argument("--live", action="store_true", help="make the judge calls (otherwise list the plan only)")
    parser.add_argument("--output", type=Path, help="output path; only with a single report")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lab-dir", type=Path, default=default_lab, help="the cross-document synthesis lab")
    parser.add_argument("--cache-dir", type=Path, help="run_benchmark's --cache-dir (default: its default)")
    parser.add_argument("--response-cache-dir", type=Path, help="judge response cache (default: run_benchmark's)")
    parser.add_argument("--article-ruling", type=Path, help="MultiHop-RAG rights record, as for run_benchmark")
    args = parser.parse_args(argv)
    paths = _reports(args.reports)
    if args.output and len(paths) != 1:
        parser.error("--output needs exactly one report")
    if args.workers < 1:
        parser.error("workers must be positive")
    if not (args.lab_dir / "synthesis_lab").is_dir():
        parser.error(f"no synthesis_lab in {args.lab_dir}; pass --lab-dir")
    sys.path.insert(0, str(args.lab_dir))
    from synthesis_lab.corpora import load_corpus  # noqa: PLC0415 - the lab, only for the command line
    from synthesis_lab.dense_baseline import passage_text  # noqa: PLC0415
    from synthesis_lab.runtime import DEFAULT_CACHE, CachedProxyCompletion  # noqa: PLC0415

    from .. import spend  # noqa: PLC0415 - opens a spend session only for a live run
    from ..models import choose_models  # noqa: PLC0415

    models = choose_models(show=True)
    if not args.live:
        for path in paths:
            print(f"would judge {path} -> {args.output or rejudged_path(path)} with {models.judging.model}")
        print("add --live to run")
        return
    cache_dir = args.cache_dir or DEFAULT_CACHE.parent / "ri2-complete"
    complete = CachedProxyCompletion(args.response_cache_dir or DEFAULT_CACHE, models.judging.model)
    judges: dict[str, tuple[RunJudge, dict[str, tuple[str, Sequence[str]]]]] = {}
    spend.session()
    try:
        for path in paths:
            out = args.output or rejudged_path(path)
            name = json.loads(path.read_text())["spec"]["corpus"]
            if name not in judges:
                corpus = load_corpus(
                    name, DEFAULT_CACHE if name == "musique" else cache_dir / name, ruling=args.article_ruling
                )
                judges[name] = (
                    RunJudge(
                        complete,
                        {p.passage_id: passage_text(p) for p in corpus.passages},
                        model=models.judging.model,
                    ),
                    {q.question_id: (q.question, q.answers) for q in corpus.questions},
                )
            judge, questions = judges[name]
            print(f"{path.name} -> {out.name} ({name})", flush=True)
            result = asyncio.run(rejudge_report(path, out, judge, questions, workers=args.workers))
            rejudged = {k: v for k, v in result["rejudged"].items() if k != "question_ids"}
            print(json.dumps({"judge_scores": result["judge_scores"], **rejudged}, indent=2))
    finally:
        print(spend.report())


__all__ = [
    "CHECKPOINT_EVERY",
    "JUDGE_SCORES",
    "JUDGE_VERDICTS",
    "SCORED_JUDGE_PROMPT",
    "RunJudge",
    "ScoredJudgement",
    "judge_summary",
    "parse_score",
    "rejudge_report",
    "rejudged_path",
]


if __name__ == "__main__":
    main()
