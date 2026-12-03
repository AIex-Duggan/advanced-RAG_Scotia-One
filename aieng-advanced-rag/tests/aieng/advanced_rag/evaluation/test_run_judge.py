"""Tests for the per-question run judge."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from aieng.advanced_rag.evaluation import (
    JUDGE_SCORES,
    SCORED_JUDGE_PROMPT,
    RunJudge,
    judge_summary,
    parse_score,
    rejudge_report,
    rejudged_path,
)
from aieng.advanced_rag.evaluation.answers import JUDGE_PROMPT
from aieng.advanced_rag.metering import RunStopped


VERDICT = (
    '{"correct": true, "grounded": false, "abstained": false, "score": 80,'
    ' "reason": "Same entity."}'
)
UNSCORED = (
    '{"correct": true, "grounded": false, "abstained": false, "reason": "Same entity."}'
)


class Recorder:
    """A completion function that remembers its prompts."""

    def __init__(self, reply: str = VERDICT) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


def test_the_judge_sees_the_reference_aliases_and_the_generators_evidence() -> None:
    complete = Recorder()
    judge = RunJudge(complete, {"p1": "FINTRAC report text", "p2": "Other text"})

    verdict = judge.judge(
        "q1", "Who?", "Acme Ltd", ("Acme", "Acme Ltd"), ["p1", "missing"]
    )

    assert verdict is not None
    assert verdict.correct
    assert not verdict.grounded
    prompt = complete.prompts[0]
    assert "Acme (also accepted: Acme Ltd)" in prompt
    assert "FINTRAC report text" in prompt
    assert "Other text" not in prompt


def test_scores_are_named_for_langfuse_and_empty_without_a_verdict() -> None:
    judge = RunJudge(Recorder(), {})
    verdict = judge.judge("q1", "Who?", "Acme", ("Acme",), [])

    assert RunJudge.scores(verdict) == {
        "judge_correct": True,
        "judge_grounded": False,
        "judge_abstained": False,
        "judge_score": 80,
    }
    assert tuple(RunJudge.scores(verdict)) == JUDGE_SCORES
    assert RunJudge.scores(None) == {}


def test_a_reply_without_a_score_keeps_its_verdict_and_sends_no_score() -> None:
    verdict = RunJudge(Recorder(UNSCORED), {}).judge("q1", "Who?", "Acme", ("Acme",), [])

    assert verdict is not None
    assert verdict.correct
    assert verdict.score is None
    assert "judge_score" not in RunJudge.scores(verdict)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"score": 75}', 75),
        ('{"score": "60"}', 60),
        ('{"score": 49.6}', 50),
        ('{"score": 140}', 100),
        ('{"score": -5}', 0),
        ('```json\n{"score": 0}\n```', 0),
        ('{"score": "most of it"}', None),
        ('{"score": null}', None),
        ('{"correct": true}', None),
        ("no json here", None),
    ],
)
def test_parse_score_clamps_to_0_100_and_never_invents_a_zero(
    reply: str, expected: int | None
) -> None:
    assert parse_score(reply) == expected


def test_the_scored_prompt_is_the_shared_prompt_plus_a_score_field() -> None:
    assert '"score": an integer from 0 to 100' in SCORED_JUDGE_PROMPT
    assert SCORED_JUDGE_PROMPT.index('"score"') < SCORED_JUDGE_PROMPT.index('"reason"')
    # Removing the score field gives back the shared prompt exactly.
    start = SCORED_JUDGE_PROMPT.index('  "score":')
    end = SCORED_JUDGE_PROMPT.index('  "reason":')
    assert SCORED_JUDGE_PROMPT[:start] + SCORED_JUDGE_PROMPT[end:] == JUDGE_PROMPT
    complete = Recorder()
    RunJudge(complete, {}).judge("q1", "Who?", "Acme", ("Acme",), [])
    assert '"score": an integer from 0 to 100' in complete.prompts[0]


def test_judge_summary_averages_over_every_question_with_no_credit_for_gaps() -> None:
    records = [
        {"judge": {"correct": True, "grounded": True, "abstained": False, "score": 100}},
        {"judge": {"correct": False, "grounded": True, "abstained": False, "score": 50}},
        {"judge": {"correct": True, "grounded": False, "abstained": False}},
        {"judge": None},
    ]
    summary = judge_summary(records)

    assert summary["judge_correct"] == 0.5
    assert summary["judge_score"] == 150 / 4
    assert (summary["judged"], summary["unjudged"], summary["unscored"]) == (3, 1, 1)
    assert "judge_score" not in judge_summary([{"judge": {"correct": True, "grounded": True, "abstained": False}}])


def _report(path: Path) -> Path:
    report = {
        "spec": {"corpus": "toy", "method": "dense", "judge": {"model": "old"}},
        "spec_sha256": "old",
        "judge_scores": {"judge_correct": 1.0},
        "records": [
            {"question_id": "q1", "answer": "Acme", "generation_ids": ["p1"], "failure": None,
             "judge": {"correct": False, "grounded": True, "abstained": False, "reason": "old"}},
            {"question_id": "q2", "answer": "Beta", "generation_ids": [], "failure": None, "judge": None},
            {"question_id": "q3", "answer": "", "generation_ids": [], "failure": {"type": "Boom"}},
        ],
    }  # fmt: skip
    path.write_text(json.dumps(report))
    return path


QUESTIONS = {"q1": ("Who?", ("Acme",)), "q2": ("What?", ("Beta",)), "q3": ("Why?", ("x",))}


def test_rejudge_report_scores_every_answer_and_keeps_the_old_verdict(tmp_path: Path) -> None:
    source = _report(tmp_path / "dense_judged.json")
    out = rejudged_path(source)
    complete = Recorder()
    judge = RunJudge(complete, {"p1": "Acme is the company."}, model="judge-a")

    result = asyncio.run(rejudge_report(source, out, judge, QUESTIONS, workers=2))

    assert out.name == "dense_scored.json"
    assert json.loads(out.read_text()) == result
    assert "judge_previous" not in json.loads(source.read_text())["records"][0]
    q1, q2, q3 = result["records"]
    assert q1["judge"]["score"] == 80
    assert q1["judge_previous"]["reason"] == "old"
    assert q2["judge_previous"] is None
    assert "judge" not in q3  # a failed run has no answer to judge
    assert len(complete.prompts) == 2
    assert result["spec"]["judge"] == judge.spec()
    assert result["judge_scores"]["judge_score"] == 160 / 3
    assert result["rejudged"]["changed_correct"] == 1


def test_rejudge_report_resumes_and_refuses_another_judge(tmp_path: Path) -> None:
    source = _report(tmp_path / "dense_judged.json")
    out = rejudged_path(source)
    asyncio.run(rejudge_report(source, out, RunJudge(Recorder(), {}, model="judge-a"), QUESTIONS))

    again = Recorder()
    asyncio.run(rejudge_report(source, out, RunJudge(again, {}, model="judge-a"), QUESTIONS))
    assert again.prompts == []

    with pytest.raises(ValueError, match="another configuration"):
        asyncio.run(rejudge_report(source, out, RunJudge(Recorder(), {}, model="judge-b"), QUESTIONS))


def test_rejudge_report_needs_a_reference_for_every_question(tmp_path: Path) -> None:
    source = _report(tmp_path / "dense.json")
    with pytest.raises(ValueError, match="no reference"):
        asyncio.run(rejudge_report(source, tmp_path / "out.json", RunJudge(Recorder(), {}), {"q1": QUESTIONS["q1"]}))
    assert rejudged_path(source).name == "dense_scored.json"


def test_the_scored_judge_is_a_different_judge_from_the_unscored_one() -> None:
    scored = RunJudge(Recorder(), {}, model="judge-a").spec()
    unscored = RunJudge(Recorder(), {}, model="judge-a", template=JUDGE_PROMPT).spec()
    assert scored != unscored


def test_an_unreadable_reply_loses_only_that_verdict() -> None:
    judge = RunJudge(Recorder("I think it is correct."), {})
    assert judge.judge("q1", "Who?", "Acme", ("Acme",), []) is None


def test_a_stopped_run_still_raises() -> None:
    def stopped(prompt: str) -> str:
        raise RunStopped("spend limit")

    with pytest.raises(RunStopped):
        RunJudge(stopped, {}).judge("q1", "Who?", "Acme", ("Acme",), [])


def test_ajudge_matches_judge() -> None:
    judge = RunJudge(Recorder(), {"p1": "text"})
    verdict = asyncio.run(judge.ajudge("q1", "Who?", "Acme", ("Acme",), ["p1"]))
    assert verdict == judge.judge("q1", "Who?", "Acme", ("Acme",), ["p1"])


def test_spec_changes_with_the_model_and_the_prompt() -> None:
    base = RunJudge(Recorder(), {}, model="judge-a").spec()
    assert base["model"] == "judge-a"
    assert RunJudge(Recorder(), {}, model="judge-b").spec() != base
    assert (
        RunJudge(Recorder(), {}, model="judge-a", template=JUDGE_PROMPT + " ").spec()
        != base
    )
