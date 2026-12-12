"""Paired records, failure accounting, corpus integrity, and rewrite contracts."""

import hashlib
import json
from dataclasses import replace

import pytest
from aieng.advanced_rag.corpora.natural_questions import NQPaths, load_nq, parse_nq
from aieng.advanced_rag.corpora.sources import ChecksumMismatchError
from export_results import compact_report, recorded_subset
from run_benchmark import experiment_spec, open_report
from run_evaluation import compare, replay
from synthesis_lab.corpora import Corpus, Question, load_rewrites
from synthesis_lab.decision_grid import decision_grid
from synthesis_lab.evaluation import paired_comparison, summarize
from synthesis_lab.tutorial import synthetic_corpus


def test_nq_parser_preserves_aliases_and_maps_support_text():
    corpus = json.dumps([{"title": "A", "text": "passage"}]).encode()
    raw = [
        {
            "question": "Who?",
            "reference": ["Ada", "A. Ada"],
            "contexts": [{"title": "A", "text": "passage", "is_supporting": True}],
        }
    ]
    p, q = parse_nq(json.dumps(raw).encode(), corpus)
    assert q[0].answers == ("Ada", "A. Ada")
    assert q[0].supporting_ids == (p[0].passage_id,)
    raw[0]["contexts"][0]["text"] = "missing"
    with pytest.raises(ValueError, match="missing"):
        parse_nq(json.dumps(raw).encode(), corpus)


def test_nq_loader_checks_explicit_paths(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[]")
    with pytest.raises(ChecksumMismatchError):
        load_nq(NQPaths(path, path))


def test_failed_questions_count_and_incomplete_reports_cannot_score():
    questions = [
        Question("q", "Who?", ("Ada",), ("p",), "single-hop"),
        Question("q2", "Who?", ("Ada",), ("p",), "single-hop"),
    ]
    rows = [
        {
            "question_id": "q",
            "answer": "Ada",
            "abstained": False,
            "retrieved_ids": ["p"],
            "generation_ids": ["p"],
            "citation_ids": ["p"],
        },
        {"question_id": "q2", "failure": {"type": "outage"}},
    ]
    scores = summarize(questions, rows)["overall"]
    assert scores["questions"] == 2
    assert scores["metrics"]["exact_match"] == 0.5
    assert scores["metrics"]["recall_at_20"] == 0.5
    with pytest.raises(ValueError, match="exactly"):
        summarize(questions, rows[:1])
    comparison = paired_comparison(questions, rows, rows, samples=100)
    assert comparison["differences"]["token_f1"] == {"mean": 0, "low": 0, "high": 0}


def test_resume_rejects_changed_spec_and_duplicate_rows(tmp_path):
    path = tmp_path / "report.json"
    spec = {"questions": [{"id": "q", "text": "Who?"}]}
    report = open_report(path, spec)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="differs"):
        open_report(path, spec | {"prompt": "changed"})
    report["records"] = [{"question_id": "q"}, {"question_id": "q"}]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coverage"):
        open_report(path, spec)


def test_rewrites_are_paired_and_keep_gold_separate(tmp_path):
    corpus = Corpus("musique", (), (Question("q", "Original", ("Ada",), ("p",), "2-hop"),), {})
    path = tmp_path / "rewrites.json"
    payload = {"version": "v1", "pairs": [{"question_id": "q", "plain": "Plain?", "obfuscated": "Hidden?"}]}
    path.write_text(json.dumps(payload))
    result = load_rewrites(path, corpus)
    assert [q.wording for q in result.questions] == ["plain", "obfuscated"]
    assert all(q.answers == ("Ada",) and q.original_id == "q" for q in result.questions)
    payload["pairs"].append(payload["pairs"][0])
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate"):
        load_rewrites(path, corpus)
    with pytest.raises(ValueError, match="exactly"):
        paired_comparison(result.questions, [], [])
    assert replace(result.questions[0], answers=("other",)).question == "Plain?"


def test_compact_export_replays_without_corpus_text():
    corpus, _, _ = synthetic_corpus()
    q = corpus.questions[0]
    spec = {
        "corpus": corpus.name,
        "provenance": corpus.provenance,
        "questions": [{"id": q.question_id, "text": q.question}],
    }
    rows = [
        {
            "question_id": q.question_id,
            "answer": "Oslo",
            "abstained": False,
            "retrieved_ids": list(q.supporting_ids),
            "generation_ids": list(q.supporting_ids),
            "citation_ids": list(q.supporting_ids),
            "trace": {"private": "source text"},
        }
    ]
    report = {
        "completed": True,
        "coverage_complete": True,
        "spec": spec,
        "spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
        "records": rows,
        "scores": summarize([q], rows),
        "cost_note": "fixture",
    }
    report["workers"] = 3
    report["execution_wall_seconds"] = 12.5
    compact = compact_report(report, corpus)
    assert compact["workers"] == 3 and compact["execution_wall_seconds"] == 12.5
    assert "text" not in compact["spec"]["questions"][0]
    assert "trace" not in compact["records"][0]
    assert "answer" not in compact["records"][0]
    assert compact["records"][0]["token_f1"] == 1.0
    verified, _ = replay(compact, corpus)
    assert verified["score_replayed"]
    compact["records"][0]["token_f1"] = 0.0
    with pytest.raises(ValueError, match="metrics"):
        replay(compact, corpus)
    report["spec"]["unrecorded_prompt_change"] = True
    with pytest.raises(ValueError, match="specification digest"):
        compact_report(report, corpus)


def test_complete_coverage_keeps_failed_sessions_in_the_denominator():
    corpus, _, _ = synthetic_corpus()
    corpus = replace(corpus, name="musique")
    q = corpus.questions[0]
    spec = {
        "corpus": corpus.name,
        "method": "ircot",
        "provenance": corpus.provenance,
        "questions": [{"id": q.question_id, "text": q.question}],
    }
    rows = [{"question_id": q.question_id, "failure": {"type": "TimeoutError"}, "abstained": True}]
    report = {
        "completed": False,
        "coverage_complete": True,
        "spec": spec,
        "spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
        "records": rows,
        "scores": summarize([q], rows),
        "cost_note": "fixture",
    }
    exported = compact_report(report, corpus)
    assert exported["completed"] and not exported["execution_success"]
    verified, _ = replay(exported, corpus)
    scores = verified["scores"]["overall"]
    assert scores["questions"] == 1
    assert scores["metrics"]["failure"] == 1 and scores["metrics"]["exact_match"] == 0
    assert (
        next(c for c in decision_grid([verified]) if c["method"] == "ircot" and c["complexity"] == "2-hop")["status"]
        == "measured_with_failures"
    )
    exported["records"] = []
    with pytest.raises(ValueError, match="exactly"):
        replay(exported, corpus)


def test_failed_partial_result_receives_no_generation_or_citation_credit():
    question = Question("q", "Who?", ("Ada",), ("p",), "2-hop")
    row = {
        "question_id": "q",
        "answer": "Ada",
        "abstained": False,
        "retrieved_ids": ["p"],
        "generation_ids": ["p"],
        "citation_ids": ["p"],
        "failure": {"type": "provider_error"},
    }
    metrics = summarize([question], [row])["overall"]["metrics"]
    assert metrics["failure"] == 1
    for key in (
        "exact_match",
        "token_f1",
        "recall_at_20",
        "generation_recall",
        "generation_all_supports",
        "answered_with_valid_citations",
    ):
        assert metrics[key] == 0


def test_response_cache_namespace_is_part_of_resume_identity(tmp_path):

    corpus, _, _ = synthetic_corpus()
    first = experiment_spec(corpus, "dense", response_cache=tmp_path / "first")
    second = experiment_spec(corpus, "dense", response_cache=tmp_path / "second")
    path = tmp_path / "report.json"
    path.write_text(json.dumps(open_report(path, first)))
    with pytest.raises(ValueError, match="configuration differs"):
        open_report(path, second)
    assert "response_cache_namespace" not in experiment_spec(corpus, "dense")
    assert first["response_cache_namespace"] == "first"


def test_corrective_cohort_requires_all_three_controls_before_reporting():
    corpus, _, _ = synthetic_corpus()
    corpus = replace(corpus, name="musique")
    with pytest.raises(ValueError, match="requires one dense"):
        compare([], {"musique": corpus}, corrective_reports=[])


def test_corrective_supplement_keeps_its_own_controls_and_updates_grid(tmp_path):
    corpus, _, _ = synthetic_corpus()
    corpus = replace(corpus, name="musique")
    question = corpus.questions[0]
    row = {
        "question_id": question.question_id,
        "answer": "Oslo",
        "abstained": False,
        "retrieved_ids": list(question.supporting_ids),
        "generation_ids": list(question.supporting_ids),
        "citation_ids": list(question.supporting_ids),
    }

    def report(method, cache):
        spec = experiment_spec(corpus, method, response_cache=cache)
        value = open_report(tmp_path / (method + ".json"), spec)
        return value | {
            "completed": True,
            "coverage_complete": True,
            "records": [dict(row)],
            "scores": summarize(corpus.questions, [row]),
        }

    core = report("dense", None)
    cohort = [report(method, tmp_path / "cohort") for method in ("dense", "graded-single-pass", "corrective")]
    result = compare([core], {"musique": corpus}, corrective_reports=cohort)
    assert len(result["reports"]) == 1
    assert len(result["corrective_cohort"]["reports"]) == 3
    assert {c["control"] for c in result["corrective_cohort"]["comparisons"] if c["method"] == "corrective"} == {
        "dense",
        "graded-single-pass",
    }
    cell = next(c for c in result["grid"] if c["method"] == "corrective" and c["complexity"] == "2-hop")
    assert cell["status"] == "measured" and cell["comparison_set"] == "corrective_cohort"
    cohort[1]["spec"]["bounds"]["generation_passages"] = 4
    cohort[1]["spec_sha256"] = hashlib.sha256(json.dumps(cohort[1]["spec"], sort_keys=True).encode()).hexdigest()
    with pytest.raises(ValueError, match="unmatched inputs or answer settings"):
        compare([core], {"musique": corpus}, corrective_reports=cohort)
    cohort[1]["spec"]["bounds"]["generation_passages"] = 5
    cohort[1]["spec_sha256"] = hashlib.sha256(json.dumps(cohort[1]["spec"], sort_keys=True).encode()).hexdigest()
    cohort[-1]["spec"]["response_cache_namespace"] = "different"
    with pytest.raises(ValueError, match="namespace"):
        compare([core], {"musique": corpus}, corrective_reports=cohort)


def test_replay_rejects_duplicate_or_oversized_reader_evidence():
    corpus, _, _ = synthetic_corpus()
    question = corpus.questions[0]
    ids = [p.passage_id for p in corpus.passages[:6]]
    spec = {
        "corpus": corpus.name,
        "provenance": corpus.provenance,
        "questions": [{"id": question.question_id, "text": question.question}],
        "bounds": {"generation_passages": 5},
    }
    for generation in (ids, [ids[0], ids[0]]):
        row = {
            "question_id": question.question_id,
            "answer": "Oslo",
            "abstained": False,
            "retrieved_ids": ids,
            "generation_ids": generation,
            "citation_ids": [],
        }
        report = {
            "spec": spec,
            "spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
            "coverage_complete": True,
            "records": [row],
            "scores": summarize(corpus.questions, [row]),
        }
        with pytest.raises(ValueError, match="generation"):
            replay(report, corpus)


def test_recorded_subset_preserves_parent_identity_and_does_not_fill_full_grid(tmp_path):
    corpus, _, _ = synthetic_corpus()
    first = corpus.questions[0]
    corpus = replace(corpus, name="musique", questions=(first, replace(first, question_id="extra")))
    row = {
        "question_id": first.question_id,
        "answer": "Oslo",
        "abstained": False,
        "retrieved_ids": list(first.supporting_ids),
        "generation_ids": list(first.supporting_ids),
        "citation_ids": list(first.supporting_ids),
    }
    reports = []
    for method in ("dense", "graded-single-pass", "corrective"):
        parent = open_report(
            tmp_path / (method + ".json"), experiment_spec(corpus, method, response_cache=tmp_path / "cache")
        )
        parent["records"] = [row]
        subset = compact_report(recorded_subset(parent, corpus, 1), corpus)
        assert subset["execution_spec_sha256"] == parent["spec_sha256"]
        assert subset["source_report_completed"] is False
        assert subset["selection"]["parent_selected_questions"] == 2
        assert subset["execution_wall_seconds"] is None
        reports.append(subset)
        with pytest.raises(ValueError, match="unfinished"):
            recorded_subset(parent, corpus, 2)
        assert parent["completed"] is False and len(parent["spec"]["questions"]) == 2
    result = compare([], {"musique": corpus}, corrective_reports=reports)
    assert result["corrective_cohort"]["full_corpus_coverage"] is False
    assert result["corrective_cohort"]["reports"][0]["scores"]["overall"]["questions"] == 1
    assert all(c["status"] == "pending" for c in result["grid"] if c["method"] == "corrective")


# D0b: retrieval scored as evidence-span coverage.


def _span_question(evidence, passages):
    return Question(
        "q", "Q?", ("a",), tuple(pid for pid, *_ in passages), "single-doc",
        evidence_spans=tuple(evidence), passage_spans=tuple(passages),
    )  # fmt: skip


def test_span_coverage_unions_passages_and_averages_evidence():
    from synthesis_lab.evaluation import span_coverage  # noqa: PLC0415

    passages = [("p1", "d", 0, 15), ("p2", "d", 12, 30), ("p3", "e", 0, 50), ("p4", "d", 40, 60)]
    question = _span_question([("d", 10, 20), ("e", 0, 10)], passages)
    assert span_coverage(question, ["p1", "p2", "p3"]) == (1.0, 1.0)
    assert span_coverage(question, ["p1"]) == (0.25, 0.0)  # half of one span, none of the other
    assert span_coverage(question, ["p1", "p1", "p3"]) == (0.75, 0.0)
    assert span_coverage(question, ["p4", "unknown"]) == (0.0, 0.0)


def test_coverage_does_not_penalise_an_anchor_held_by_two_overlapping_passages():
    # With overlapping chunks, both passages contain the whole anchor, so both
    # are gold; retrieving either one is enough evidence.
    question = _span_question([("d", 100, 120)], [("p1", "d", 0, 130), ("p2", "d", 90, 300)])
    row = {"question_id": "q", "answer": "a", "abstained": False, "retrieved_ids": ["p1"], "generation_ids": ["p1"]}
    metrics = summarize([question], [row])["overall"]["metrics"]
    assert metrics["generation_recall"] == 0.5 and metrics["generation_all_supports"] == 0.0
    assert metrics["generation_span_coverage"] == 1.0
    assert metrics["generation_all_spans_covered"] == 1.0
    assert metrics["span_coverage_at_5"] == 1.0


def test_coverage_is_only_reported_where_spans_exist():
    question = Question("q", "Q?", ("a",), ("p1",), "single-doc")
    row = {"question_id": "q", "answer": "a", "abstained": False, "retrieved_ids": ["p1"], "generation_ids": ["p1"]}
    metrics = summarize([question], [row])["overall"]["metrics"]
    assert "generation_span_coverage" not in metrics and "span_coverage_at_5" not in metrics


def test_failed_rows_get_no_coverage():
    question = _span_question([("d", 0, 10)], [("p1", "d", 0, 10)])
    row = {"question_id": "q", "failure": "timeout", "retrieved_ids": ["p1"], "generation_ids": ["p1"]}
    metrics = summarize([question], [row])["overall"]["metrics"]
    assert metrics["generation_span_coverage"] == 0.0 and metrics["span_coverage_at_5"] == 0.0


# M5: answers scored by items (decision 10).


def _item_question(qid="q", items=(), answers=("Bank of Montreal", "BMO")):
    return Question(qid, "Q?", answers, ("p1",), "single-doc", items=items, scored_by_items=True)


def _row_for(qid, answer):
    return {"question_id": qid, "answer": answer, "abstained": False, "retrieved_ids": ["p1"], "generation_ids": ["p1"]}


def test_item_metrics_score_wrong_and_padded_answers():
    question = _item_question()
    right = summarize([question], [_row_for("q", "It is led by BMO.")])["overall"]["metrics"]
    wrong = summarize([question], [_row_for("q", "TD Bank leads it.")])["overall"]["metrics"]
    padded = summarize([question], [_row_for("q", "BMO, TD or RBC")])["overall"]["metrics"]
    assert (right["item_recall"], right["item_precision"]) == (1.0, 1.0)
    assert (wrong["item_recall"], wrong["item_precision"]) == (0.0, 0.0)
    assert padded["item_recall"] == 1.0 and padded["item_precision"] == pytest.approx(1 / 3)


def test_item_metrics_only_for_questions_scored_by_items():
    plain = Question("q", "Q?", ("a",), ("p1",), "single-doc")
    metrics = summarize([plain], [_row_for("q", "a")])["overall"]["metrics"]
    assert "item_recall" not in metrics


def test_compact_export_keeps_item_scores():
    from export_results import _answer_scores  # noqa: PLC0415
    from synthesis_lab.evaluation import question_scores  # noqa: PLC0415

    question = _item_question(items=(("Combat 18",), ("Blood and Honour",)))
    row = _row_for("q", "Combat 18 only")
    stored = _answer_scores(question, row)
    assert stored["item_recall"] == 0.5 and "token_f1" in stored
    compact = {k: v for k, v in row.items() if k != "answer"} | stored
    assert question_scores(question, compact)["item_recall"] == 0.5


def test_paired_comparison_bootstraps_item_metrics():
    questions = [_item_question(f"q{i}") for i in range(4)]
    arm = [_row_for(f"q{i}", "BMO") for i in range(4)]
    control = [_row_for(f"q{i}", "TD") for i in range(4)]
    result = paired_comparison(questions, arm, control, samples=250)
    assert {"item_recall", "item_precision", "item_f1"} <= set(result["differences"])
    assert result["differences"]["item_recall"]["mean"] == 1.0


def test_summary_reports_each_evidence_structure():
    questions = [
        Question("a", "Q?", ("x",), ("p1",), "single-doc", structure="single-hop"),
        Question("b", "Q?", ("x",), ("p1",), "scenario", structure="in-doc multi-hop"),
    ]
    rows = [_row_for("a", "x"), _row_for("b", "y")]
    report = summarize(questions, rows)
    assert report["structure:single-hop"]["questions"] == 1
    assert report["structure:in-doc multi-hop"]["metrics"]["exact_match"] == 0.0


# C6: null questions are scored by abstention (decision 8).


def _null_question(qid):
    return Question(qid, "Q?", (), (), "null", structure="null")


def _abstain(qid):
    return {"question_id": qid, "answer": "", "abstained": True, "retrieved_ids": ["p1"], "generation_ids": ["p1"]}


def test_nulls_are_scored_by_abstention_beside_answerable_questions():
    questions = [_item_question("a"), _item_question("b"), _null_question("n1"), _null_question("n2")]
    rows = [
        _row_for("a", "BMO"),
        _abstain("b"),  # a false abstention
        _abstain("n1"),  # the right call
        {"question_id": "n2", "failure": {"type": "outage"}},  # a failure is not an abstention
    ]
    report = summarize(questions, rows)
    # "overall" keeps the answerable questions only, so its answer metrics
    # mean what they meant before nulls were loaded.
    assert report["overall"]["questions"] == 2
    assert report["overall"]["metrics"]["item_recall"] == 0.5
    assert report["overall"]["abstention"] == {
        "null_questions": 2,
        "null_abstention_rate": 0.5,
        "answerable_questions": 2,
        "false_abstention_rate": 0.5,
    }
    assert report["null"]["metrics"] == {"abstained": 1.0, "failure": 0.5, "correct_abstention": 0.5}
    assert set(report["structure:null"]["metrics"]) == {"abstained", "failure", "correct_abstention"}


def test_a_null_answered_with_text_is_not_a_correct_abstention():
    report = summarize([_item_question("a"), _null_question("n")], [_row_for("a", "BMO"), _row_for("n", "BMO")])
    assert report["null"]["metrics"]["correct_abstention"] == 0.0
    assert report["overall"]["abstention"]["null_abstention_rate"] == 0.0


def test_without_nulls_the_summary_has_no_abstention_block():
    report = summarize([_item_question("a")], [_row_for("a", "BMO")])
    assert "abstention" not in report["overall"] and "null" not in report


def test_a_category_may_not_mix_nulls_and_answerable_questions():
    mixed = Question("n", "Q?", (), (), "single-doc")
    with pytest.raises(ValueError, match="mixes null"):
        summarize([_item_question("a"), mixed], [_row_for("a", "BMO"), _abstain("n")])


def test_paired_comparison_adds_abstention_differences_after_the_answer_keys():
    answerable = [_item_question(f"q{i}") for i in range(4)]
    nulls = [_null_question(f"n{i}") for i in range(3)]
    arm = [_row_for(f"q{i}", "BMO") for i in range(4)] + [_abstain(f"n{i}") for i in range(3)]
    control = [_row_for(f"q{i}", "TD") for i in range(4)] + [_row_for(f"n{i}", "BMO") for i in range(3)]
    with_nulls = paired_comparison(answerable + nulls, arm, control, samples=250)
    without = paired_comparison(answerable, arm[:4], control[:4], samples=250)
    assert with_nulls["differences"]["null_correct_abstention"]["mean"] == 1.0
    assert with_nulls["differences"]["false_abstention"]["mean"] == 0.0
    assert with_nulls["original_ids"] == 4
    # The answer intervals draw the same samples with or without nulls.
    assert {k: v for k, v in with_nulls["differences"].items() if k in without["differences"]} == without["differences"]
    with pytest.raises(ValueError, match="answerable"):
        paired_comparison(nulls, arm[4:], control[4:], samples=10)


# V-D6: Langfuse labels single out one person's run in the shared project.


def test_trace_labels_tag_owner_experiment_and_chunks():
    from types import SimpleNamespace  # noqa: PLC0415

    from run_benchmark import OPTIONAL_TRACED_SCORES, TRACED_SCORES, trace_labels  # noqa: PLC0415

    corpus = Corpus(
        "fintrac-train",
        (),
        (),
        {"chunks": "fintrac-chunk-v2/c1500-o0", "corpus_sha256": "abc", "annotations_sha256": None, "split": "train"},
    )
    models = SimpleNamespace(generation=SimpleNamespace(model="Qwen3_6-35B-A3B"))
    tags, metadata = trace_labels(corpus, "dense", models, owner="zoey", experiment="E1")
    assert tags == ["ri2", "fintrac-train", "dense", "owner:zoey", "exp:E1", "chunks:fintrac-chunk-v2/c1500-o0"]
    assert metadata["corpus_sha256"] == "abc" and "annotations_sha256" not in metadata
    assert metadata["git_revision"]
    bare, _ = trace_labels(Corpus("musique", (), (), {}), "dense", models)
    assert bare == ["ri2", "musique", "dense"]
    assert not set(TRACED_SCORES) & set(OPTIONAL_TRACED_SCORES)


def test_token_budget_enters_the_spec_and_the_trace_tags():
    from types import SimpleNamespace  # noqa: PLC0415

    from run_benchmark import trace_labels  # noqa: PLC0415

    corpus, _, _ = synthetic_corpus()
    plain = experiment_spec(corpus, "dense")
    budgeted = experiment_spec(corpus, "dense", token_budget=2000)
    # Without a budget the spec is as before, so earlier reports still resume.
    assert "token_budget" not in plain["bounds"] and plain["bounds"]["generation_passages"] == 5
    assert budgeted["bounds"]["token_budget"]["tokens"] == 2000
    assert budgeted["bounds"]["retrieval_depth"] == budgeted["bounds"]["generation_passages"] == 40
    models = SimpleNamespace(generation=SimpleNamespace(model="m"))
    tags, metadata = trace_labels(Corpus("musique", (), (), {}), "dense", models, token_budget=2000)
    assert tags[-1] == "budget:2000" and metadata["token_budget"] == 2000
