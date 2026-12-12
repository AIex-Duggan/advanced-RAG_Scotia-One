"""Check the committed FINTRAC questions and their RI #2 corpus loading."""

import hashlib
import json
from collections import Counter

import pytest
from aieng.advanced_rag.corpora import fintrac
from synthesis_lab import corpora


PAYLOAD = json.loads((corpora.FINTRAC_DIR / "questions.json").read_text())
QUESTIONS = PAYLOAD["questions"]
TEST_PUBLICATIONS = set(PAYLOAD["split"]["test_publications"])
CATEGORIES = {"single-doc", "cross-doc", "aggregation", "scenario", "null"}


def test_question_ids_and_categories():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids)) and all(i.startswith("fintrac::") for i in ids)
    assert {q["category"] for q in QUESTIONS} == CATEGORIES
    assert {q["split"] for q in QUESTIONS} <= {"train", "test", "cross-split"}


def test_split_holds_out_whole_publications():
    for q in QUESTIONS:
        docs = set(q["documents"])
        if not docs:
            assert q["split"] in {"train", "test"}  # nulls are split by hash
        elif docs <= TEST_PUBLICATIONS:
            assert q["split"] == "test", q["id"]
        elif not docs & TEST_PUBLICATIONS:
            assert q["split"] == "train", q["id"]
        else:
            assert q["split"] == "cross-split", q["id"]
    assert 0.25 <= len(TEST_PUBLICATIONS) / 27 <= 0.4


def test_each_split_has_enough_multi_publication_questions():
    counts = Counter(q["split"] for q in QUESTIONS if q["category"] in {"cross-doc", "aggregation", "scenario"})
    assert counts["test"] >= 30 and counts["train"] >= 25


def test_evidence_matches_category():
    for q in QUESTIONS:
        documents = {e["document"] for e in q["evidence"]}
        assert sorted(documents) == q["documents"]
        if q["category"] == "null":
            assert q["answers"] == [] and q["evidence"] == [] and "answer_check" not in q
            continue
        assert q["answers"] and all(a.strip() for a in q["answers"])
        assert q["answer_check"] in {"span", "items", "title", "derived"}, q["id"]
        if q["answer_check"] in {"items", "title"}:
            assert q.get("items"), q["id"]
        if q["category"] in {"cross-doc", "aggregation"}:
            assert len(documents) >= 2, q["id"]
        if q["category"] == "single-doc":
            assert len(documents) == 1, q["id"]
        if q["category"] == "aggregation":
            assert len(q["items"]) >= 2, q["id"]


def test_anchors_are_short_locators_not_passages():
    # Anchors only locate evidence; long excerpts stay out of the repository.
    for q in QUESTIONS:
        for e in q["evidence"]:
            assert 1 <= len(e["anchor"].split()) <= 20, q["id"]


def test_missing_snapshot_explains_how_to_build(tmp_path):
    with pytest.raises(ValueError, match="build_fintrac_corpus.py"):
        corpora.load_fintrac("fintrac-test", snapshot=tmp_path / "absent.json")


LINES = ("Project Pomme tracks orchard layering.", "It reports to FINTRAC.")


def _fintrac_fixture(tmp_path, monkeypatch):
    """Write a one-page snapshot, manifest and questions; return the snapshot path."""
    rows = [
        {"id": "fintrac::a", "split": "test", "category": "single-doc", "type": "lookup", "question": "Q?",
         "answers": ["Pomme"], "documents": ["operation/demo"],
         "evidence": [{"document": "operation/demo", "anchor": "project pomme"}]},
        {"id": "fintrac::b", "split": "train", "category": "single-doc", "type": "lookup", "question": "Q2?",
         "answers": ["x"], "documents": ["operation/demo"],
         "evidence": [{"document": "operation/demo", "anchor": "orchard"}]},
        {"id": "fintrac::n", "split": "test", "category": "null", "type": "null", "question": "Q3?",
         "answers": [], "documents": [], "evidence": []},
    ]  # fmt: skip
    folder = tmp_path / "fintrac"
    folder.mkdir()
    (folder / "questions.json").write_text(json.dumps({"version": "t", "questions": rows}))
    publication = fintrac.Publication("operation/demo", "u", "Demo", "Operational alert", ("Fraud",), "2030-01-01")
    document = fintrac.layout_document("Demo", [fintrac.Section("Overview", LINES)])
    snap = fintrac.rechunk(
        fintrac.Snapshot(
            "2030-01-02T00:00:00+00:00",
            [publication],
            [],
            raw_fetch="20300102T000000Z",
            raw_digests={"operation/demo": "a" * 64},
            text_digests={"operation/demo": hashlib.sha256(document.text.encode()).hexdigest()},
            extraction_version=fintrac.EXTRACTION_VERSION,
            documents={"operation/demo": document},
        ),
        fintrac.DEFAULT_CHUNKS,
    )
    fintrac.write_snapshot(snap, tmp_path / "snapshot.json")
    (folder / "manifest.json").write_text(json.dumps(fintrac.manifest_from(snap)))
    monkeypatch.setattr(corpora, "FINTRAC_DIR", folder)

    return tmp_path / "snapshot.json"


def test_load_fintrac_excludes_nulls_and_records_provenance(tmp_path, monkeypatch):
    _fintrac_fixture(tmp_path, monkeypatch)
    loaded = corpora.load_fintrac("fintrac-test", snapshot=tmp_path / "snapshot.json")
    assert [q.question_id for q in loaded.questions] == ["fintrac::a"]
    assert loaded.questions[0].supporting_ids == ("fintrac::operation/demo::000",)
    # D0b: benchmark questions carry the gold spans and their documents' passage spans.
    [(doc, start, end)] = loaded.questions[0].evidence_spans
    text = fintrac.read_snapshot(tmp_path / "snapshot.json").documents[doc].text
    assert fintrac.normalize(text[start:end]) == "project pomme"
    assert [s[:2] for s in loaded.questions[0].passage_spans] == [("fintrac::operation/demo::000", doc)]
    assert loaded.provenance["split"] == "test"
    everything = corpora.load_fintrac("fintrac", snapshot=tmp_path / "snapshot.json")
    assert {q.question_id for q in everything.questions} == {"fintrac::a", "fintrac::b"}

    # A second chunk config loads from the same snapshot: same text, other passages.
    small = corpora.load_fintrac("fintrac", snapshot=tmp_path / "snapshot.json", chunks=fintrac.ChunkConfig(40))
    assert [p.text for p in everything.passages] == ["\n".join(LINES)]
    assert [p.text for p in small.passages] == list(LINES)
    assert small.provenance["corpus_sha256"] != everything.provenance["corpus_sha256"]
    assert "/c40-o0@" in small.provenance["revision"]
    assert everything.provenance["revision"].startswith(
        f"{fintrac.EXTRACTION_VERSION}+{fintrac.CHUNKER_VERSION}/c1500-o0@"
    )


def test_our_aml_set_loads_its_nulls(tmp_path, monkeypatch):
    # C6: our set's nulls reach the runner; the original set (commit aeb1fd3)
    # keeps excluding them.
    _fintrac_fixture(tmp_path, monkeypatch)
    folder = corpora.FINTRAC_DIR
    rows = json.loads((folder / "questions.json").read_text())["questions"]
    for row in rows:
        row["id"] = row["id"].replace("fintrac::", "fintrac::aml-")
    (folder / "questions-aml.json").write_text(json.dumps({"version": "t", "questions": rows}))
    loaded = corpora.load_fintrac("fintrac-aml-test", snapshot=tmp_path / "snapshot.json")
    assert [q.question_id for q in loaded.questions] == ["fintrac::aml-a", "fintrac::aml-n"]
    null = loaded.questions[1]
    assert null.answers == () and null.supporting_ids == () and null.structure == "null"
    assert null.category == "null" and null.passage_spans == ()
    assert [
        q.question_id for q in corpora.load_fintrac("fintrac-test", snapshot=tmp_path / "snapshot.json").questions
    ] == ["fintrac::a"]


def test_chunk_key_is_in_provenance_and_corpus_digest(tmp_path, monkeypatch):
    path = _fintrac_fixture(tmp_path, monkeypatch)
    default = corpora.load_fintrac("fintrac", snapshot=path)
    # c1500-o10 cuts the same single passage as the default here, yet is
    # still a different corpus: the config itself is part of the digest.
    same_cut = corpora.load_fintrac("fintrac", snapshot=path, chunks=fintrac.ChunkConfig(1500, 10))
    assert [p.text for p in same_cut.passages] == [p.text for p in default.passages]
    assert default.provenance["chunks"] == f"{fintrac.CHUNKER_VERSION}/c1500-o0"
    assert same_cut.provenance["chunks"] == f"{fintrac.CHUNKER_VERSION}/c1500-o10"
    assert same_cut.provenance["corpus_sha256"] != default.provenance["corpus_sha256"]


def test_chunk_config_is_refused_for_fixed_passage_corpora(tmp_path):
    with pytest.raises(ValueError, match="only to FINTRAC"):
        corpora.load_corpus("musique", tmp_path, chunks=fintrac.ChunkConfig(500))


def test_two_chunk_configs_get_separate_vector_caches(tmp_path, monkeypatch):
    import numpy as np  # noqa: PLC0415
    from synthesis_lab import vectors  # noqa: PLC0415

    class FakeEncoder:
        calls = 0

        def describe(self):
            return {"fake": True}

        def encode(self, texts):
            FakeEncoder.calls += 1
            return [[float(len(t))] * 384 for t in texts]

        def encode_queries(self, texts):
            return [[1.0] * 384 for _ in texts]

    monkeypatch.setattr(vectors, "local_embedder", lambda _: FakeEncoder())
    path = _fintrac_fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    default = corpora.load_fintrac("fintrac", snapshot=path)
    small = corpora.load_fintrac("fintrac", snapshot=path, chunks=fintrac.ChunkConfig(40))

    docs_default, _, manifest_default = vectors.corpus_vectors(default, cache)
    docs_small, _, manifest_small = vectors.corpus_vectors(small, cache)
    folders = {vectors.vector_folder(c, cache) for c in (default, small)}
    assert len(folders) == 2 and all((f / "documents.npy").exists() for f in folders)
    assert docs_default.shape == (1, 384) and docs_small.shape == (2, 384)
    assert manifest_default["identity"]["chunks"] != manifest_small["identity"]["chunks"]
    # Loading the default again reuses its own cache instead of re-encoding.
    calls = FakeEncoder.calls
    again, _, _ = vectors.corpus_vectors(default, cache)
    assert FakeEncoder.calls == calls and np.array_equal(again, docs_default)


def test_fixed_passage_corpora_keep_their_vector_path(tmp_path):
    from synthesis_lab import vectors  # noqa: PLC0415

    musique = corpora.Corpus("musique", (), (), {"corpus_sha256": "x"})
    assert vectors.vector_folder(musique, tmp_path) == tmp_path / "vectors" / "musique"


def test_truncation_report_counts_passages_over_the_window(caplog):
    from synthesis_lab.vectors import truncation_report  # noqa: PLC0415

    class Tokenizer:
        def __call__(self, texts):
            return {"input_ids": [t.split() for t in texts]}

    class Model:
        tokenizer = Tokenizer()

    class Encoder:
        max_seq_length = 3
        document_prompt = ""
        model = Model()

    report = truncation_report(Encoder(), ["a b", "a b c", "a b c d e"])
    assert report == {"token_limit": 3, "max_tokens": 5, "truncated_passages": 1}
    assert "1 of 3 passages exceed" in caplog.text
    assert truncation_report(object(), ["a"]) is None


def test_aml_corpus_names_load_our_question_file():
    from run_benchmark import build_parser  # noqa: PLC0415

    assert corpora.fintrac_question_file("fintrac-aml-train") == "questions-aml.json"
    assert corpora.fintrac_question_file("fintrac-test") == "questions.json"
    assert set(corpora.FINTRAC_SPLITS) <= set(build_parser()._option_string_actions["--corpus"].choices)
    for name in corpora.FINTRAC_QUESTION_FILES:
        assert (corpora.FINTRAC_DIR / name).exists()


def test_null_split_follows_near_documents_or_the_id_hash(tmp_path):
    # C6: a null has no evidence, so its split follows the publications it
    # resembles; with none it is split by the hash of its id.
    from build_fintrac_corpus import null_split_problems  # noqa: PLC0415

    def null(qid, split, near):
        row = {"id": qid, "split": split, "answers": [], "evidence": []}
        return row if near is None else row | {"near_documents": near}

    rows = [
        null("fintrac::aml-1", "test", ["operation/rf"]),
        null("fintrac::aml-2", "train", ["operation/rf"]),  # rf is a test publication
        null("fintrac::aml-83", "train", []),  # sha256 of the id is 1 mod 3
        null("fintrac::aml-4", "train", None),
        null("fintrac::aml-5", "train", ["operation/gone"]),
        {"id": "fintrac::aml-6", "split": "train", "answers": ["x"]},
    ]
    path = tmp_path / "questions-aml.json"
    path.write_text(json.dumps({"questions": rows}))
    problems = null_split_problems(path, ["operation/rf"], {"operation/rf", "operation/real"})
    assert [p.split("::")[1].split(":")[0] for p in problems] == ["aml-2", "aml-4", "aml-5"]


def test_our_nulls_follow_the_null_split_rule():
    from build_fintrac_corpus import AML_QUESTIONS, null_split_problems  # noqa: PLC0415

    payload = json.loads(AML_QUESTIONS.read_text())
    nulls = [q for q in payload["questions"] if not q["answers"]]
    assert nulls and all(q["category"] == "null" and q["family"] == "null" and not q["documents"] for q in nulls)
    known = {d for q in nulls for d in q["near_documents"]}
    assert null_split_problems(AML_QUESTIONS, sorted(TEST_PUBLICATIONS), known) == []
