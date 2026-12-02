"""FINTRAC page extraction, chunking, manifest drift, and anchor resolution.

Fixtures imitate the Web Experience Toolkit markup the live pages use, with
invented text, so the tests need no network and carry no publication content.
"""

import dataclasses
import hashlib
import json

import pytest
from aieng.advanced_rag.corpora.musique import Passage

from aieng.advanced_rag.corpora import fintrac


INDEX = json.dumps(
    {
        "data": [
            {
                "Topic(s)": "Fraud; Money services businesses",
                "Title of publication": "<a href='/intel/operation/demo-eng'>Demo alert on invented fraud</a>",
                "Type of publication": "Operational alert",
                "Date published": "2030-01-02",
            },
            {
                "Topic(s)": "Sanctions evasion",
                "Title of publication": "<a href='/intel/bulletins/other-eng'>Other bulletin</a>",
                "Type of publication": "Special bulletin",
                "Date published": "2031-05-06",
            },
        ]
    }
).encode()

PAGE = """<!DOCTYPE html><html><head><title>x</title></head><body>
<nav><p>Menu text that must not appear</p></nav>
<main property="mainContentOfPage" class="container">
<h1 id="wb-cont">Operational alert: Invented fraud</h1>
<p>Reference number: DEMO-2030-OA001<br />January 2030</p>
<div class="row"><div class="col-md-6"><a class="gc-dwnld-lnk" href="x.pdf">
<div class="well gc-dwnld"><p>Invented alert (PDF version, 10 KB)</p></div></a></div></div>
<p>The invented scheme moves funds through orchard cooperatives<sup id="fn1-rf"><a class="fn-lnk" href="#fn1"><span class="wb-inv"> Footnote </span>1</a></sup> in three provinces.</p>
<h2>Project Pomme</h2>
<aside class="col-md-6 pull-right well"><p>Project Pomme is led by the Example Credit Union and supported by FINTRAC.</p></aside>
<p>Launched in 2029, the project tracks fruit-based layering.</p>
<h2>Indicators</h2>
<h3>Indicators relating to transactions</h3>
<ul>
  <li>Schemes involving fruit invoices, including the following:
    <ul><li>Phantom apples: paying for apples that never ship.</li>
        <li>Pear structuring: deposits just under the threshold.</li></ul>
  </li>
  <li>Use of the keyword &#35;orchard in reports.</li>
</ul>
<h2>Contact FINTRAC</h2>
<ul><li>Telephone: 1-800-000-0000</li></ul>
<aside class="wb-fnote" role="note"><dl><dt>Footnote 1</dt><dd id="fn1"><p>Footnote text that must not appear.</p></dd></dl></aside>
<div class="pagedetails"><dl id="wb-dtmd"><dt>Date Modified:</dt><dd><time>2030-01-03</time></dd></dl></div>
</main>
<footer><p>Footer text that must not appear</p></footer>
</body></html>"""


def _publication() -> fintrac.Publication:
    return next(p for p in fintrac.parse_index(INDEX) if p.slug == "operation/demo")


def test_index_parses_metadata_and_slugs():
    pubs = fintrac.parse_index(INDEX)
    assert [p.slug for p in pubs] == ["bulletins/other", "operation/demo"]
    demo = pubs[1]
    assert demo.url == "https://fintrac-canafe.canada.ca/intel/operation/demo-eng"
    assert demo.topics == ("Fraud", "Money services businesses")
    assert demo.kind == "Operational alert" and demo.published == "2030-01-02"


def test_index_rejects_duplicate_and_foreign_links():
    row = json.loads(INDEX)["data"][0]
    with pytest.raises(ValueError, match="duplicate"):
        fintrac.parse_index(json.dumps({"data": [row, row]}).encode())
    with pytest.raises(ValueError, match="unexpected"):
        fintrac.slug_for("https://example.com/intel/x-eng")


def test_extraction_keeps_content_and_drops_furniture():
    title, sections = fintrac.extract_sections(PAGE)
    assert title == "Operational alert: Invented fraud"
    assert [s.heading for s in sections] == ["Overview", "Project Pomme", "Indicators"]
    text = "\n".join(line for s in sections for line in s.lines)
    assert "DEMO-2030-OA001 January 2030" in text  # <br> becomes a space
    assert "orchard cooperatives in three provinces" in text  # footnote marker removed
    assert "Example Credit Union" in text  # aside.well callouts are content
    assert "Phantom apples" in text and "#orchard" in text
    for absent in (
        "Menu text",
        "PDF version",
        "Footnote text",
        "Date Modified",
        "Telephone",
        "Footer text",
    ):
        assert absent not in text


def test_nested_list_items_become_separate_lines():
    _, sections = fintrac.extract_sections(PAGE)
    lines = {s.heading: s.lines for s in sections}["Indicators"]
    assert lines[0] == "Indicators relating to transactions"
    assert lines[1] == "Schemes involving fruit invoices, including the following:"
    assert lines[2].startswith("Phantom apples")


def test_chunking_ids_titles_and_limit():
    title, sections = fintrac.extract_sections(PAGE)
    passages = fintrac.chunk_sections(_publication(), title, sections, limit=80)
    assert [p.passage_id for p in passages] == [
        f"fintrac::operation/demo::{i:03d}" for i in range(len(passages))
    ]
    assert all(len(p.text) <= 80 for p in passages)
    assert passages[0].title == title
    assert any(p.title == f"{title} - Indicators" for p in passages)


def test_long_lines_split_at_sentences():
    long = " ".join(f"Sentence number {i} is here." for i in range(40))
    pieces = fintrac._split_long(long, 100)
    assert all(len(p) <= 100 for p in pieces) and " ".join(pieces) == long


def test_page_without_main_content_is_rejected():
    with pytest.raises(ValueError):
        fintrac.extract_sections("<html><body><p>no main</p></body></html>")


def test_normalize_folds_typography():
    assert (
        fintrac.normalize("Canada’s  “fee” – Montréal") == 'canada\'s "fee" - montréal'
    )


def _pages(page: str = PAGE) -> dict[str, bytes]:
    return {fintrac.INDEX_URL: INDEX, _publication().url: page.encode()}


def _snapshot(tmp_path) -> fintrac.Snapshot:
    return fintrac.build_snapshot(
        tmp_path / "raw",
        download=_pages().__getitem__,
        delay_seconds=0,
        slugs={"operation/demo"},
    )


def test_snapshot_round_trip_and_manifest(tmp_path):
    snap = _snapshot(tmp_path)
    path = tmp_path / "snapshot.json"
    fintrac.write_snapshot(snap, path)
    again = fintrac.read_snapshot(path)
    assert again.passages == snap.passages and again.digests == snap.digests
    assert again.raw_fetch == snap.raw_fetch is not None
    assert (
        again.raw_digests == snap.raw_digests
        and again.text_digests == snap.text_digests
    )
    assert again.extraction_version == fintrac.EXTRACTION_VERSION
    manifest = fintrac.manifest_from(snap)
    assert manifest["manifest_version"] == 2
    [doc] = manifest["documents"]
    assert doc["passages"] == len(snap.passages)
    assert doc["raw_sha256"] == hashlib.sha256(PAGE.encode()).hexdigest()
    assert doc["text_sha256"] == snap.text_digests["operation/demo"]
    # The manifest is committed, so it must carry no article text.
    assert "Phantom apples" not in json.dumps(manifest)
    assert fintrac.check_against_manifest(snap, manifest) == fintrac.ManifestCheck(
        [], []
    )


def test_manifest_drift_is_refused_unless_allowed(tmp_path):
    snap = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(snap)
    manifest["documents"][0]["text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="changed"):
        fintrac.check_against_manifest(snap, manifest)
    check = fintrac.check_against_manifest(snap, manifest, allow_drift=True)
    assert check.drift == ["operation/demo"]


def _drifted(snap: fintrac.Snapshot) -> fintrac.Snapshot:
    return dataclasses.replace(
        snap,
        fetched_at="2026-12-03T09:30:00+00:00",
        text_digests=dict.fromkeys(snap.text_digests, "f" * 64),
    )


def test_drifted_fetch_leaves_the_cached_snapshot_intact(tmp_path):
    snap = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(snap)
    path = tmp_path / "snapshot.json"
    fintrac.write_snapshot(snap, path)
    before = path.read_bytes()

    staged = fintrac.stage_snapshot(_drifted(snap), path, manifest)

    assert not staged.accepted and staged.drift == ["operation/demo"]
    assert path.read_bytes() == before
    assert staged.path == tmp_path / "snapshot.drift-20261203T093000Z.json"
    assert fintrac.read_snapshot(staged.path).text_digests["operation/demo"] == "f" * 64
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [
        "snapshot.drift-20261203T093000Z.json",
        "snapshot.json",
    ]


def test_matching_fetch_replaces_the_cache(tmp_path):
    snap = _snapshot(tmp_path)
    path = tmp_path / "snapshot.json"
    path.write_text("stale")
    staged = fintrac.stage_snapshot(snap, path, fintrac.manifest_from(snap))
    assert staged.accepted and staged.path == path and staged.drift == []
    assert fintrac.read_snapshot(path).digests == snap.digests
    assert [p.name for p in tmp_path.glob("*.json")] == ["snapshot.json"]


def test_pin_or_first_build_accepts_any_fetch(tmp_path):
    snap = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(snap)
    path = tmp_path / "snapshot.json"
    assert fintrac.stage_snapshot(_drifted(snap), path, manifest, pin=True).accepted
    assert fintrac.stage_snapshot(_drifted(snap), tmp_path / "new.json", None).accepted


def test_version_mismatch_keeps_the_fetch_and_the_cache(tmp_path):
    snap = _snapshot(tmp_path)
    manifest = {**fintrac.manifest_from(snap), "extraction_version": "old"}
    path = tmp_path / "snapshot.json"
    path.write_text("pinned")
    with pytest.raises(ValueError, match="not comparable"):
        fintrac.stage_snapshot(snap, path, manifest)
    assert path.read_text() == "pinned"
    assert fintrac.drift_path(path, snap.fetched_at).exists()


def test_raw_fetch_saves_each_page_with_hash_and_time(tmp_path):
    snap = _snapshot(tmp_path)
    raw_dir = tmp_path / "raw" / snap.raw_fetch
    record = json.loads((raw_dir / fintrac.RAW_RECORD).read_text())
    assert (raw_dir / fintrac.RAW_INDEX).read_bytes() == INDEX
    [page] = record["pages"]
    stored = fintrac.raw_page_path(raw_dir, "operation/demo").read_bytes()
    assert stored == PAGE.encode()
    assert page["sha256"] == hashlib.sha256(stored).hexdigest()
    assert page["url"] == _publication().url and page["fetched_at"]
    assert not list((tmp_path / "raw").glob("*.partial"))


def test_extraction_runs_offline_from_raw_files(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path)

    def no_network(*args, **kwargs):
        raise AssertionError("snapshot_from_raw touched the network")

    monkeypatch.setattr(fintrac.urllib.request, "urlopen", no_network)
    raw_dir = tmp_path / "raw" / snap.raw_fetch
    again = fintrac.snapshot_from_raw(raw_dir)
    assert again.passages == snap.passages and again.digests == snap.digests
    assert again.fetched_at == snap.fetched_at and again.raw_fetch == raw_dir.name


def test_tampered_raw_file_is_refused(tmp_path):
    snap = _snapshot(tmp_path)
    raw_dir = tmp_path / "raw" / snap.raw_fetch
    fintrac.raw_page_path(raw_dir, "operation/demo").write_bytes(b"<html></html>")
    with pytest.raises(ValueError, match="SHA-256"):
        fintrac.snapshot_from_raw(raw_dir)


def test_a_new_fetch_never_touches_an_earlier_raw_fetch(tmp_path):
    first = _snapshot(tmp_path)
    first_dir = tmp_path / "raw" / first.raw_fetch
    before = {p: p.read_bytes() for p in first_dir.rglob("*") if p.is_file()}
    edited = PAGE.replace("three provinces", "four provinces")
    second = fintrac.build_snapshot(
        tmp_path / "raw",
        download=_pages(edited).__getitem__,
        delay_seconds=0,
        slugs={"operation/demo"},
    )
    assert second.raw_fetch != first.raw_fetch
    assert {p: p.read_bytes() for p in first_dir.rglob("*") if p.is_file()} == before
    assert second.digests != first.digests


# Manifest v2: the cases in decision 1 of the rework plan.


def _refetch(tmp_path, page: str) -> fintrac.Snapshot:
    return fintrac.build_snapshot(
        tmp_path / "raw",
        download=_pages(page).__getitem__,
        delay_seconds=0,
        slugs={"operation/demo"},
    )


def test_document_text_is_one_string_per_page():
    title, sections = fintrac.extract_sections(PAGE)
    text = fintrac.document_text(title, sections)
    assert text.startswith("Operational alert: Invented fraud\n\nReference number")
    assert "\n\n## Project Pomme\nProject Pomme is led by" in text
    assert "## Overview" not in text and "Footnote text" not in text


def test_raw_only_change_is_a_notice_not_drift(tmp_path):
    pinned = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(pinned)
    path = tmp_path / "snapshot.json"
    fintrac.write_snapshot(pinned, path)
    # Navigation and page details are dropped by extraction.
    template = PAGE.replace("Menu text", "New menu text").replace(
        "2030-01-03", "2030-02-01"
    )
    staged = fintrac.stage_snapshot(_refetch(tmp_path, template), path, manifest)
    assert staged.accepted and staged.drift == []
    assert staged.raw_changed == ["operation/demo"]


def test_text_change_blocks_even_with_the_same_raw_template(tmp_path):
    pinned = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(pinned)
    path = tmp_path / "snapshot.json"
    fintrac.write_snapshot(pinned, path)
    before = path.read_bytes()
    edited = PAGE.replace("three provinces", "four provinces")
    staged = fintrac.stage_snapshot(_refetch(tmp_path, edited), path, manifest)
    assert not staged.accepted and staged.drift == ["operation/demo"]
    assert staged.raw_changed == [] and path.read_bytes() == before


def test_extraction_version_change_refuses_to_compare(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(snap)
    monkeypatch.setattr(fintrac, "EXTRACTION_VERSION", "fintrac-extract-v2")
    again = fintrac.snapshot_from_raw(tmp_path / "raw" / snap.raw_fetch)
    # Same raw input, new extraction code: the hashes must not be compared.
    assert again.raw_digests == snap.raw_digests
    with pytest.raises(ValueError, match="--reextract"):
        fintrac.check_against_manifest(again, manifest, allow_drift=True)
    # After re-extracting, re-pinning records the new version.
    assert fintrac.manifest_from(again)["extraction_version"] == "fintrac-extract-v2"


def test_v1_manifest_and_pre_v2_snapshot_are_refused(tmp_path):
    snap = _snapshot(tmp_path)
    v1 = {
        k: v for k, v in fintrac.manifest_from(snap).items() if k != "manifest_version"
    }
    with pytest.raises(ValueError, match="re-pin"):
        fintrac.check_against_manifest(snap, v1)
    old = dataclasses.replace(
        snap, raw_digests={}, text_digests={}, extraction_version=None
    )
    with pytest.raises(ValueError, match="--reextract"):
        fintrac.check_against_manifest(old, fintrac.manifest_from(snap))
    with pytest.raises(ValueError, match="--reextract"):
        fintrac.manifest_from(old)


def test_added_or_missing_publications_are_drift(tmp_path):
    snap = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(snap)
    gone = {**manifest["documents"][0], "slug": "bulletins/gone"}
    with_extra = {**manifest, "documents": [*manifest["documents"], gone]}
    check = fintrac.check_against_manifest(snap, with_extra, allow_drift=True)
    assert check.drift == ["bulletins/gone"]
    without = {**manifest, "documents": []}
    check = fintrac.check_against_manifest(snap, without, allow_drift=True)
    assert check.drift == ["operation/demo"]


def _question_file(tmp_path, evidence, answers=("Example Credit Union",)):
    path = tmp_path / "q.json"
    rows = [
        {
            "id": "fintrac::t-1",
            "split": "test",
            "category": "single-doc",
            "type": "lookup",
            "question": "Who leads Project Pomme?",
            "answers": list(answers),
            "documents": sorted({d for d, _ in evidence}),
            "evidence": [{"document": d, "anchor": a} for d, a in evidence],
        },
        {
            "id": "fintrac::n-1",
            "split": "train",
            "category": "null",
            "type": "null",
            "question": "Who leads Project Prune?",
            "answers": [],
            "documents": [],
            "evidence": [],
        },
    ]
    path.write_text(json.dumps({"version": "t", "questions": rows}))
    return path


def test_questions_resolve_anchors_to_passages(tmp_path):
    snap = _snapshot(tmp_path)
    path = _question_file(
        tmp_path, [("operation/demo", "led by the  Example Credit Union")]
    )
    questions = fintrac.load_questions(path, snap.passages)
    answerable = questions[0]
    holder = next(p for p in snap.passages if "Example Credit Union" in p.text)
    assert answerable.supporting_ids == (holder.passage_id,)
    assert questions[1].supporting_ids == () and not questions[1].is_answerable
    assert [
        q.question_id for q in fintrac.load_questions(path, snap.passages, split="test")
    ] == ["fintrac::t-1"]
    assert len(fintrac.load_questions(path, snap.passages, include_null=False)) == 1


def test_unresolved_anchor_names_the_question(tmp_path):
    snap = _snapshot(tmp_path)
    path = _question_file(
        tmp_path, [("operation/demo", "text that is not on the page")]
    )
    with pytest.raises(ValueError, match="fintrac::t-1"):
        fintrac.load_questions(path, snap.passages)


def test_anchor_across_a_sentence_split_returns_both_passages():
    passages = [
        Passage("fintrac::d::000", "t", "First part ends here."),
        Passage("fintrac::d::001", "t", "Second part starts here."),
    ]
    assert fintrac.resolve_anchor("ends here. second part", passages) == [
        "fintrac::d::000",
        "fintrac::d::001",
    ]
    assert fintrac.resolve_anchor("absent", passages) == []
