"""FINTRAC page extraction, chunking, manifest drift, and anchor resolution.

Fixtures imitate the Web Experience Toolkit markup the live pages use, with
invented text, so the tests need no network and carry no publication content.
"""

import dataclasses
import hashlib
import json

import pytest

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
    assert "passages" not in doc and "parser_version" not in manifest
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
    monkeypatch.setattr(fintrac, "EXTRACTION_VERSION", "fintrac-extract-next")
    again = fintrac.snapshot_from_raw(tmp_path / "raw" / snap.raw_fetch)
    # Same raw input, new extraction code: the hashes must not be compared.
    assert again.raw_digests == snap.raw_digests
    with pytest.raises(ValueError, match="--reextract"):
        fintrac.check_against_manifest(again, manifest, allow_drift=True)
    # After re-extracting, re-pinning records the new version.
    assert fintrac.manifest_from(again)["extraction_version"] == "fintrac-extract-next"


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


# B1: chunking is a dial applied to layer 2 text.


def test_layout_records_where_every_line_sits_in_the_text():
    title, sections = fintrac.extract_sections(PAGE)
    document = fintrac.layout_document(title, sections)
    assert document.text == fintrac.document_text(title, sections)
    for section, laid_out in zip(sections, document.sections):
        assert [document.text[s:e] for s, e in laid_out.lines] == list(section.lines)


def test_every_passage_maps_to_its_span_in_the_text(tmp_path):
    snap = _snapshot(tmp_path)
    for config in (
        fintrac.ChunkConfig(),
        fintrac.ChunkConfig(30),
        fintrac.ChunkConfig(80, 40),
    ):
        chunked = fintrac.rechunk(snap, config)
        text = chunked.documents["operation/demo"].text
        for p in chunked.passages:
            start, end = chunked.spans[p.passage_id]
            # Chunker v2: a passage is exactly its span of layer 2 text.
            assert p.text == text[start:end]


def test_two_chunk_configs_from_the_same_raw_html(tmp_path):
    snap = _snapshot(tmp_path)
    small = fintrac.rechunk(snap, fintrac.ChunkConfig(110))
    overlapping = fintrac.rechunk(snap, fintrac.ChunkConfig(110, 60))
    for chunked in (small, overlapping):
        assert chunked.documents == snap.documents
        assert chunked.text_digests == snap.text_digests
        assert chunked.raw_fetch == snap.raw_fetch
    assert len(small.passages) > len(snap.passages)
    assert len(overlapping.passages) > len(small.passages)
    assert len({fintrac.corpus_digest(c) for c in (snap, small, overlapping)}) == 3
    assert all(len(p.text) <= 110 for p in small.passages + overlapping.passages)


def _boundaries(snap):
    """Consecutive passage pairs inside one section, as document spans."""
    ps = snap.passages
    return [
        (snap.spans[a.passage_id], snap.spans[b.passage_id])
        for a, b in zip(ps, ps[1:])
        if a.title == b.title
    ]


def test_overlap_is_characters_aligned_to_words_at_every_boundary(tmp_path):
    snap = fintrac.rechunk(_snapshot(tmp_path), fintrac.ChunkConfig(110, 30))
    text = snap.documents["operation/demo"].text
    boundaries = _boundaries(snap)
    assert boundaries
    for (a_start, a_end), (b_start, _) in boundaries:
        repeated = a_end - b_start
        assert 0 < repeated <= 30  # every boundary repeats something
        assert a_start < b_start and text[b_start - 1].isspace()  # whole word
    assert all(len(p.text) <= 110 for p in snap.passages)


def test_tail_moves_a_cut_word_forward():
    text = "alpha beta gamma delta"
    assert fintrac._tail(text, [(0, len(text))], 9) == [(17, 22)]  # "delta"
    assert fintrac._tail(text, [(0, len(text))], 11) == [(11, 22)]  # "gamma delta"
    assert fintrac._tail(text, [(0, 5), (6, 10)], 10) == [(0, 5), (6, 10)]
    assert fintrac._tail("supercalifragilistic", [(0, 20)], 5) == []
    assert fintrac._tail(text, [(0, len(text))], 0) == []


def test_overlap_still_covers_every_line(tmp_path):
    snap = fintrac.rechunk(_snapshot(tmp_path), fintrac.ChunkConfig(110, 60))
    covered = sorted(snap.spans.values())
    for section in snap.documents["operation/demo"].sections:
        for start, end in section.lines:
            assert any(s <= start and end <= e for s, e in covered)


def test_changing_chunk_size_leaves_layers_1_and_2_unchanged(tmp_path):
    snap = _snapshot(tmp_path)
    manifest = fintrac.manifest_from(snap)
    for config in (fintrac.ChunkConfig(80), fintrac.ChunkConfig(200, 50)):
        chunked = fintrac.rechunk(snap, config)
        assert chunked.passages != snap.passages
        assert chunked.extraction_version == fintrac.EXTRACTION_VERSION
        assert chunked.text_digests == snap.text_digests
        assert chunked.raw_digests == snap.raw_digests
        # The committed manifest is the same for every config, and verifies it.
        assert fintrac.manifest_from(chunked) == manifest
        assert fintrac.check_against_manifest(chunked, manifest).drift == []


def test_chunk_labels_name_algorithm_and_config():
    config = fintrac.ChunkConfig(500, 100)
    assert config.key == f"{fintrac.CHUNKER_VERSION}/c500-o100"
    assert fintrac.CHUNKER_VERSION != fintrac.EXTRACTION_VERSION


def test_chunk_config_rejects_impossible_values():
    with pytest.raises(ValueError):
        fintrac.ChunkConfig(0)
    with pytest.raises(ValueError):
        fintrac.ChunkConfig(100, 100)
    assert fintrac.ChunkConfig(800, 100).label == "c800-o100"


def test_snapshot_file_stores_text_and_reads_any_config(tmp_path):
    snap = _snapshot(tmp_path)
    path = tmp_path / "snapshot.json"
    fintrac.write_snapshot(snap, path)
    payload = json.loads(path.read_text())
    assert "passages" not in payload and payload["documents"]
    again = fintrac.read_snapshot(path, fintrac.ChunkConfig(80))
    assert again.passages == fintrac.rechunk(snap, fintrac.ChunkConfig(80)).passages
    assert again.chunks == fintrac.ChunkConfig(80)


def test_old_snapshot_layout_asks_for_reextract(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({"parser_version": "fintrac-html-v1", "raw_fetch": "x"}))
    with pytest.raises(ValueError, match="--reextract"):
        fintrac.read_snapshot(path)
    assert fintrac.read_raw_fetch(path) == "x"


# B3 and B4: short passages are folded or rebalanced; table rows stay whole.


def _doc(*sections):
    return fintrac.layout_document(
        "Page", [fintrac.Section(h, tuple(ls)) for h, ls in sections]
    )


def test_table_rows_become_one_line_each():
    page = """<html><body><main><h1>T</h1><h2>Indicators</h2>
    <table><caption>Indicator types</caption>
    <tr><th>Type</th><th>Indicator</th></tr>
    <tr><td>T</td><td><p>Structuring deposits.</p><p>Second paragraph.</p></td></tr>
    <tr><td>B</td><td>Avoids questions.</td></tr></table>
    <p>After the table.</p></main></body></html>"""
    _, [section] = fintrac.extract_sections(page)
    assert section.lines == (
        "Indicator types",
        "Type | Indicator",
        "T | Structuring deposits. Second paragraph.",
        "B | Avoids questions.",
        "After the table.",
    )


def test_a_short_header_section_folds_into_the_next_section():
    header = ("Reference number: DEMO-2030-OA001 January 2030",)
    body = tuple(f"Content sentence number {i} about the scheme." for i in range(12))
    document = _doc(("Overview", header), ("Background", body))
    chunked = fintrac.chunk_document(_publication(), document)
    [(first, span)] = chunked
    assert first.text.startswith(header[0] + "\n\n## Background\nContent sentence")
    assert first.title.endswith(" - Background")
    assert first.text == document.text[span[0] : span[1]]


def test_a_short_last_section_folds_into_the_previous_one():
    body = tuple(f"Content sentence number {i} about the scheme." for i in range(12))
    document = _doc(("Background", body), ("Reporting", ("Report it.",)))
    [(only, _)] = fintrac.chunk_document(_publication(), document)
    assert only.text.endswith("## Reporting\nReport it.")
    assert only.title.endswith(" - Background")


def test_a_short_tail_takes_lines_from_the_passage_before():
    lines = ("a" * 200, "b" * 90, "c" * 60)
    document = _doc(("Body", lines))
    chunked = fintrac.chunk_document(_publication(), document, fintrac.ChunkConfig(300))
    # Plain packing would give [200 + 90] and a 60-character tail.
    assert [len(p.text) for p, _ in chunked] == [200, 151]


def test_a_short_group_is_filled_with_leading_sentences():
    long_line = " ".join(f"Sentence {i} is about the scheme." for i in range(30))
    document = _doc(("Body", ("Short opening line.", long_line)))
    chunked = fintrac.chunk_document(_publication(), document, fintrac.ChunkConfig(300))
    first = chunked[0][0].text
    # Greedy line packing would leave "Short opening line." alone.
    assert first.startswith("Short opening line.\nSentence 0 is about")
    assert first.endswith(".") and 100 <= len(first) <= 300
    assert all(p.text == document.text[s:e] for p, (s, e) in chunked)


def test_no_short_passages_in_the_fixture_page(tmp_path):
    snap = _snapshot(tmp_path)
    for config in (fintrac.DEFAULT_CHUNKS, fintrac.ChunkConfig(300)):
        chunked = fintrac.rechunk(snap, config)
        minimum = min(fintrac.MIN_PASSAGE_CHARS, config.max_chars // 3)
        assert all(len(p.text) >= minimum for p in chunked.passages)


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
        tmp_path, [("operation/demo", "led by the  Example Credit Union")]
    )
    questions = fintrac.load_questions(path, snap)
    answerable = questions[0]
    holder = next(p for p in snap.passages if "Example Credit Union" in p.text)
    assert answerable.supporting_ids == (holder.passage_id,)
    [(slug, start, end)] = answerable.evidence_spans
    text = snap.documents[slug].text
    assert text[start:end] == "led by the Example Credit Union"
    assert questions[1].supporting_ids == () and not questions[1].is_answerable
    assert questions[1].evidence_spans == ()
    assert [
        q.question_id for q in fintrac.load_questions(path, snap, split="test")
    ] == ["fintrac::t-1"]
    assert len(fintrac.load_questions(path, snap, include_null=False)) == 1


def test_unresolved_anchor_names_the_question(tmp_path):
    snap = _snapshot(tmp_path)
    path = _question_file(
        tmp_path, [("operation/demo", "text that is not on the page")]
    )
    with pytest.raises(ValueError, match="fintrac::t-1"):
        fintrac.load_questions(path, snap)
    missing_doc = _question_file(tmp_path, [("bulletins/absent", "anything")])
    with pytest.raises(ValueError, match="bulletins/absent"):
        fintrac.load_questions(missing_doc, snap)


# B5: gold is a character span in layer 2, mapped to whichever chunks overlap it.


def test_normalize_with_offsets_matches_normalize():
    tricky = "  Le \u201cﬁnancement\u201d\u00a0\u2013 TD’s\n\nRÉSEAU  "
    for text in (tricky, fintrac.document_text(*fintrac.extract_sections(PAGE))):
        folded, where = fintrac.normalize_with_offsets(text)
        assert folded == fintrac.normalize(text)
        assert len(where) == len(folded) and where == sorted(where)


def test_find_anchor_maps_a_normalized_match_back_to_the_text():
    document = fintrac.layout_document(
        "T",
        [
            fintrac.Section(
                "Overview", ("The \u201cTD\u2019s\u201d  role", "ends here.")
            )
        ],
    )
    span = fintrac.find_anchor('"td\'s" role ends', document)
    assert span is not None
    start, end = span
    assert document.text[start:end] == "\u201cTD\u2019s\u201d  role\nends"
    assert fintrac.find_anchor("not there", document) is None


def test_gold_follows_the_chunk_config_including_a_straddling_anchor(tmp_path):
    snap = _snapshot(tmp_path)
    # The anchor runs from the end of one line into the next, so it crosses
    # a chunk boundary whenever the two lines land in different passages.
    anchor = "supported by FINTRAC. Launched in 2029"
    path = _question_file(tmp_path, [("operation/demo", anchor)])

    def gold(config):
        chunked = fintrac.rechunk(snap, config)
        [question, _] = fintrac.load_questions(path, chunked)
        return chunked, question

    whole, q_whole = gold(fintrac.DEFAULT_CHUNKS)
    split, q_split = gold(fintrac.ChunkConfig(80))
    # Same evidence span under both configs: gold does not depend on chunking.
    assert q_whole.evidence_spans == q_split.evidence_spans
    assert len(q_whole.supporting_ids) == 1
    assert len(q_split.supporting_ids) == 2
    texts = [p.text for p in split.passages if p.passage_id in q_split.supporting_ids]
    assert texts[0].endswith("supported by FINTRAC.")
    assert texts[1].startswith("Launched in 2029")


def test_overlapping_chunks_both_hold_an_anchor_in_the_repeat(tmp_path):
    snap = fintrac.rechunk(_snapshot(tmp_path), fintrac.ChunkConfig(110, 60))
    path = _question_file(tmp_path, [("operation/demo", "Pear structuring")])
    [question, _] = fintrac.load_questions(path, snap)
    holders = [p.passage_id for p in snap.passages if "Pear structuring" in p.text]
    assert len(holders) == 2 and question.supporting_ids == tuple(holders)


# Main (Aaron): list answers scored per item, and the answer audit.


def test_item_recall_ignores_case_punctuation_and_hashtags():
    items = ["LEGION", "high-risk exchange", "Hong Kong"]
    assert fintrac.item_recall("#ProjectLEGION; high risk exchanges", items) == 2 / 3
    assert fintrac.item_recall("", items) == 0.0


def test_item_recall_accepts_aliases_and_falls_back_to_answers():
    items = [["Canada Revenue Agency", "CRA"], ["Anti-Fraud Centre", "CAFC"]]
    assert fintrac.item_recall("The CAFC and the CRA.", items) == 1.0
    assert fintrac.item_recall("The CRA.", items) == 0.5
    # M4: no items means the accepted answers form one item, so a wrong answer
    # scores 0 instead of 1 (decision 10).
    answers = ["Bank of Montreal", "BMO"]
    assert fintrac.item_recall("It is led by BMO.", [], answers) == 1.0
    assert fintrac.item_recall("TD Bank leads it.", [], answers) == 0.0
    assert fintrac.item_recall("I don't know.", [], answers) == 0.0
    with pytest.raises(ValueError, match="items or accepted answers"):
        fintrac.item_recall("anything", [])


@pytest.mark.parametrize(
    ("answer", "name"),
    [
        ("cash deposits and wire transfers", "e-transfer"),  # wir|e-transfer|s
        ("deposits of $1,000 to $10,000", "100"),
        ("a strategic plan", "GIC"),
        ("massive purchases", "mass"),
        ("identity theft", "EFT"),
        ("filed in 2024", "24"),
        ("holding companies", "holding compan"),  # a name is whole words
    ],
)
def test_item_names_do_not_match_inside_other_words(answer, name):
    assert fintrac.item_recall(answer, [name]) == 0.0


@pytest.mark.parametrize(
    ("answer", "name"),
    [
        ("include #ProjectLEGION", "LEGION"),  # a word starts at a case change
        ("#SGA2024", "SGA2024"),
        ("money mules", "money mule"),  # plural endings
        ("e-transfers to strangers", "e-transfer"),
        ("ATMs near hotels", "ATM"),
        ("whitelabel ATMs", "white-label"),  # spacing and hyphens still ignored
        ("$100–$999", "100-999"),
        ("CAN$10,000 or more", "10,000"),
        ("Türkiye and the UAE", "Türkiye"),
    ],
)
def test_item_names_match_whole_words_with_any_spacing(answer, name):
    assert fintrac.item_recall(answer, [name]) == 1.0
    assert fintrac.item_precision(answer, [name]) > 0.0


def _audit_file(tmp_path, rows):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps({"version": "t", "questions": rows}))
    return path


def _row(qid, check, answers, anchor, items=None):
    row = {
        "id": qid,
        "split": "test",
        "category": "single-doc",
        "type": "lookup",
        "question": "?",
        "answers": answers,
        "documents": ["operation/demo"],
        "evidence": [{"document": "operation/demo", "anchor": anchor}],
        "answer_check": check,
    }
    if items:
        row["items"] = items
    return row


def test_audit_accepts_supported_answers(tmp_path):
    rows = [
        _row("s", "span", ["Example Credit Union"], "Project Pomme is led"),
        _row(
            "i", "items", ["#orchard and fraud"], "keyword", items=["orchard", "fraud"]
        ),
        _row(
            "t", "title", ["the demo alert"], "Phantom apples", items=["invented fraud"]
        ),
        _row("d", "derived", ["no"], "Phantom apples"),
    ]
    assert fintrac.audit_answers(_audit_file(tmp_path, rows), _snapshot(tmp_path)) == []


def test_audit_reports_unsupported_answers(tmp_path):
    rows = [
        _row("s", "span", ["Another Bank"], "Project Pomme is led"),
        _row("i", "items", ["x"], "keyword", items=["orchard", "plums"]),
        _row("t", "title", ["x"], "Phantom apples", items=["sanctions"]),
    ]
    problems = fintrac.audit_answers(_audit_file(tmp_path, rows), _snapshot(tmp_path))
    assert [p.split(":")[0] for p in problems] == ["s", "i", "t"]
    assert "'plums'" in problems[1]


def test_loader_reads_items_as_alias_tuples(tmp_path):
    rows = [_row("i", "items", ["x"], "keyword", items=["orchard", ["fraud", "scam"]])]
    [question] = fintrac.load_questions(
        _audit_file(tmp_path, rows), _snapshot(tmp_path)
    )
    assert question.items == (("orchard",), ("fraud", "scam"))


def test_audit_is_the_same_under_every_chunk_config(tmp_path):
    rows = [
        _row("s", "span", ["Example Credit Union"], "Project Pomme is led"),
        _row("i", "items", ["x"], "keyword", items=["orchard", ["fraud", "scam"]]),
        _row("bad", "span", ["Another Bank"], "Project Pomme is led"),
    ]
    path = _audit_file(tmp_path, rows)
    snap = _snapshot(tmp_path)
    results = {
        config.label: fintrac.audit_answers(path, fintrac.rechunk(snap, config))
        for config in (
            fintrac.ChunkConfig(80),
            fintrac.DEFAULT_CHUNKS,
            fintrac.ChunkConfig(300, 50),
        )
    }
    assert len({tuple(r) for r in results.values()}) == 1
    assert [p.split(":")[0] for p in results["c1500-o0"]] == ["bad"]


def test_audit_window_is_measured_in_characters_around_the_span(tmp_path):
    # "Phantom apples" sits far below the Project Pomme anchor on the page.
    rows = [_row("far", "span", ["Phantom apples"], "Project Pomme is led")]
    path = _audit_file(tmp_path, rows)
    snap = _snapshot(tmp_path)
    assert fintrac.audit_answers(path, snap, window=20) == [
        "far: no accepted answer near its evidence"
    ]
    assert fintrac.audit_answers(path, snap, window=5000) == []


# M5: item precision penalizes answers that list extra candidates.


@pytest.mark.parametrize(
    ("answer", "items", "answers", "precision"),
    [
        ("BMO", [], ["Bank of Montreal", "BMO"], 1.0),
        ("It is led by the Bank of Montreal.", [], ["Bank of Montreal", "BMO"], 1.0),
        ("BMO and TD", [], ["Bank of Montreal", "BMO"], 0.5),
        ("Blood and Honour and Combat 18", ["Blood and Honour", "Combat 18"], [], 1.0),
        (
            "Bishnoi Gang, Bambiha Gang, and the Hells Angels",
            ["Bishnoi Gang", "Bambiha Gang"],
            [],
            2 / 3,
        ),
        (
            "#ProjectLEGION; high risk exchanges",
            ["LEGION", "high-risk exchange", "Hong Kong"],
            [],
            1.0,
        ),
        ("TD Bank leads it.", [], ["Bank of Montreal", "BMO"], 0.0),
        ("", [], ["BMO"], 0.0),
    ],
)
def test_item_precision(answer, items, answers, precision):
    assert fintrac.item_precision(answer, items, answers) == pytest.approx(precision)


def test_an_item_named_twice_is_one_claim():
    # "TD" and its full name are one correct claim, so naming both does not
    # dilute a wrong claim: 2 distinct correct items, 1 wrong (RBC).
    items = [
        ["TD", "Toronto-Dominion Bank"],
        ["CIBC", "Canadian Imperial Bank of Commerce"],
    ]
    answer = "TD, Toronto-Dominion Bank, CIBC and RBC"
    assert fintrac.item_recall(answer, items) == 1.0
    assert fintrac.item_precision(answer, items) == pytest.approx(2 / 3)
    assert fintrac.item_precision("TD (Toronto-Dominion Bank) and CIBC", items) == 1.0


def test_item_scores_combine_recall_and_precision():
    scores = fintrac.item_scores("BMO and TD", [], ["Bank of Montreal", "BMO"])
    assert scores == {
        "item_recall": 1.0,
        "item_precision": 0.5,
        "item_f1": pytest.approx(2 / 3),
        "item_complete": 1.0,
    }


# C0: question structure from evidence spans (decision 13).


def _structure(tmp_path, evidence, config=None):
    snap = _snapshot(tmp_path)
    if config:
        snap = fintrac.rechunk(snap, config)
    path = tmp_path / "s.json"
    row = {
        "id": "s",
        "split": "test",
        "category": "single-doc",
        "type": "lookup",
        "question": "?",
        "answers": ["x"],
        "documents": sorted({d for d, _ in evidence}),
        "evidence": [{"document": d, "anchor": a} for d, a in evidence],
    }
    path.write_text(json.dumps({"version": "t", "questions": [row]}))
    return fintrac.load_questions(path, snap)[0].structure


def test_one_span_is_single_hop(tmp_path):
    assert _structure(tmp_path, [("operation/demo", "Phantom apples")]) == "single-hop"


def test_spans_in_different_sections_are_in_document_multi_hop(tmp_path):
    evidence = [
        ("operation/demo", "led by the Example Credit Union"),
        ("operation/demo", "Phantom apples"),
    ]
    assert _structure(tmp_path, evidence) == "in-doc multi-hop"


def test_spans_one_passage_holds_in_one_section_are_single_hop(tmp_path):
    evidence = [
        ("operation/demo", "Phantom apples"),
        ("operation/demo", "Pear structuring"),
    ]
    assert _structure(tmp_path, evidence) == "single-hop"


def test_structure_ignores_the_loaded_chunk_config(tmp_path):
    evidence = [
        ("operation/demo", "Phantom apples"),
        ("operation/demo", "Pear structuring"),
    ]
    # At c80 the two anchors sit in different passages, but the label is
    # computed under the default config, so it does not move with the config.
    assert _structure(tmp_path, evidence, fintrac.ChunkConfig(80)) == "single-hop"


def test_evidence_structure_cross_document_and_null():
    snap = fintrac.Snapshot("2030-01-01T00:00:00+00:00", [], [])
    assert fintrac.evidence_structure([], snap, {}) == "null"
    spans = [("a", 0, 5), ("b", 0, 5)]
    assert fintrac.evidence_structure(spans, snap, {}) == "cross-doc multi-hop"


# C11: the annotation overlay changes scoring without editing the question file.


def _overlay(tmp_path, annotations):
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps({"version": "t", "annotations": annotations}))
    return fintrac.read_annotations(path)


def test_overlay_adds_aliases_to_the_matching_item(tmp_path):
    rows = [
        _row("i", "items", ["x"], "keyword", items=["Anti-Fraud Centre", "orchard"])
    ]
    path = _audit_file(tmp_path, rows)
    before = path.read_text()
    notes = _overlay(
        tmp_path,
        {"i": {"item_aliases": {"anti fraud centre": ["CAFC"]}, "reviewer": "Z"}},
    )
    [plain] = fintrac.load_questions(path, _snapshot(tmp_path))
    [overlaid] = fintrac.load_questions(path, _snapshot(tmp_path), annotations=notes)
    assert overlaid.items == (("Anti-Fraud Centre", "CAFC"), ("orchard",))
    assert overlaid.annotation == notes["i"] and plain.annotation == {}
    assert fintrac.item_recall("the CAFC and orchard", plain.items) == 0.5
    assert fintrac.item_recall("the CAFC and orchard", overlaid.items) == 1.0
    assert path.read_text() == before  # the question file is untouched


def test_overlay_aliases_for_a_question_without_items_extend_its_answers(tmp_path):
    rows = [_row("s", "span", ["Example Credit Union"], "Project Pomme is led")]
    path = _audit_file(tmp_path, rows)
    notes = _overlay(
        tmp_path, {"s": {"item_aliases": {"Example Credit Union": ["ECU"]}}}
    )
    [q] = fintrac.load_questions(path, _snapshot(tmp_path), annotations=notes)
    assert q.items == (("Example Credit Union", "ECU"),)
    assert q.answers == ("Example Credit Union",)  # exact match and F1 unchanged


def test_stale_or_mistyped_overlay_entries_are_errors(tmp_path):
    path = _audit_file(
        tmp_path, [_row("i", "items", ["x"], "keyword", items=["orchard"])]
    )
    snap = _snapshot(tmp_path)
    stale = _overlay(tmp_path, {"i": {"item_aliases": {"plums": ["prunes"]}}})
    with pytest.raises(ValueError, match="matches no item"):
        fintrac.load_questions(path, snap, annotations=stale)
    with pytest.raises(ValueError, match="not in"):
        fintrac.load_questions(
            path, snap, annotations=_overlay(tmp_path, {"nope": {"binary": True}})
        )
    with pytest.raises(ValueError, match="unknown annotation keys"):
        _overlay(tmp_path, {"i": {"binnary": True}})


def test_missing_overlay_file_means_no_annotations(tmp_path):
    assert fintrac.read_annotations(tmp_path / "absent.json") == {}
    assert fintrac.read_annotations(None) == {}


def test_audit_uses_overlay_aliases(tmp_path):
    # An item the evidence names only by an alias passes once the overlay adds it.
    rows = [_row("i", "items", ["x"], "keyword", items=["orchard", "Pome"])]
    path = _audit_file(tmp_path, rows)
    snap = _snapshot(tmp_path)
    assert fintrac.audit_answers(path, snap) == ["i: item 'Pome' not in its evidence"]
    notes = _overlay(tmp_path, {"i": {"item_aliases": {"Pome": ["Pomme"]}}})
    assert fintrac.audit_answers(path, snap, annotations=notes) == []


# C10: several question files, one split rule.


def _qfile(tmp_path, name, rows, split=None):
    path = tmp_path / name
    payload = {"version": "t", "questions": rows}
    if split is not None:
        payload["split"] = {"test_publications": split}
    path.write_text(json.dumps(payload))
    return path


def test_question_files_load_together_with_unique_ids(tmp_path):
    snap = _snapshot(tmp_path)
    a = _qfile(
        tmp_path,
        "a.json",
        [
            _row(
                "fintrac::a-1", "span", ["Example Credit Union"], "Project Pomme is led"
            )
        ],
    )
    b = _qfile(
        tmp_path,
        "b.json",
        [
            _row(
                "fintrac::h-01",
                "span",
                ["Example Credit Union"],
                "Project Pomme is led",
            )
        ],
    )
    notes = _overlay(tmp_path, {"fintrac::h-01": {"binary": True}})
    loaded = fintrac.load_question_files([a, b], snap, annotations=notes)
    assert [q.question_id for q in loaded] == ["fintrac::a-1", "fintrac::h-01"]
    assert loaded[1].annotation == {"binary": True} and loaded[0].annotation == {}
    dup = _qfile(
        tmp_path,
        "c.json",
        [_row("fintrac::a-1", "span", ["x"], "Project Pomme is led")],
    )
    with pytest.raises(ValueError, match="in both"):
        fintrac.load_question_files([a, dup], snap)
    with pytest.raises(ValueError, match="in no question file"):
        fintrac.check_annotation_ids({"fintrac::zz": {}}, [a, b])


def test_split_rule_and_split_problems(tmp_path):
    assert fintrac.split_for({"t1"}, {"t1", "t2"}) == "test"
    assert fintrac.split_for({"x"}, {"t1"}) == "train"
    assert fintrac.split_for({"x", "t1"}, {"t1"}) == "cross-split"
    snap = _snapshot(tmp_path)
    rows = [
        _row("fintrac::h-01", "span", ["Example Credit Union"], "Project Pomme is led")
    ]  # split "test"
    path = _qfile(tmp_path, "h.json", rows, split=["operation/demo"])
    questions = fintrac.load_question_files([path], snap)
    assert fintrac.test_publications(path) == ["operation/demo"]
    assert fintrac.split_problems(questions, ["operation/demo"]) == []
    problems = fintrac.split_problems(questions, ["bulletins/other"])
    assert problems == ["fintrac::h-01: split 'test' but its evidence gives 'train'"]
