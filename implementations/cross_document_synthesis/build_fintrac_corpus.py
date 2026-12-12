#!/usr/bin/env python3
"""Fetch FINTRAC strategic intelligence into the local cache and check the questions.

The pages are Crown copyright, reusable for non-commercial purposes with
attribution; commercial redistribution needs permission. The snapshot (article
text) is written to the local corpus cache only. ``fintrac/manifest.json``
(metadata, raw HTML and extracted-text hashes per page, no text) and
``fintrac/questions.json`` are the committed pieces.

Examples
--------
First build, or after FINTRAC publishes or edits a page, from the repository root::

    $ export PYTHONPATH=aieng-advanced-rag
    $ python implementations/cross_document_synthesis/build_fintrac_corpus.py --pin

Later builds verify the fetched text against the committed manifest::

    $ python implementations/cross_document_synthesis/build_fintrac_corpus.py

``--offline`` re-checks an existing snapshot without network access.

Each live fetch keeps the raw index and page HTML in ``raw/<UTC time>/`` beside
the snapshot. ``--reextract`` rebuilds the snapshot from the raw fetch it was
made from, without network access. Use it after changing the extraction code::

    $ python implementations/cross_document_synthesis/build_fintrac_corpus.py \
        --reextract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from aieng.advanced_rag.corpora import fintrac


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "fintrac" / "manifest.json"
QUESTIONS = HERE / "fintrac" / "questions.json"
ANNOTATIONS = HERE / "fintrac" / "questions-annotations.json"
AML_QUESTIONS = HERE / "fintrac" / "questions-aml.json"
#: Question files: the original set first (commit aeb1fd3, GitHub user ajwhiteway;
#: decision 14), then ours, the primary eval (decision 17).
QUESTION_FILES = (QUESTIONS, AML_QUESTIONS)
AML_PREFIX = "fintrac::aml-"


def _report_raw_only(slugs: list[str]) -> None:
    if slugs:
        print(f"Notice: raw HTML changed but the extracted text did not (template or page details): {', '.join(slugs)}")


def _extract(args: argparse.Namespace, path: Path) -> fintrac.Snapshot | None:
    """Fetch live into a new raw directory, or re-extract a saved one offline."""
    if args.reextract is None:
        snapshot = fintrac.build_snapshot(fintrac.raw_root(path), delay_seconds=args.delay)
        print(f"Saved raw HTML to {fintrac.raw_root(path) / str(snapshot.raw_fetch)}", flush=True)
        return snapshot
    if args.reextract:
        raw_dir = Path(args.reextract)
    else:
        current = fintrac.read_raw_fetch(path)
        if current is None:
            print(f"{path} predates saved raw HTML; run a live fetch first.", file=sys.stderr)
            return None
        raw_dir = fintrac.raw_root(path) / current
    print(f"Re-extracting {raw_dir} offline.", flush=True)
    return fintrac.snapshot_from_raw(raw_dir)


def main() -> int:
    """Build or re-check the snapshot, optionally re-pin, and resolve questions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pin", action="store_true", help="Write fintrac/manifest.json from this snapshot")
    parser.add_argument("--offline", action="store_true", help="Re-check the cached snapshot without fetching")
    parser.add_argument(
        "--reextract",
        nargs="?",
        const="",
        metavar="RAW_DIR",
        help="Re-extract offline from saved raw HTML (default: the raw fetch the cached snapshot came from)",
    )
    parser.add_argument("--allow-drift", action="store_true", help="Report, rather than refuse, changed pages")
    parser.add_argument("--snapshot", type=Path, help="Snapshot path (default: the shared corpus cache)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between page requests")
    args = parser.parse_args()

    path = args.snapshot or fintrac.snapshot_path()
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    if args.offline:
        snapshot = fintrac.read_snapshot(path)
        if manifest is not None and not args.pin:
            check = fintrac.check_against_manifest(snapshot, manifest, allow_drift=args.allow_drift)
            _report_raw_only(check.raw_changed)
            print(
                "Matches the pinned manifest."
                if not check.drift
                else f"Changed since pinning: {', '.join(check.drift)}"
            )
    else:
        snapshot = _extract(args, path)
        if snapshot is None:
            return 1
        staged = fintrac.stage_snapshot(snapshot, path, manifest, pin=args.pin)
        _report_raw_only(staged.raw_changed)
        if staged.accepted:
            print(f"Wrote {len(snapshot.passages)} passages from {len(snapshot.publications)} publications to {path}")
            if manifest is not None and not args.pin:
                print("Matches the pinned manifest.")
        else:
            print(
                f"Changed since pinning: {', '.join(staged.drift)}. The cached snapshot at {path} is unchanged; "
                f"this fetch was kept at {staged.path}. Re-check the affected questions, then re-pin with --pin.",
                file=sys.stderr,
            )
            if not args.allow_drift:
                return 1
            print("--allow-drift: checking the questions against the new fetch.")

    if args.pin:
        MANIFEST.write_text(json.dumps(fintrac.manifest_from(snapshot), ensure_ascii=False, indent=1) + "\n")
        print(f"Pinned {MANIFEST.relative_to(HERE.parents[1])}; commit it with any question changes.")
    elif manifest is None:
        print("No manifest yet: rerun with --pin to create fintrac/manifest.json.")

    return _check_questions(snapshot)


def known_publications(snapshot: fintrac.Snapshot) -> set[str]:
    """Return the publication slugs of a snapshot."""
    return {p.slug for p in snapshot.publications}


def null_split_problems(path: Path, test_publications: list[str], known: set[str]) -> list[str]:
    """Check the split of our null questions (C6).

    A null has no evidence, so its split follows ``near_documents``, the
    publications it resembles, under the held-out rule; a null with none is
    split by hash: test when the sha256 of its id is 0 mod 3.
    """
    problems = []
    for row in json.loads(path.read_text(encoding="utf-8"))["questions"]:
        if row["answers"]:
            continue
        near = row.get("near_documents")
        if near is None:
            problems.append(f"{row['id']}: a null in {path.name} records near_documents (may be empty)")
            continue
        if unknown := sorted(set(near) - known):
            problems.append(f"{row['id']}: near_documents not in the index: {', '.join(unknown)}")
            continue
        if near:
            want = fintrac.split_for(near, test_publications)
        else:
            want = "test" if int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % 3 == 0 else "train"
        if row["split"] != want:
            problems.append(f"{row['id']}: split {row['split']!r} but the null split rule gives {want!r}")
    return problems


def _check_questions(snapshot: fintrac.Snapshot) -> int:
    """Resolve every question file, then check publications, splits, gold and answers.

    Decision 14: questions.json is the original set (commit aeb1fd3, GitHub user
    ajwhiteway) and questions-aml.json is ours. Both
    get the same checks, ids must be unique across them, our ids start with
    ``fintrac::aml-``, and the split rule uses the test publications recorded in
    questions.json.
    """
    files = [path for path in QUESTION_FILES if path.exists()]
    annotations = fintrac.read_annotations(ANNOTATIONS)
    questions = fintrac.load_question_files(files, snapshot, annotations=annotations)
    print(f"Annotations applied: {len(annotations)} question(s) from {ANNOTATIONS.name}")
    problems: list[str] = []
    for path in files:
        ids = set(fintrac.question_ids(path))
        mine = [q for q in questions if q.question_id in ids]
        counts = Counter((q.split, q.category) for q in mine)
        shapes = Counter(q.structure for q in mine)
        print(f"{path.name}: {len(mine)} questions:", ", ".join(f"{s}/{c}={n}" for (s, c), n in sorted(counts.items())))
        print("  Evidence structure:", ", ".join(f"{s}={shapes[s]}" for s in fintrac.STRUCTURES))
        if path != QUESTIONS:
            problems += [
                f"{qid}: ids in {path.name} start with {AML_PREFIX}" for qid in ids if not qid.startswith(AML_PREFIX)
            ]
            problems += null_split_problems(path, fintrac.test_publications(QUESTIONS), known_publications(snapshot))
        problems += fintrac.audit_answers(path, snapshot, annotations=fintrac.annotations_in(annotations, path))
    known = known_publications(snapshot)
    unknown = sorted({d for q in questions for d in q.documents} - known)
    if unknown:
        print(f"Questions cite publications no longer in the index: {', '.join(unknown)}", file=sys.stderr)
        return 1
    multi = [
        q.question_id
        for q in questions
        if q.category in ("cross-doc", "aggregation") and len(set(q.documents)) > 1 and len(q.supporting_ids) < 2
    ]
    if multi:
        print(f"Multi-publication questions resolving to one passage: {', '.join(multi)}", file=sys.stderr)
        return 1
    problems += fintrac.split_problems(questions, fintrac.test_publications(QUESTIONS))
    if problems:
        print("Question checks failed:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(
        "Question checks passed: splits follow the held-out rule; every span and item answer is backed by its evidence."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
