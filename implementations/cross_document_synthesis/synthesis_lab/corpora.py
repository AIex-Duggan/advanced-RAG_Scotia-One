"""Corpus-neutral benchmark annotations; methods receive only passages and text."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aieng.advanced_rag.corpora.musique import (
    MUSIQUE_CORPUS,
    MUSIQUE_QUESTIONS,
    MUSIQUE_REVISION,
    Passage,
    fetch_musique,
    load_musique,
)
from aieng.advanced_rag.corpora.natural_questions import (
    NQ_CORPUS,
    NQ_QUESTIONS,
    NQ_REVISION,
    fetch_nq,
    load_nq,
)


if TYPE_CHECKING:
    from aieng.advanced_rag.corpora.fintrac import ChunkConfig


@dataclass(frozen=True)
class Question:
    """Evaluation annotation excluded from the Answerer constructor."""

    question_id: str
    question: str
    answers: tuple[str, ...]
    supporting_ids: tuple[str, ...]
    category: str
    original_id: str = ""
    wording: str = "original"
    #: ``(document, start, end)`` of each piece of gold evidence in the
    #: corpus's extracted text. Empty for corpora with passage-level gold only.
    evidence_spans: tuple[tuple[str, int, int], ...] = ()
    #: ``(passage_id, document, start, end)`` for the passages of the evidence
    #: documents, so retrieval can be scored as span coverage.
    passage_spans: tuple[tuple[str, str, int, int], ...] = ()
    #: Required answer items, each a tuple of aliases (FINTRAC ``items``).
    items: tuple[tuple[str, ...], ...] = ()
    #: Score answers by items (decision 10): recall, precision, F1. A question
    #: without items is scored on its answers as one aliased item.
    scored_by_items: bool = False
    #: How the evidence is laid out (decision 13): single-hop, in-doc
    #: multi-hop, cross-doc multi-hop. Empty for corpora without spans.
    structure: str = ""


@dataclass(frozen=True)
class Corpus:
    """Verified corpus identity, passages and scorer-only annotations."""

    name: str
    passages: tuple[Passage, ...]
    questions: tuple[Question, ...]
    provenance: dict[str, Any]


def load_corpus(name: str, cache: Path, *, ruling: Path | None = None, chunks: ChunkConfig | None = None) -> Corpus:
    """Load the available corpora; MultiHop-RAG articles need a rights record.

    ``chunks`` applies only to FINTRAC, the one corpus chunked here; the others
    ship as fixed passages.
    """
    if chunks is not None and name not in FINTRAC_SPLITS:
        raise ValueError(f"{name} ships as fixed passages; a chunk config applies only to FINTRAC")
    if name == "musique":
        passages, questions = load_musique(fetch_musique(dest=cache / "corpus"))
        return Corpus(
            name,
            tuple(passages),
            tuple(
                Question(q.question_id, q.question, (q.answer, *q.answer_aliases), q.supporting_ids, f"{q.hops}-hop")
                for q in questions
            ),
            {
                "revision": MUSIQUE_REVISION,
                "questions_sha256": MUSIQUE_QUESTIONS.sha256,
                "corpus_sha256": MUSIQUE_CORPUS.sha256,
            },
        )
    if name == "nq":
        passages, nq = load_nq(fetch_nq(dest=cache / "corpus"))
        return Corpus(
            name,
            tuple(passages),
            tuple(Question(q.question_id, q.question, q.answers, q.supporting_ids, "single-hop") for q in nq),
            {
                "revision": NQ_REVISION,
                "questions_sha256": NQ_QUESTIONS.sha256,
                "corpus_sha256": NQ_CORPUS.sha256,
            },
        )
    if name == "multihop-rag" and ruling is not None:
        from aieng.advanced_rag.corpora.multihop_articles import load_articles, read_approval  # noqa: PLC0415
        from aieng.advanced_rag.corpora.multihop_rag import MULTIHOP_QUERIES  # noqa: PLC0415

        approval = read_approval(ruling)
        passages, records = load_articles(ruling=ruling, dest=cache / "corpus")
        return Corpus(
            name,
            tuple(passages),
            tuple(Question(q.question_id, q.question, (q.answer,), q.supporting_ids, q.category) for q in records),
            {
                "revision": approval.source.url,
                "questions_sha256": MULTIHOP_QUERIES.sha256,
                "corpus_sha256": approval.source.sha256,
                "article_ruling": approval.reference,
                "redistribution": approval.redistribution,
            },
        )
    if name in FINTRAC_SPLITS:
        return load_fintrac(name, chunks=chunks)
    raise ValueError(
        f"corpus unavailable: {name}; the article text is outside ODC-BY, so pass --article-ruling with a rights record"
    )


#: Corpus names for the FINTRAC question splits; a name without a split selects
#: both splits and the cross-split questions.
FINTRAC_SPLITS = {
    "fintrac": None,
    "fintrac-train": "train",
    "fintrac-test": "test",
    "fintrac-aml": None,
    "fintrac-aml-train": "train",
    "fintrac-aml-test": "test",
}
FINTRAC_DIR = Path(__file__).resolve().parents[1] / "fintrac"
#: Question files: the original set (commit aeb1fd3, GitHub user ajwhiteway),
#: which we never edit (decision 14), and our AML set, the primary eval
#: (decision 17).
FINTRAC_QUESTION_FILES = ("questions.json", "questions-aml.json")


def fintrac_question_file(name: str) -> str:
    """Return the question file a FINTRAC corpus name loads."""
    return "questions-aml.json" if name.startswith("fintrac-aml") else "questions.json"


def load_fintrac(
    name: str,
    *,
    snapshot: Path | None = None,
    allow_drift: bool = False,
    chunks: ChunkConfig | None = None,
) -> Corpus:
    """Load the cached FINTRAC snapshot and resolve the committed questions.

    ``chunks`` picks the passage size and overlap (default 1,500 characters, no
    overlap). Every config is cut from the same extracted text, so configs
    differ only in their passages, and ``corpus_sha256`` tells them apart.

    The snapshot holds article text and stays in the local corpus cache; build it
    with ``build_fintrac_corpus.py``. Our AML set (``fintrac-aml*``) loads its
    null questions, which are scored by abstention (decision 8). The original set
    (commit aeb1fd3, GitHub user ajwhiteway; ``fintrac``, ``fintrac-train``,
    ``fintrac-test``) still excludes its
    nulls, so its earlier runs replay unchanged; load them directly with
    ``fintrac.load_questions``.
    """
    from aieng.advanced_rag.corpora import fintrac  # noqa: PLC0415

    path = snapshot or fintrac.snapshot_path()
    manifest_path = FINTRAC_DIR / "manifest.json"
    if not path.exists():
        raise ValueError(
            f"FINTRAC snapshot missing at {path}; run implementations/cross_document_synthesis/build_fintrac_corpus.py"
        )
    if not manifest_path.exists():
        raise ValueError("fintrac/manifest.json is missing; pin a snapshot with build_fintrac_corpus.py --pin")
    snap = fintrac.read_snapshot(path, chunks or fintrac.DEFAULT_CHUNKS)
    manifest = json.loads(manifest_path.read_text())
    fintrac.check_against_manifest(snap, manifest, allow_drift=allow_drift)
    questions_path = FINTRAC_DIR / fintrac_question_file(name)
    # Decision 14: our flags and aliases, applied on load. The overlay may name
    # a question in either file, so its ids are checked against both.
    annotations_path = FINTRAC_DIR / "questions-annotations.json"
    annotations = fintrac.read_annotations(annotations_path)
    fintrac.check_annotation_ids(
        annotations, [FINTRAC_DIR / f for f in FINTRAC_QUESTION_FILES if (FINTRAC_DIR / f).exists()]
    )
    split = FINTRAC_SPLITS[name]
    records = fintrac.load_questions(
        questions_path,
        snap,
        split=split,
        include_null=name.startswith("fintrac-aml"),
        annotations=fintrac.annotations_in(annotations, questions_path),
    )
    return Corpus(
        name,
        tuple(snap.passages),
        tuple(_fintrac_question(q, snap) for q in records),
        {
            "revision": f"{manifest['extraction_version']}+{snap.chunks.key}@{manifest['fetched_at']}",
            "questions_file": questions_path.name,
            "questions_sha256": fintrac.questions_sha256(questions_path),
            "annotations_sha256": (fintrac.questions_sha256(annotations_path) if annotations_path.exists() else None),
            # Layer 3: the chunk config and the exact passages it cut.
            "corpus_sha256": fintrac.corpus_digest(snap),
            "chunks": snap.chunks.key,
            "split": split or "all",
            "licence": fintrac.FINTRAC_LICENCE.name,
        },
    )


def _fintrac_question(q: Any, snap: Any) -> Question:
    """Carry a FINTRAC question's evidence spans and its documents' passage spans."""
    documents = {slug for slug, _, _ in q.evidence_spans}
    passage_spans = tuple(
        (p.passage_id, slug, *snap.spans[p.passage_id])
        for p in snap.passages
        if (slug := p.passage_id.split("::")[1]) in documents
    )
    return Question(
        q.question_id,
        q.question,
        q.answers,
        q.supporting_ids,
        q.category,
        evidence_spans=q.evidence_spans,
        passage_spans=passage_spans,
        items=q.items,
        scored_by_items=True,
        structure=q.structure,
    )


def load_rewrites(path: Path, corpus: Corpus) -> Corpus:
    """Load a version and paired question_id/plain/obfuscated rewrite records."""
    payload = json.loads(path.read_bytes())
    if (
        set(payload) != {"version", "pairs"}
        or not isinstance(payload["version"], str)
        or not payload["version"].strip()
    ):
        raise ValueError("rewrites require a version and pairs")
    if corpus.name != "musique" or not isinstance(payload["pairs"], list) or not payload["pairs"]:
        raise ValueError("rewrites require nonempty MuSiQue pairs")
    known = {q.question_id: q for q in corpus.questions}
    seen: set[str] = set()
    records = []
    for pair in payload["pairs"]:
        if not isinstance(pair, dict) or set(pair) != {"question_id", "plain", "obfuscated"}:
            raise ValueError("each rewrite requires exactly question_id, plain, obfuscated")
        qid = pair["question_id"]
        if qid not in known or qid in seen:
            raise ValueError("unknown or duplicate rewrite ID")
        seen.add(qid)
        for wording in ("plain", "obfuscated"):
            text = pair[wording]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("rewrite pair is incomplete")
            records.append(
                replace(
                    known[qid], question_id=f"{qid}::{wording}", question=text.strip(), original_id=qid, wording=wording
                )
            )
    return replace(
        corpus,
        questions=tuple(records),
        provenance=corpus.provenance
        | {
            "rewrite_version": payload["version"],
            "rewrite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
