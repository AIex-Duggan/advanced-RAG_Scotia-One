"""FINTRAC strategic intelligence publications as a cross-document corpus.

FINTRAC publishes its strategic intelligence (operational alerts, special
bulletins, operational briefs, sectoral and geographic advisories and
assessments) as HTML pages listed by a JSON index behind
https://fintrac-canafe.canada.ca/intel/sintel-eng. This module turns those pages
into section-level passages and resolves a committed question set against them.

Rights boundary. The pages are Crown copyright under the Government of Canada
terms (https://www.canada.ca/en/transparency/terms.html): non-commercial
reproduction is permitted with attribution and a link to the source, and
commercial redistribution needs written permission. Article text is therefore
never committed. :func:`fetch_raw` saves the index and page HTML into the local
corpus cache (one immutable directory per fetch) and :func:`snapshot_from_raw`
extracts passages from those files offline; the repository holds only a
manifest of per-document digests and the questions, whose evidence is a short
locator phrase per supporting document.

The pages are live and change without notice, so there is no immutable source
URL to pin. The manifest pins the *extracted text* of each page instead: a
snapshot whose digests differ from the manifest is refused unless the caller
opts into drift, and question evidence that no longer resolves is an error.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .musique import Passage
from .sources import Licence, cache_dir


BASE_URL = "https://fintrac-canafe.canada.ca"
INDEX_URL = f"{BASE_URL}/intel/sintel-eng.json"

#: Layer 2. Bump when HTML-to-text extraction changes: :func:`extract_sections`
#: or :func:`layout_document`. The manifest's ``text_sha256`` values depend on
#: it, so a manifest pinned under another extraction version is refused, never
#: compared. Chunking never touches it.
EXTRACTION_VERSION = "fintrac-extract-v2"

#: Layer 3. Bump when the chunking algorithm changes (:func:`chunk_document`),
#: not when a :class:`ChunkConfig` value changes: the config is its own label.
#: Passages are cut on every read, so nothing stored depends on it; it names
#: the passages in provenance (:attr:`ChunkConfig.key`).
CHUNKER_VERSION = "fintrac-chunk-v2"

#: Manifest layout. v2 records a raw HTML and an extracted-text hash per page,
#: and nothing about chunking.
MANIFEST_VERSION = 2

#: Passages longer than this are split at line, then sentence, boundaries.
MAX_PASSAGE_CHARS = 1500

#: Passages shorter than this are merged or rebalanced (chunker v2): a whole
#: section this short joins its neighbour, and a section's short last passage
#: takes lines from the one before. Capped at a third of the packing limit.
MIN_PASSAGE_CHARS = 200

FINTRAC_LICENCE = Licence(
    name="Government of Canada terms and conditions (Crown copyright)",
    url="https://www.canada.ca/en/transparency/terms.html",
    permits_commercial_use=False,
    attribution=(
        "Contains information from FINTRAC strategic intelligence publications, "
        "Financial Transactions and Reports Analysis Centre of Canada, "
        "https://fintrac-canafe.canada.ca/intel/sintel-eng. Reproduced copies "
        "are not official versions."
    ),
    notes=(
        "Non-commercial reproduction is permitted with due diligence on "
        "accuracy, the full title and author, and a link to the source. "
        "Commercial redistribution requires prior written permission from the "
        "copyright administrator. Article text stays in the local cache."
    ),
)

#: Section headings that carry contact details or navigation, not content.
DROPPED_SECTIONS = frozenset({"contact fintrac", "on this page"})

_SKIP_TAGS = frozenset({"script", "style", "nav", "sup", "template", "noscript", "svg"})
_SKIP_CLASSES = frozenset({"wb-fnote", "pagedetails", "wb-inv", "gc-dwnld-lnk"})
_SKIP_IDS = frozenset({"wb-dtmd"})
_BLOCK_TAGS = frozenset(
    {
        "p", "li", "dt", "dd", "td", "th", "caption", "figcaption", "blockquote",
        "div", "aside", "section", "ul", "ol", "dl", "table", "tr", "figure",
    }
)  # fmt: skip
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
#: Table cells. Inside a ``<tr>`` they are joined with this separator onto one
#: line, and block tags inside a cell add a space instead of a line break.
_CELL_TAGS = frozenset({"td", "th"})
CELL_SEPARATOR = " | "
_VOID = frozenset(
    {
        "br",
        "img",
        "hr",
        "input",
        "meta",
        "link",
        "source",
        "wbr",
        "area",
        "col",
        "embed",
    }
)


@dataclass(frozen=True)
class Publication:
    """One row of FINTRAC's strategic intelligence index."""

    slug: str
    url: str
    title: str
    kind: str
    topics: tuple[str, ...]
    published: str


@dataclass(frozen=True)
class Section:
    """A level-2 section: its heading and its text lines, in page order."""

    heading: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FintracQuestion:
    """A committed question, its evidence spans and gold passages resolved on load."""

    question_id: str
    question: str
    answers: tuple[str, ...]
    category: str
    kind: str
    split: str
    documents: tuple[str, ...]
    supporting_ids: tuple[str, ...]
    #: ``(slug, start, end)`` of each evidence anchor in its layer 2 text: the
    #: gold itself, independent of chunking. ``supporting_ids`` are the
    #: passages of the loaded chunk config that overlap these spans.
    evidence_spans: tuple[tuple[str, int, int], ...] = ()
    #: Required items, each a tuple of accepted aliases (see :func:`item_recall`).
    items: tuple[tuple[str, ...], ...] = ()
    answer_check: str = ""
    #: How the evidence is laid out (decision 13), from :func:`evidence_structure`.
    structure: str = ""
    #: Our overlay entry for this question, if any (decision 14, C11): flags,
    #: filter results and review records from ``questions-annotations.json``.
    annotation: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_answerable(self) -> bool:
        """Null questions have no answer and no supporting passages."""
        return bool(self.answers)


@dataclass(frozen=True)
class ChunkConfig:
    """How layer 2 text is cut into passages (layer 3).

    Attributes
    ----------
    max_chars : int
        Longest passage, in characters. Lines are packed up to this length;
        a longer line is first split at sentence boundaries.
    overlap : int
        Characters a passage repeats from the end of the previous passage in
        the same section, moved forward to start on a whole word, so the
        repeat is at most this long. 0 means passages do not overlap.
    """

    max_chars: int = MAX_PASSAGE_CHARS
    overlap: int = 0

    def __post_init__(self) -> None:
        """Reject sizes that cannot make progress."""
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= self.overlap < self.max_chars:
            raise ValueError("overlap must be at least 0 and less than max_chars")

    @property
    def label(self) -> str:
        """Short name for paths and provenance, such as ``c1500-o0``."""
        return f"c{self.max_chars}-o{self.overlap}"

    @property
    def key(self) -> str:
        """Algorithm and config together, such as ``fintrac-chunk-v1/c1500-o0``."""
        return f"{CHUNKER_VERSION}/{self.label}"


#: The chunking every committed result so far used.
DEFAULT_CHUNKS = ChunkConfig()


@dataclass(frozen=True)
class TextSection:
    """One section of a layer 2 document, as character offsets into its text.

    Attributes
    ----------
    heading : str
        The ``<h2>`` heading, or "Overview" for text before the first one.
    lines : tuple of (int, int)
        ``(start, end)`` of each extracted line in :attr:`ExtractedDocument.text`.
    heading_span : (int, int) or None
        ``(start, end)`` of the ``## <heading>`` line; None for "Overview".
    """

    heading: str
    lines: tuple[tuple[int, int], ...]
    heading_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    """Layer 2: one page's extracted text, with its section and line layout.

    ``text`` is :func:`document_text`; its SHA-256 is the page's
    ``text_sha256``. Chunking reads only this, never the HTML, so any
    :class:`ChunkConfig` can be applied to the same extraction, and every
    passage maps back to a character span of ``text``.
    """

    title: str
    text: str
    sections: tuple[TextSection, ...]


@dataclass
class Snapshot:
    """One fetch of the live site: raw references, layer 2 text, and passages.

    ``passages``, ``digests`` and ``spans`` are layer 3 for ``chunks``; use
    :func:`rechunk` for another :class:`ChunkConfig` of the same extraction.
    """

    fetched_at: str
    publications: list[Publication]
    passages: list[Passage]
    digests: dict[str, str] = field(default_factory=dict)
    #: Name of the raw fetch directory (under ``raw/`` beside the snapshot)
    #: this was extracted from; None for snapshots built before raw HTML was kept.
    raw_fetch: str | None = None
    #: Layer 1: SHA-256 of each page's raw HTML bytes, by slug.
    raw_digests: dict[str, str] = field(default_factory=dict)
    #: Layer 2: SHA-256 of each page's :func:`document_text`, by slug.
    text_digests: dict[str, str] = field(default_factory=dict)
    #: :data:`EXTRACTION_VERSION` that produced ``text_digests``; None when the
    #: snapshot predates layer 2 hashes.
    extraction_version: str | None = None
    #: Layer 2 text by slug. Passages are derived from it with ``chunks``.
    documents: dict[str, ExtractedDocument] = field(default_factory=dict)
    #: Layer 3: ``(start, end)`` of each passage in its document's text.
    spans: dict[str, tuple[int, int]] = field(default_factory=dict)
    #: The chunking that produced ``passages``, ``digests`` and ``spans``.
    chunks: ChunkConfig = DEFAULT_CHUNKS


# ---------------------------------------------------------------------------
# Text normalization and the index
# ---------------------------------------------------------------------------


def fold(text: str) -> str:
    """Return :func:`normalize` without the lower-casing.

    Item matching needs the original case to see where a word starts inside a
    run of letters ("ProjectLEGION").
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[‘’‛′]", "'", text)
    text = re.sub("[“”]", '"', text)
    text = re.sub("[‐-―−]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str) -> str:
    """Return text in the form anchors are matched against.

    NFKC, typographic quotes and dashes folded to ASCII, whitespace collapsed,
    lower case. Applied to both sides of every anchor comparison.
    """
    return fold(text).lower()


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def slug_for(href: str) -> str:
    """``/intel/operation/rf-eng`` -> ``operation/rf``."""
    path = href.split("#", maxsplit=1)[0].split("?", maxsplit=1)[0]
    match = re.fullmatch(
        r"(?:https://fintrac-canafe\.canada\.ca)?/intel/(.+?)-eng", path
    )
    if not match:
        raise ValueError(f"unexpected FINTRAC publication link: {href}")
    return match.group(1)


def parse_index(payload: bytes) -> list[Publication]:
    """Parse the DataTables JSON behind the strategic intelligence page."""
    rows = json.loads(payload)["data"]
    publications = []
    for row in rows:
        link = row["Title of publication"]
        href = re.search(r"href=['\"]([^'\"]+)['\"]", link)
        if not href:
            raise ValueError(f"index row has no link: {link!r}")
        slug = slug_for(href.group(1))
        publications.append(
            Publication(
                slug=slug,
                url=f"{BASE_URL}/intel/{slug}-eng",
                title=_clean(re.sub(r"<[^>]+>", "", link)),
                kind=_clean(row["Type of publication"]),
                topics=tuple(
                    _clean(t) for t in row["Topic(s)"].split(";") if t.strip()
                ),
                published=_clean(row["Date published"]),
            )
        )
    if len({p.slug for p in publications}) != len(publications):
        raise ValueError("duplicate publications in the FINTRAC index")
    return sorted(publications, key=lambda p: p.slug)


# ---------------------------------------------------------------------------
# HTML extraction
# ---------------------------------------------------------------------------


class _MainText(HTMLParser):
    """Collect heading and block text from ``<main>``, skipping page furniture.

    Every block tag starts a new line, except inside a table row: a ``<tr>``
    becomes one line with its cells joined by :data:`CELL_SEPARATOR`.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth_in_main = 0
        self.skip_depth = 0
        self.stack: list[tuple[str, bool]] = []
        self.items: list[tuple[int, str]] = []  # (heading level or 0 for text, text)
        self.buffer: list[str] = []
        self.heading: int = 0
        self.row_depth = 0
        self.cells_in_row = 0

    def _flush(self) -> None:
        text = _clean("".join(self.buffer))
        self.buffer = []
        if text:
            self.items.append((self.heading, text))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            if tag == "br" and self.depth_in_main and not self.skip_depth:
                self.buffer.append(" ")
            return
        attributes = dict(attrs)
        if tag == "main":
            self.depth_in_main += 1
        classes = set((attributes.get("class") or "").split())
        skip = bool(
            self.depth_in_main
            and (
                tag in _SKIP_TAGS
                or classes & _SKIP_CLASSES
                or attributes.get("id") in _SKIP_IDS
            )
        )
        self.stack.append((tag, skip))
        if skip:
            self.skip_depth += 1
            return
        if not self.depth_in_main or self.skip_depth:
            return
        if tag in _HEADINGS:
            self._flush()
            self.heading = _HEADINGS[tag]
        elif tag == "tr":
            self._flush()
            self.row_depth += 1
            self.cells_in_row = 0
        elif self.row_depth and tag in _CELL_TAGS:
            if self.cells_in_row:
                self.buffer.append(CELL_SEPARATOR)
            self.cells_in_row += 1
        elif self.row_depth and tag in _BLOCK_TAGS:
            self.buffer.append(" ")
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID:
            return
        if not any(open_tag == tag for open_tag, _ in self.stack):
            return  # stray end tag
        # Tolerate unclosed tags: pop until the matching open tag.
        while self.stack:
            open_tag, skip = self.stack.pop()
            if skip:
                self.skip_depth -= 1
            if open_tag == tag:
                break
        if not self.depth_in_main or self.skip_depth:
            if tag == "main" and self.depth_in_main:
                self.depth_in_main -= 1
            return
        if tag in _HEADINGS:
            self._flush()
            self.heading = 0
        elif tag == "tr" and self.row_depth:
            self._flush()
            self.row_depth -= 1
        elif self.row_depth and tag in _BLOCK_TAGS:
            self.buffer.append(" ")
        elif tag in _BLOCK_TAGS:
            self._flush()
        if tag == "main":
            self._flush()
            self.depth_in_main -= 1

    def handle_data(self, data: str) -> None:
        if self.depth_in_main and not self.skip_depth:
            self.buffer.append(data)


def extract_sections(html: str) -> tuple[str, list[Section]]:
    """Return the page's ``<h1>`` and its level-2 sections, furniture removed.

    Text before the first ``<h2>`` becomes an "Overview" section. Deeper
    headings stay inside their section as lines. Footnotes, footnote markers,
    the PDF download box, screen-reader-only text and the page details are
    dropped; callout boxes (``aside.well``) are kept because they carry content.
    """
    parser = _MainText()
    parser.feed(html)
    parser.close()
    parser._flush()
    title = next((text for level, text in parser.items if level == 1), "")
    sections: list[Section] = []
    heading, lines = "Overview", []
    for level, text in parser.items:
        if level == 1:
            continue
        if level == 2:
            if lines:
                sections.append(Section(heading, tuple(lines)))
            heading, lines = text, []
        else:
            lines.append(text)
    if lines:
        sections.append(Section(heading, tuple(lines)))
    sections = [s for s in sections if normalize(s.heading) not in DROPPED_SECTIONS]
    if not title or not sections:
        raise ValueError("page has no <main> heading or content")
    return title, sections


def layout_document(page_title: str, sections: Sequence[Section]) -> ExtractedDocument:
    """Lay out extracted sections as one text, recording each line's offsets.

    The page title is the first line. Each section follows after a blank line,
    headed by ``## <heading>`` except the untitled "Overview" section, with one
    extracted line per line. Changing this layout changes every
    ``text_sha256``, so it requires an :data:`EXTRACTION_VERSION` bump.
    """
    text = page_title
    laid_out: list[TextSection] = []
    for section in sections:
        text += "\n\n"
        heading_span = None
        if section.heading != "Overview":
            heading_span = (len(text), len(text) + 3 + len(section.heading))
            text += f"## {section.heading}\n"
        spans = []
        for i, line in enumerate(section.lines):
            if i:
                text += "\n"
            spans.append((len(text), len(text) + len(line)))
            text += line
        laid_out.append(TextSection(section.heading, tuple(spans), heading_span))
    return ExtractedDocument(page_title, text + "\n", tuple(laid_out))


def document_text(page_title: str, sections: Sequence[Section]) -> str:
    """Return a page's extracted text as one string: layer 2, before chunking."""
    return layout_document(page_title, sections).text


def _split_long(line: str, limit: int) -> list[str]:
    if len(line) <= limit:
        return [line]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.;:!?])\s+", line):
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _pieces(
    document: ExtractedDocument, section: TextSection, limit: int
) -> list[tuple[int, int]]:
    """Return the offsets of each line, or of each sentence piece of a long line."""
    spans = []
    for start, end in section.lines:
        line = document.text[start:end]
        cursor = 0
        for piece in _split_long(line, limit):
            at = line.index(piece, cursor)
            spans.append((start + at, start + at + len(piece)))
            cursor = at + len(piece)
    return spans


def _tail(
    text: str, spans: list[tuple[int, int]], budget: int
) -> list[tuple[int, int]]:
    """Return the end of ``spans`` as spans, at most ``budget`` characters joined.

    The first returned span may start inside a line; it is moved forward to
    the next word so a passage never opens on half a word.
    """
    out: list[tuple[int, int]] = []
    for start, end in reversed(spans):
        room = budget - sum(e - s for s, e in out) - len(out)
        if room <= 0:
            break
        if end - start <= room:
            out.insert(0, (start, end))
            continue
        cut = end - room
        if not text[cut - 1].isspace():
            space = text.find(" ", cut, end)
            if space == -1:
                break
            cut = space
        while cut < end and text[cut].isspace():
            cut += 1
        if cut < end:
            out.insert(0, (cut, end))
        break
    return out


Span = tuple[int, int]


def _joined(spans: Sequence[Span]) -> int:
    """Length of the spans' text joined by one separator each."""
    return sum(e - s for s, e in spans) + max(len(spans) - 1, 0)


def _units(
    document: ExtractedDocument, limit: int, min_chars: int
) -> list[tuple[str, list[Span]]]:
    """Group sections into chunking units, folding short sections into neighbours.

    A section whose text is under ``min_chars`` (a page header such as
    "Reference number: ... May 2022", or a one-line "Reporting" section) is
    prepended to the next section, or appended to the previous one when it is
    last. A folded section keeps its ``## heading`` line as text, and so does
    the receiving section when text was folded in ahead of it; the unit takes
    the heading of the section it was folded into.
    """
    units: list[tuple[str, list[Span]]] = []
    pending: list[Span] = []
    last = len(document.sections) - 1
    for i, section in enumerate(document.sections):
        pieces = _pieces(document, section, limit)
        own = [section.heading_span] if section.heading_span else []
        if _joined(pieces) < min_chars:
            if i < last:
                pending += own + pieces
                continue
            if units:
                units[-1][1].extend(pending + own + pieces)
                pending = []
                continue
        # After folded text, the unit's own heading line keeps the text contiguous.
        units.append((section.heading, pending + own + pieces if pending else pieces))
        pending = []
    return units


def _fill(text: str, piece: Span, room: int) -> int:
    """Return where to cut ``piece`` so its leading sentences fit in ``room``.

    The cut is just after a sentence end (``.;:!?``) and before the following
    space; ``piece[0]`` when not even the first sentence fits.
    """
    start, end = piece
    cut = start
    for match in re.finditer(r"[.;:!?](?=\s)", text[start:end]):
        at = start + match.end()
        if at - start > room:
            break
        cut = at
    return cut


def _pack(
    text: str, pieces: list[Span], limit: int, min_chars: int
) -> list[list[Span]]:
    """Pack pieces into groups of at most ``limit`` joined characters.

    Whole lines are preferred. When the next line does not fit and the group
    is still under ``min_chars``, the line's leading sentences that fit are
    taken and the rest starts the next group. A last group under ``min_chars``
    takes whole pieces from the end of the group before it, while that keeps
    both within bounds.
    """
    groups: list[list[Span]] = []
    current: list[Span] = []
    queue = list(pieces)
    while queue:
        piece = queue.pop(0)
        if current and _joined(current) + 1 + (piece[1] - piece[0]) > limit:
            if _joined(current) < min_chars:
                cut = _fill(text, piece, limit - _joined(current) - 1)
                if cut > piece[0]:
                    current.append((piece[0], cut))
                    rest = cut
                    while rest < piece[1] and text[rest].isspace():
                        rest += 1
                    piece = (rest, piece[1])
            groups.append(current)
            current = []
        current.append(piece)
    if current:
        groups.append(current)
    if len(groups) >= 2:
        before, tail = groups[-2], groups[-1]
        while _joined(tail) < min_chars and len(before) > 1:
            moved = before[-1][1] - before[-1][0] + 1
            if _joined(tail) + moved > limit or _joined(before) - moved < min_chars:
                break
            tail.insert(0, before.pop())
    return groups


def chunk_document(
    publication: Publication,
    document: ExtractedDocument,
    config: ChunkConfig = DEFAULT_CHUNKS,
) -> list[tuple[Passage, tuple[int, int]]]:
    """Cut one layer 2 document into passages, each with its span in the text.

    Chunker v2 (:data:`CHUNKER_VERSION`):

    1. Sections under the minimum length are folded into a neighbour
       (:func:`_units`), so a page header never stands alone.
    2. Each unit's lines (over-long lines split at sentences) are packed into
       groups of at most ``max_chars - overlap`` characters, preferring whole
       lines but taking leading sentences of a line to fill a short group,
       and a short last group is rebalanced from the one before
       (:func:`_pack`). A single sentence longer than the limit stays whole.
    3. With ``config.overlap``, every group after the first in a unit is
       prefixed with the last ``overlap`` characters of the previous group,
       starting on a whole word (:func:`_tail`); the reserved room keeps the
       passage within ``max_chars``.

    The minimum is :data:`MIN_PASSAGE_CHARS`, capped at a third of the packing
    limit. Passage IDs are ``fintrac::<slug>::<nnn>`` in page order; the title
    carries the page title and the unit's heading. The passage text is exactly
    ``document.text[start:end]`` for its span.
    """
    limit = config.max_chars - config.overlap
    min_chars = min(MIN_PASSAGE_CHARS, limit // 3)
    out: list[tuple[Passage, tuple[int, int]]] = []
    for heading, pieces in _units(document, limit, min_chars):
        groups = _pack(document.text, pieces, limit, min_chars)
        for j, group in enumerate(groups):
            spans = list(group)
            if j and config.overlap:
                budget = min(config.overlap, config.max_chars - _joined(group) - 1)
                spans = _tail(document.text, groups[j - 1], budget) + spans
            span = (spans[0][0], spans[-1][1])
            # The passage is exactly this stretch of layer 2 text: the pieces
            # are contiguous, so the span covers nothing else.
            text = document.text[span[0] : span[1]]
            passage = _passage(publication, document.title, heading, [text], len(out))
            out.append((passage, span))
    return out


def chunk_sections(
    publication: Publication,
    page_title: str,
    sections: Sequence[Section],
    *,
    limit: int = MAX_PASSAGE_CHARS,
) -> list[Passage]:
    """Split sections into passages of at most ``limit`` characters, no overlap."""
    document = layout_document(page_title, sections)
    return [p for p, _ in chunk_document(publication, document, ChunkConfig(limit))]


def _passage(
    publication: Publication,
    page_title: str,
    heading: str,
    lines: list[str],
    index: int,
) -> Passage:
    title = page_title if heading == "Overview" else f"{page_title} - {heading}"
    return Passage(f"fintrac::{publication.slug}::{index:03d}", title, "\n".join(lines))


def document_digest(passages: Iterable[Passage]) -> str:
    """SHA-256 over a document's passage IDs, titles and normalized text."""
    h = hashlib.sha256()
    for p in passages:
        h.update(f"{p.passage_id}\x1f{p.title}\x1f{normalize(p.text)}\x1e".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fetching, snapshots and the manifest
# ---------------------------------------------------------------------------


def _download(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "aieng-advanced-rag corpus builder"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload: bytes = response.read()
    return payload


#: Files inside one raw fetch directory.
RAW_RECORD = "raw.json"
RAW_INDEX = "index.json"
RAW_PAGES = "pages"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp(iso: str) -> str:
    return f"{datetime.fromisoformat(iso).astimezone(timezone.utc):%Y%m%dT%H%M%SZ}"


def raw_root(snapshot: Path) -> Path:
    """Return the directory holding raw fetches for the snapshot at ``snapshot``."""
    return snapshot.parent / "raw"


def raw_page_path(raw_dir: Path, slug: str) -> Path:
    """Where one page's HTML is stored inside a raw fetch directory."""
    return raw_dir / RAW_PAGES / f"{slug}.html"


def fetch_raw(
    root: Path,
    *,
    download: Callable[[str], bytes] = _download,
    delay_seconds: float = 1.0,
    slugs: Iterable[str] | None = None,
) -> Path:
    """Download the index and every listed page into a new raw fetch directory.

    The directory is ``root/<UTC time>`` and holds the index bytes, one HTML
    file per page, and ``raw.json`` recording each file's URL, SHA-256 and
    fetch time. It is written under a ``.partial`` name and renamed only once
    complete, and never modified afterwards, so a later fetch cannot overwrite
    the raw input of an earlier snapshot. ``delay_seconds`` spaces requests
    out; the site is a government service.
    """
    started = _now()
    final = root / _stamp(started)
    n = 1
    while final.exists():
        final = root / f"{_stamp(started)}-{n}"
        n += 1
    partial = final.with_name(final.name + ".partial")
    partial.mkdir(parents=True)

    index_bytes = download(INDEX_URL)
    (partial / RAW_INDEX).write_bytes(index_bytes)
    publications = parse_index(index_bytes)
    if slugs is not None:
        wanted = set(slugs)
        publications = [p for p in publications if p.slug in wanted]
    pages = []
    for i, publication in enumerate(publications):
        if i and delay_seconds:
            time.sleep(delay_seconds)
        html = download(publication.url)
        fetched = _now()
        target = raw_page_path(partial, publication.slug)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(html)
        pages.append(
            {
                "slug": publication.slug,
                "url": publication.url,
                "sha256": _sha256(html),
                "bytes": len(html),
                "fetched_at": fetched,
            }
        )
    record = {
        "fetched_at": started,
        "index_url": INDEX_URL,
        "index_sha256": _sha256(index_bytes),
        "pages": pages,
    }
    (partial / RAW_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    partial.rename(final)
    return final


def snapshot_from_raw(raw_dir: Path, chunks: ChunkConfig = DEFAULT_CHUNKS) -> Snapshot:
    """Extract a raw fetch directory without network access, then chunk it.

    Raises
    ------
    ValueError
        When a stored file is missing or its SHA-256 differs from
        ``raw.json``: the raw input is damaged and must not be extracted.
    """
    raw_dir = Path(raw_dir)
    record = json.loads((raw_dir / RAW_RECORD).read_text())
    index_bytes = (raw_dir / RAW_INDEX).read_bytes()
    if _sha256(index_bytes) != record["index_sha256"]:
        raise ValueError(f"{raw_dir / RAW_INDEX} does not match its recorded SHA-256")
    by_slug = {p.slug: p for p in parse_index(index_bytes)}
    publications: list[Publication] = []
    raw_digests: dict[str, str] = {}
    documents: dict[str, ExtractedDocument] = {}
    for page in record["pages"]:
        path = raw_page_path(raw_dir, page["slug"])
        if not path.exists():
            raise ValueError(f"raw page missing: {path}")
        html = path.read_bytes()
        if _sha256(html) != page["sha256"]:
            raise ValueError(f"{path} does not match its recorded SHA-256")
        publication = by_slug[page["slug"]]
        page_title, sections = extract_sections(html.decode("utf-8", errors="replace"))
        documents[publication.slug] = layout_document(page_title, sections)
        raw_digests[publication.slug] = page["sha256"]
        publications.append(publication)
    snapshot = Snapshot(
        record["fetched_at"],
        publications,
        [],
        raw_fetch=raw_dir.name,
        raw_digests=raw_digests,
        text_digests={s: _sha256(d.text.encode()) for s, d in documents.items()},
        extraction_version=EXTRACTION_VERSION,
        documents=documents,
    )
    return rechunk(snapshot, chunks)


def rechunk(snapshot: Snapshot, chunks: ChunkConfig) -> Snapshot:
    """Return the snapshot with passages, digests and spans for ``chunks``.

    Only layer 3 changes: the publications, raw references and layer 2 text
    and hashes are shared, so two configs always describe the same extraction.
    """
    if not snapshot.documents:
        raise ValueError(
            "the snapshot has no layer 2 text to chunk; rebuild it with "
            "build_fintrac_corpus.py --reextract"
        )
    passages: list[Passage] = []
    digests: dict[str, str] = {}
    spans: dict[str, tuple[int, int]] = {}
    for publication in snapshot.publications:
        chunked = chunk_document(
            publication, snapshot.documents[publication.slug], chunks
        )
        digests[publication.slug] = document_digest(p for p, _ in chunked)
        for passage, span in chunked:
            passages.append(passage)
            spans[passage.passage_id] = span
    return dataclasses.replace(
        snapshot, passages=passages, digests=digests, spans=spans, chunks=chunks
    )


def build_snapshot(
    root: Path,
    *,
    download: Callable[[str], bytes] = _download,
    delay_seconds: float = 1.0,
    slugs: Iterable[str] | None = None,
) -> Snapshot:
    """Fetch the site into a new raw directory under ``root``, then extract it."""
    raw_dir = fetch_raw(
        root, download=download, delay_seconds=delay_seconds, slugs=slugs
    )
    return snapshot_from_raw(raw_dir)


def snapshot_path(dest: Path | None = None) -> Path:
    """Where the extracted snapshot lives in the local corpus cache."""
    return cache_dir(dest) / "fintrac" / "snapshot.json"


#: Snapshot file layout. v2 stores layer 2 text, not passages.
SNAPSHOT_VERSION = 2


def write_snapshot(snapshot: Snapshot, path: Path) -> None:
    """Write the snapshot (contains article text: local cache only).

    Only layers 1 and 2 are stored; passages are re-derived on read for
    whatever :class:`ChunkConfig` the reader asks for.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "snapshot_version": SNAPSHOT_VERSION,
        "extraction_version": snapshot.extraction_version,
        "fetched_at": snapshot.fetched_at,
        "index_url": INDEX_URL,
        "licence": asdict(FINTRAC_LICENCE),
        "raw_fetch": snapshot.raw_fetch,
        "publications": [asdict(p) for p in snapshot.publications],
        "raw_digests": snapshot.raw_digests,
        "text_digests": snapshot.text_digests,
        "documents": {
            slug: {
                "title": d.title,
                "text": d.text,
                "sections": [
                    [s.heading, [list(x) for x in s.lines], s.heading_span]
                    for s in d.sections
                ],
            }
            for slug, d in snapshot.documents.items()
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def read_raw_fetch(path: Path) -> str | None:
    """Return the raw fetch a snapshot file was extracted from, any layout."""
    raw_fetch: str | None = json.loads(Path(path).read_text(encoding="utf-8")).get(
        "raw_fetch"
    )
    return raw_fetch


def read_snapshot(path: Path, chunks: ChunkConfig = DEFAULT_CHUNKS) -> Snapshot:
    """Read a snapshot written by :func:`write_snapshot`, chunked with ``chunks``.

    Raises
    ------
    ValueError
        When the file predates layer 2 text or was extracted by another
        :data:`EXTRACTION_VERSION`; rebuild it offline with ``--reextract``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("snapshot_version") != SNAPSHOT_VERSION:
        raise ValueError(
            f"{path} predates the v{SNAPSHOT_VERSION} snapshot layout; rebuild it "
            "offline with build_fintrac_corpus.py --reextract"
        )
    if payload["extraction_version"] != EXTRACTION_VERSION:
        raise ValueError(
            f"{path} was extracted by {payload['extraction_version']!r}, the code is "
            f"{EXTRACTION_VERSION!r}; rebuild it with build_fintrac_corpus.py --reextract"
        )
    publications = [
        Publication(**{**p, "topics": tuple(p["topics"])})
        for p in payload["publications"]
    ]
    documents = {
        slug: ExtractedDocument(
            d["title"],
            d["text"],
            tuple(
                TextSection(
                    heading,
                    tuple((s, e) for s, e in lines),
                    tuple(span) if span else None,
                )
                for heading, lines, span in d["sections"]
            ),
        )
        for slug, d in payload["documents"].items()
    }
    snapshot = Snapshot(
        payload["fetched_at"],
        publications,
        [],
        raw_fetch=payload["raw_fetch"],
        raw_digests=payload["raw_digests"],
        text_digests=payload["text_digests"],
        extraction_version=payload["extraction_version"],
        documents=documents,
    )
    return rechunk(snapshot, chunks)


def corpus_digest(snapshot: Snapshot) -> str:
    """Return one SHA-256 naming the snapshot's passages (layer 3).

    It covers the chunk key (:attr:`ChunkConfig.key`) and every document's
    chunk digest, so it differs between chunk configs even where they happen
    to cut identical passages, and changes whenever any passage ID, title or
    text changes. It is ``corpus_sha256`` in benchmark provenance.
    """
    joined = "".join(f"{slug}:{d};" for slug, d in sorted(snapshot.digests.items()))
    return _sha256(f"{snapshot.chunks.key}\n{joined}".encode())


def manifest_from(snapshot: Snapshot) -> dict[str, Any]:
    """Return the committable manifest v2: metadata and hashes, no article text.

    Each document records its raw HTML hash (layer 1) and extracted-text hash
    (layer 2). Only the layer 2 hash decides drift; see
    :func:`check_against_manifest`.
    """
    if snapshot.extraction_version != EXTRACTION_VERSION or not snapshot.raw_digests:
        raise ValueError(
            "only a snapshot extracted from saved raw HTML by the current code can "
            "be pinned; rebuild it with build_fintrac_corpus.py --reextract"
        )
    # Layers 1 and 2 only: nothing here depends on the chunk config, so any
    # config verifies against the same committed manifest.
    return {
        "manifest_version": MANIFEST_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "fetched_at": snapshot.fetched_at,
        "raw_fetch": snapshot.raw_fetch,
        "index_url": INDEX_URL,
        "licence": asdict(FINTRAC_LICENCE),
        "documents": [
            {
                **asdict(p),
                "raw_sha256": snapshot.raw_digests[p.slug],
                "text_sha256": snapshot.text_digests[p.slug],
            }
            for p in snapshot.publications
        ],
    }


@dataclass(frozen=True)
class ManifestCheck:
    """How a snapshot compares with the pinned manifest.

    Attributes
    ----------
    drift : list of str
        Slugs whose extracted text (layer 2) differs from the manifest, plus
        slugs added to or missing from the index. These block a build.
    raw_changed : list of str
        Slugs whose raw HTML changed while the extracted text did not: template,
        navigation or "Date modified" edits. Reported, never blocking.
    """

    drift: list[str]
    raw_changed: list[str]


def check_against_manifest(
    snapshot: Snapshot, manifest: dict[str, Any], *, allow_drift: bool = False
) -> ManifestCheck:
    """Compare a snapshot's layer 1 and layer 2 hashes with the manifest.

    Only layer 2 decides drift: raw HTML changes on every template edit, so a
    raw-only change is reported in ``raw_changed`` and passes.

    Raises
    ------
    ValueError
        When the manifest is not v2, was pinned under another
        :data:`EXTRACTION_VERSION` (its text hashes cannot be compared: re-extract
        offline and re-pin), or the snapshot has no layer 2 hashes. Also on drift,
        unless ``allow_drift``: a changed page can silently invalidate answers.
    """
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(
            f"manifest is not version {MANIFEST_VERSION}; re-pin it with "
            "build_fintrac_corpus.py --reextract --pin"
        )
    if manifest["extraction_version"] != EXTRACTION_VERSION:
        raise ValueError(
            f"manifest was pinned under extraction {manifest['extraction_version']!r} "
            f"but the code is {EXTRACTION_VERSION!r}; text hashes are not comparable. "
            "Re-extract offline with build_fintrac_corpus.py --reextract, check the "
            "questions still resolve, then re-pin with --pin."
        )
    if snapshot.extraction_version != EXTRACTION_VERSION or not snapshot.text_digests:
        raise ValueError(
            "the snapshot has no extracted-text hashes from the current extraction "
            "code; rebuild it with build_fintrac_corpus.py --reextract"
        )
    pinned_text = {d["slug"]: d["text_sha256"] for d in manifest["documents"]}
    pinned_raw = {d["slug"]: d["raw_sha256"] for d in manifest["documents"]}
    text = snapshot.text_digests
    drift = sorted(
        {s for s in pinned_text if text.get(s) != pinned_text[s]}
        | (set(text) - set(pinned_text))
    )
    raw_changed = sorted(
        s
        for s in pinned_raw
        if s not in drift
        and s in snapshot.raw_digests
        and snapshot.raw_digests[s] != pinned_raw[s]
    )
    if drift and not allow_drift:
        raise ValueError(
            "FINTRAC pages changed since the manifest was pinned: "
            + ", ".join(drift)
            + ". Re-check the affected questions, then re-pin with build_fintrac_corpus.py --pin."
        )
    return ManifestCheck(drift, raw_changed)


@dataclass(frozen=True)
class StagedSnapshot:
    """Where a fresh fetch ended up after :func:`stage_snapshot`.

    Attributes
    ----------
    path : Path
        The file now holding the fetched snapshot: the cache path when it was
        accepted, otherwise a ``snapshot.drift-<time>.json`` file beside it.
    accepted : bool
        True when the fetch replaced the cached snapshot.
    drift : list of str
        Slugs whose extracted text differs from the manifest.
    raw_changed : list of str
        Slugs whose raw HTML changed but whose extracted text did not.
    """

    path: Path
    accepted: bool
    drift: list[str]
    raw_changed: list[str] = field(default_factory=list)


def drift_path(path: Path, fetched_at: str) -> Path:
    """Return the file a rejected fetch is kept in, named by its fetch time."""
    stamp = datetime.fromisoformat(fetched_at).astimezone(timezone.utc)
    return path.with_name(f"{path.stem}.drift-{stamp:%Y%m%dT%H%M%SZ}{path.suffix}")


def stage_snapshot(
    snapshot: Snapshot,
    path: Path,
    manifest: dict[str, Any] | None,
    *,
    pin: bool = False,
) -> StagedSnapshot:
    """Write a fresh fetch, replacing the cached snapshot only if it is safe.

    The fetch is written to a staging file beside ``path`` first. It replaces
    ``path`` (atomically) when ``pin`` is set, when there is no manifest yet,
    or when its extracted text matches ``manifest`` (a raw-only change still
    matches). Otherwise it is moved to :func:`drift_path` and ``path`` is left
    untouched, so a routine verify run can never overwrite the only copy of
    the pinned text.

    Raises
    ------
    ValueError
        When :func:`check_against_manifest` refuses to compare (manifest or
        extraction version mismatch). The fetch is still kept at the drift path
        before the error propagates.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.stem}.staging{path.suffix}")
    write_snapshot(snapshot, staging)
    check = ManifestCheck([], [])
    try:
        if not pin and manifest is not None:
            check = check_against_manifest(snapshot, manifest, allow_drift=True)
    except ValueError:
        staging.replace(drift_path(path, snapshot.fetched_at))
        raise
    if check.drift:
        kept = drift_path(path, snapshot.fetched_at)
        staging.replace(kept)
        return StagedSnapshot(kept, False, check.drift, check.raw_changed)
    staging.replace(path)
    return StagedSnapshot(path, True, [], check.raw_changed)


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


def _fold(char: str) -> str:
    char = unicodedata.normalize("NFKC", char)
    char = re.sub("[‘’‛′]", "'", char)
    char = re.sub("[“”]", '"', char)
    return re.sub("[‐-―−]", "-", char).lower()


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Return :func:`normalize` of ``text`` and, per output character, its source index.

    Folding works one character at a time, so a match found in the normalized
    text maps back to a span of ``text``. Whitespace runs become one space
    pointing at the run's first character.
    """
    out: list[str] = []
    where: list[int] = []
    for i, char in enumerate(text):
        for folded in _fold(char):
            if folded.isspace():
                if out and out[-1] != " ":
                    out.append(" ")
                    where.append(i)
            else:
                out.append(folded)
                where.append(i)
    if out and out[-1] == " ":
        out.pop()
        where.pop()
    return "".join(out), where


def find_anchor(anchor: str, document: ExtractedDocument) -> tuple[int, int] | None:
    """Return the ``(start, end)`` of the first occurrence of ``anchor`` in layer 2.

    Matching is on :func:`normalize`d text, so case, typographic quotes and
    dashes, and line breaks do not matter. None when the anchor is absent.
    """
    needle = normalize(anchor)
    folded, where = normalize_with_offsets(document.text)
    at = folded.find(needle) if needle else -1
    if at == -1:
        return None
    return where[at], where[at + len(needle) - 1] + 1


def gold_passages(snapshot: Snapshot, slug: str, span: tuple[int, int]) -> list[str]:
    """Return the IDs of the passages of ``slug`` whose span overlaps ``span``.

    With overlapping chunk configs an anchor can sit wholly inside two
    passages; both are returned.
    """
    start, end = span
    prefix = f"fintrac::{slug}::"
    return [
        p.passage_id
        for p in snapshot.passages
        if p.passage_id.startswith(prefix)
        and snapshot.spans[p.passage_id][0] < end
        and start < snapshot.spans[p.passage_id][1]
    ]


#: Question structures (decision 13), computed from evidence spans.
STRUCTURES = ("single-hop", "in-doc multi-hop", "cross-doc multi-hop", "null")


def _section_of(document: ExtractedDocument, position: int) -> int:
    """Return the index of the section holding character ``position``."""
    for i, section in enumerate(document.sections):
        start = (section.heading_span or section.lines[0])[0]
        if start <= position <= section.lines[-1][1]:
            return i
    return -1


def evidence_structure(
    spans: Sequence[tuple[str, int, int]],
    snapshot: Snapshot,
    default_spans: Mapping[str, Sequence[tuple[int, int]]],
) -> str:
    """Classify a question by how its evidence is laid out (decision 13).

    * ``null``: no evidence.
    * ``cross-doc multi-hop``: evidence in two or more publications.
    * ``in-doc multi-hop``: two or more spans in one publication that sit in
      different sections, or that no single default-config passage holds.
    * ``single-hop``: one span, or spans one default passage holds together.

    ``default_spans`` holds each publication's passage spans under
    :data:`DEFAULT_CHUNKS`, so the label never depends on the loaded config.
    It does depend on the chunking algorithm: a :data:`CHUNKER_VERSION` change
    can move the default passage boundaries and so relabel a few questions.
    """
    if not spans:
        return "null"
    if len({slug for slug, _, _ in spans}) > 1:
        return "cross-doc multi-hop"
    if len(spans) == 1:
        return "single-hop"
    slug = spans[0][0]
    document = snapshot.documents[slug]
    sections = {_section_of(document, start) for _, start, _ in spans}
    lo, hi = min(s for _, s, _ in spans), max(e for _, _, e in spans)
    together = any(s <= lo and hi <= e for s, e in default_spans.get(slug, ()))
    return "single-hop" if len(sections) == 1 and together else "in-doc multi-hop"


def _default_passage_spans(snapshot: Snapshot) -> dict[str, list[tuple[int, int]]]:
    """Return each publication's passage spans under the default chunk config."""
    chunked = (
        snapshot
        if snapshot.chunks == DEFAULT_CHUNKS
        else rechunk(snapshot, DEFAULT_CHUNKS)
    )
    by_slug: dict[str, list[tuple[int, int]]] = {}
    for passage in chunked.passages:
        by_slug.setdefault(passage.passage_id.split("::")[1], []).append(
            chunked.spans[passage.passage_id]
        )
    return by_slug


#: Keys an annotation may carry. ``item_aliases`` changes scoring; the rest are
#: flags and records read by reports: ``binary`` (C4), ``needs_all_evidence``
#: (V-C3b), ``no_retrieval_correct`` and ``single_document_correct`` with the
#: ``model`` that produced them (C9), and ``reviewer``, ``date``, ``note`` (C8).
ANNOTATION_KEYS = frozenset(
    {
        "binary",
        "item_aliases",
        "needs_all_evidence",
        "no_retrieval_correct",
        "single_document_correct",
        "model",
        "reviewer",
        "date",
        "note",
    }
)


def read_annotations(path: Path | None) -> dict[str, dict[str, Any]]:
    """Read an annotation overlay, keyed by question id; {} when there is none.

    The overlay (decision 14) adds our flags, aliases and review records to
    questions in files we do not edit. An unknown key is an error, so a typo
    never silently does nothing.
    """
    if path is None or not Path(path).exists():
        return {}
    notes: dict[str, dict[str, Any]] = json.loads(
        Path(path).read_text(encoding="utf-8")
    )["annotations"]
    for qid, note in notes.items():
        unknown = set(note) - ANNOTATION_KEYS
        if unknown:
            raise ValueError(f"{qid}: unknown annotation keys {sorted(unknown)}")
    return notes


def _with_aliases(
    qid: str,
    items: tuple[tuple[str, ...], ...],
    answers: Sequence[str],
    extra: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, ...], ...]:
    """Append overlay aliases to the item one of whose names matches each key.

    Keys are matched as :func:`item_recall` matches names (:func:`squash`). A
    question without items matches keys against its accepted answers, which
    then become one explicit item; the answers themselves, and so exact match
    and token F1, are unchanged. A key that matches nothing is an error: the
    question was edited and the overlay entry is stale.
    """
    groups = [list(group) for group in items] or [list(answers)]
    for key, names in extra.items():
        target = next(
            (g for g in groups if squash(key) in {squash(n) for n in g}), None
        )
        if target is None:
            raise ValueError(
                f"{qid}: item_aliases key {key!r} matches no item or accepted answer"
            )
        target.extend(name for name in names if name not in target)
    return tuple(tuple(group) for group in groups)


def load_questions(
    path: Path,
    snapshot: Snapshot,
    *,
    split: str | None = None,
    include_null: bool = True,
    annotations: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[FintracQuestion]:
    """Resolve the committed question file against a snapshot's layer 2 text.

    Each evidence anchor is located as a character span in its document's
    extracted text (:func:`find_anchor`); the gold passages are the ones under
    ``snapshot.chunks`` that overlap the span (:func:`gold_passages`), so gold
    follows any chunk config. Unresolved anchors raise with the question IDs so
    a changed page is caught at load.

    ``annotations`` (from :func:`read_annotations`) is applied by question id:
    ``item_aliases`` extends the items, and the whole entry is kept as
    ``FintracQuestion.annotation``. An id the question file does not hold is an
    error.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    annotations = annotations or {}
    unknown = set(annotations) - {row["id"] for row in payload["questions"]}
    if unknown:
        raise ValueError(
            f"annotations name questions not in {Path(path).name}: {sorted(unknown)}"
        )
    default_spans = _default_passage_spans(snapshot)
    questions, missing = [], []
    for row in payload["questions"]:
        # "cross-split" questions span both publication partitions; they load
        # only when no split is requested.
        if split is not None and row["split"] != split:
            continue
        if not include_null and not row["answers"]:
            continue
        supports: list[str] = []
        spans: list[tuple[str, int, int]] = []
        for evidence in row["evidence"]:
            slug = evidence["document"]
            document = snapshot.documents.get(slug)
            span = find_anchor(evidence["anchor"], document) if document else None
            if span is None:
                missing.append(f"{row['id']} -> {slug}")
                continue
            spans.append((slug, *span))
            supports.extend(gold_passages(snapshot, slug, span))
        if bool(row["answers"]) != bool(row["evidence"]):
            raise ValueError(
                f"{row['id']}: answerable questions need evidence and nulls need none"
            )
        note = annotations.get(row["id"], {})
        items = tuple(aliases(item) for item in row.get("items", ()))
        if "item_aliases" in note:
            items = _with_aliases(
                row["id"], items, row["answers"], note["item_aliases"]
            )
        questions.append(
            FintracQuestion(
                question_id=row["id"],
                question=row["question"],
                answers=tuple(row["answers"]),
                category=row["category"],
                kind=row["type"],
                split=row["split"],
                documents=tuple(row["documents"]),
                supporting_ids=tuple(dict.fromkeys(supports)),
                evidence_spans=tuple(spans),
                items=items,
                answer_check=row.get("answer_check", ""),
                structure=evidence_structure(spans, snapshot, default_spans),
                annotation=dict(note),
            )
        )
    if missing:
        raise ValueError(
            "question evidence does not resolve in the snapshot: " + "; ".join(missing)
        )
    return questions


def question_ids(path: Path) -> list[str]:
    """Return the question ids of a question file, in file order."""
    return [
        row["id"]
        for row in json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    ]


def check_annotation_ids(annotations: Mapping[str, Any], paths: Sequence[Path]) -> None:
    """Raise when the overlay names a question that none of ``paths`` holds."""
    known = {qid for path in paths for qid in question_ids(path)}
    unknown = sorted(set(annotations) - known)
    if unknown:
        raise ValueError(f"annotations name questions in no question file: {unknown}")


def annotations_in(annotations: Mapping[str, Any], path: Path) -> dict[str, Any]:
    """Return the overlay entries for the questions of one file."""
    ids = set(question_ids(path))
    return {qid: note for qid, note in annotations.items() if qid in ids}


def load_question_files(
    paths: Sequence[Path],
    snapshot: Snapshot,
    *,
    split: str | None = None,
    include_null: bool = True,
    annotations: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[FintracQuestion]:
    """Load several question files as one set (decision 14).

    Ids must be unique across the files, and the overlay may name a question
    in any of them; each file gets its own overlay entries.
    """
    seen: dict[str, Path] = {}
    for path in paths:
        for qid in question_ids(path):
            if qid in seen:
                raise ValueError(
                    f"{qid} is in both {seen[qid].name} and {Path(path).name}"
                )
            seen[qid] = Path(path)
    annotations = annotations or {}
    check_annotation_ids(annotations, paths)
    return [
        q
        for path in paths
        for q in load_questions(
            path,
            snapshot,
            split=split,
            include_null=include_null,
            annotations=annotations_in(annotations, path),
        )
    ]


def split_for(publications: Iterable[str], test_publications: Iterable[str]) -> str:
    """Return the split the publication-held-out rule gives a question.

    ``test`` when every evidence publication is a test publication, ``train``
    when none is, ``cross-split`` otherwise. Null questions (no evidence) are
    assigned by hash and are not checked by this rule.
    """
    docs, test = set(publications), set(test_publications)
    if docs <= test:
        return "test"
    return "train" if not docs & test else "cross-split"


def test_publications(path: Path) -> list[str]:
    """Return the held-out test publications recorded in a question file."""
    held_out: list[str] = json.loads(Path(path).read_text(encoding="utf-8"))["split"][
        "test_publications"
    ]
    return held_out


def split_problems(
    questions: Iterable[FintracQuestion], held_out: Iterable[str]
) -> list[str]:
    """Return a problem for each answerable question whose split breaks the rule."""
    held = set(held_out)
    problems = []
    for q in questions:
        docs = {slug for slug, _, _ in q.evidence_spans}
        if docs and q.split != (want := split_for(docs, held)):
            problems.append(
                f"{q.question_id}: split {q.split!r} but its evidence gives {want!r}"
            )
    return problems


def questions_sha256(path: Path) -> str:
    """Digest of the committed question file, recorded in run provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# List answers and the answer audit
# ---------------------------------------------------------------------------


def squash(text: str) -> str:
    """Normalize and keep only letters and digits, for item matching."""
    return re.sub(r"[^a-z0-9]", "", normalize(text))


#: An item is one name, or a list of accepted names for the same thing.
Item = str | Sequence[str]

#: Characters either side of an evidence span the answer audit searches. Every
#: span and items answer in question set v2 lies within 500 characters of its
#: anchor (106 inside the anchor itself), so a tight window still passes and
#: catches answers that drifted from their evidence.
AUDIT_WINDOW_CHARS = 500


def aliases(item: Item) -> tuple[str, ...]:
    """Return an item's accepted names: a string is one name, a list is several."""
    return (item,) if isinstance(item, str) else tuple(item)


#: Endings a name may carry and still count as named: "money mules" names
#: "money mule", "ATMs" names "ATM".
_PLURALS = ("", "s", "es")


@dataclass(frozen=True)
class _Letters:
    """A text's letters and digits, lower-cased, with where each word starts.

    ``squashed`` is what :func:`squash` returns; ``where[i]`` is the index in
    the folded text of ``squashed[i]``; ``starts`` holds every position in
    ``squashed`` where a word begins, plus its length. A word begins after any
    other character (space, punctuation, ``#``), where lower case turns upper
    ("Project|LEGION") and where letters turn into digits or back
    ("SGA|2024").
    """

    text: str
    squashed: str
    where: tuple[int, ...]
    starts: frozenset[int]

    @classmethod
    def of(cls, text: str) -> _Letters:
        """Read the letters and word starts of ``text``."""
        text = fold(text)
        chars: list[str] = []
        where: list[int] = []
        starts: set[int] = set()
        for i, c in enumerate(text):
            if not (c.isascii() and c.isalnum()):
                continue
            if not where or where[-1] != i - 1:
                starts.add(len(chars))
            else:
                p = text[i - 1]
                if (p.islower() and c.isupper()) or p.isalpha() != c.isalpha():
                    starts.add(len(chars))
            chars.append(c.lower())
            where.append(i)
        starts.add(len(chars))
        return cls(text, "".join(chars), tuple(where), frozenset(starts))

    def find(self, name: str) -> list[tuple[int, int]]:
        """Return each ``(start, end)`` in ``squashed`` where ``name`` is whole words.

        ``name`` is already squashed. A match must start where a word starts
        and end where one ends, optionally after a plural ending, so "100"
        does not match inside "1000" nor "gic" inside "strategic", while
        "e-transfer" no longer matches across "wire transfers".
        """
        found = []
        at = self.squashed.find(name) if name else -1
        while at != -1:
            if at in self.starts:
                end = at + len(name)
                for ending in _PLURALS:
                    if (
                        self.squashed.startswith(ending, end)
                        and end + len(ending) in self.starts
                    ):
                        found.append((at, end + len(ending)))
                        break
            at = self.squashed.find(name, at + 1)
        return found

    def names(self, name: str) -> bool:
        """Return True when the text names ``name`` (any spacing, case, punctuation)."""
        return bool(self.find(squash(name)))


def item_recall(
    answer: str, items: Sequence[Item], answers: Sequence[str] = ()
) -> float:
    """Return the share of required ``items`` that ``answer`` names.

    Each item is a string or a list of aliases ("Canada Revenue Agency",
    "CRA"); naming any alias counts. Matching ignores case, punctuation,
    spacing and ``#``/``*`` prefixes, so "#ProjectLEGION" names the item
    "LEGION", but a name must cover whole words (a plural ending allowed):
    "e-transfer" is not named by "wire transfers", nor "100" by "1,000"
    (:class:`_Letters`). A question without items is scored on its
    ``answers``, taken as one item whose aliases are the accepted answers
    (decision 10), so a wrong answer scores 0 rather than 1.

    Raises
    ------
    ValueError
        When there are neither items nor answers to score against.
    """
    required = [aliases(item) for item in items] or (
        [tuple(answers)] if answers else []
    )
    if not required:
        raise ValueError("item recall needs items or accepted answers")
    text = _Letters.of(answer)
    return sum(any(text.names(name) for name in names) for names in required) / len(
        required
    )


#: An unmatched answer segment this short (in words) is counted as a claimed
#: item; a longer one is read as explanation and left out of precision.
CLAIM_MAX_WORDS = 4

#: Words that never make a segment a claim of their own.
_FILLER = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "for",
        "to",
        "with",
        "by",
        "from",
        "its",
        "their",
        "his",
        "her",
        "this",
        "that",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "it",
        "they",
        "both",
        "either",
        "each",
        "also",
        "as",
    }
)

_CLAIM_SPLIT = re.compile(r"[,;/\n]+|\s+(?:and|or|and/or)\s+")


def _protect_items(text: str, required: Sequence[Sequence[str]]) -> str:
    r"""Replace each required item named in ``text`` with a numbered marker.

    The marker is ``\x00<k>\x01`` for item ``k``, so a split never breaks an
    item name and the item it stands for can be read back. Items are found
    exactly as :func:`item_recall` finds them (:class:`_Letters`), and each
    match is mapped back to its stretch of the folded ``text``; longer names
    are placed first and matches never overlap. ``text`` keeps its case so
    word starts inside "ProjectLEGION" are seen.
    """
    letters = _Letters.of(text)
    text, where = letters.text, letters.where
    taken = [False] * len(letters.squashed)
    regions = []
    owner: dict[str, int] = {}
    for k, group in enumerate(required):
        for name in map(squash, group):
            if name:
                owner.setdefault(name, k)
    for name in sorted(owner, key=len, reverse=True):
        for at, end in letters.find(name):
            if not any(taken[at:end]):
                taken[at:end] = [True] * (end - at)
                regions.append((where[at], where[end - 1] + 1, owner[name]))
    for start, end, k in sorted(regions, reverse=True):
        text = f"{text[:start]} \x00{k}\x01 {text[end:]}"
    return text


def item_precision(
    answer: str, items: Sequence[Item], answers: Sequence[str] = ()
) -> float:
    """Return the share of the items an answer claims that are required items.

    Item recall rewards an answer that lists every candidate; precision
    penalizes it. Required item names are protected first, so "Blood and
    Honour" stays whole, then the answer is split on commas, semicolons,
    slashes, line breaks, "and" and "or". Each distinct required item named is
    one correct claim, however often it is named ("TD" and "Toronto-Dominion
    Bank" are one claim); an unmatched segment of at most :data:`CLAIM_MAX_WORDS`
    words that brings in a word absent from the accepted answers and items
    ("TD", "the Hells Angels") is a wrong claim; a longer one is explanation,
    and one made only of reference words ("stones" from "precious metals and
    stones") is part of a correct answer, so neither counts. An answer with no
    claims scores 0, and every accepted answer scores 1.

    The split is a heuristic: a short correct aside ("with FINTRAC") counts as
    a wrong claim. Item recall stays the primary metric (decision 10).
    """
    required = [aliases(item) for item in items] or (
        [tuple(answers)] if answers else []
    )
    if not required:
        raise ValueError("item precision needs items or accepted answers")
    text = _protect_items(fold(answer), required).lower()
    reference = {
        w
        for t in (*answers, *(n for group in required for n in group))
        for w in re.findall(r"[a-z0-9]+", normalize(t))
    } | _FILLER
    named: set[str] = set()
    wrong = 0
    for raw in _CLAIM_SPLIT.split(text):
        segment = raw.strip(" .:!?\"'()")
        markers = re.findall(r"\x00(\d+)\x01", segment)
        words = re.findall(r"[a-z0-9]+", segment)
        if markers:
            named.update(markers)
        elif words and len(words) <= CLAIM_MAX_WORDS and not set(words) <= reference:
            wrong += 1
    claims = len(named) + wrong
    return len(named) / claims if claims else 0.0


def item_scores(
    answer: str, items: Sequence[Item], answers: Sequence[str] = ()
) -> dict[str, float]:
    """Return item recall, precision, F1 and completeness for one answer."""
    recall = item_recall(answer, items, answers)
    precision = item_precision(answer, items, answers)
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "item_recall": recall,
        "item_precision": precision,
        "item_f1": f1,
        "item_complete": float(recall == 1.0),
    }


def audit_answers(
    path: Path,
    snapshot: Snapshot,
    *,
    window: int = AUDIT_WINDOW_CHARS,
    annotations: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """Check each answer against its evidence; return problems, empty if none.

    The evidence is the layer 2 text within ``window`` characters of each
    evidence span, so the audit gives the same result under every chunk
    config. The check depends on the question's ``answer_check``:

    * ``span``: an accepted answer appears in that evidence text.
    * ``items``: every required item (any alias) appears in that text or in
      the title of an evidence publication.
    * ``title``: every required item appears in an evidence publication title.
    * ``derived``: the answer is reasoned from the evidence (an order, a
      comparison, yes or no) and is reviewed by hand, so it is skipped here.
    """
    questions = load_questions(path, snapshot, annotations=annotations)
    titles = {p.slug: p.title for p in snapshot.publications}
    problems = []
    for q in questions:
        if not q.answers or q.answer_check == "derived":
            continue
        texts = [
            snapshot.documents[slug].text[max(0, start - window) : end + window]
            for slug, start, end in q.evidence_spans
        ]
        doc_titles = [titles.get(d, "") for d in q.documents]
        if q.answer_check == "span":
            haystack = normalize(" ".join(texts))
            if not any(normalize(a) in haystack for a in q.answers):
                problems.append(
                    f"{q.question_id}: no accepted answer near its evidence"
                )
        elif q.answer_check in ("items", "title"):
            pool = doc_titles if q.answer_check == "title" else [*texts, *doc_titles]
            letters = [_Letters.of(t) for t in pool]
            for item in q.items:
                if not any(t.names(name) for name in item for t in letters):
                    problems.append(
                        f"{q.question_id}: item {item[0]!r} not in its evidence"
                    )
        else:
            problems.append(f"{q.question_id}: unknown answer_check {q.answer_check!r}")
    return problems
