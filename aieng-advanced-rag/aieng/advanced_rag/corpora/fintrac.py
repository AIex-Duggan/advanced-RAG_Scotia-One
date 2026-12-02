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

import hashlib
import json
import re
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .musique import Passage
from .sources import Licence, cache_dir


BASE_URL = "https://fintrac-canafe.canada.ca"
INDEX_URL = f"{BASE_URL}/intel/sintel-eng.json"

#: Bump when chunking changes; passage IDs and the per-document chunk digests
#: (``Snapshot.digests``, which feed ``corpus_sha256``) depend on it.
PARSER_VERSION = "fintrac-html-v1"

#: Bump when HTML-to-text extraction changes: :func:`extract_sections` or
#: :func:`document_text`. The manifest's ``text_sha256`` values depend on it, so
#: a manifest pinned under another extraction version is refused, never compared.
EXTRACTION_VERSION = "fintrac-extract-v1"

#: Manifest layout. v2 records a raw HTML and an extracted-text hash per page.
MANIFEST_VERSION = 2

#: Passages longer than this are split at line, then sentence, boundaries.
MAX_PASSAGE_CHARS = 1500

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
    """A committed question with passage-level supports resolved at load time."""

    question_id: str
    question: str
    answers: tuple[str, ...]
    category: str
    kind: str
    split: str
    documents: tuple[str, ...]
    supporting_ids: tuple[str, ...]

    @property
    def is_answerable(self) -> bool:
        """Null questions have no answer and no supporting passages."""
        return bool(self.answers)


@dataclass
class Snapshot:
    """Extracted publications and passages from one fetch of the live site."""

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


# ---------------------------------------------------------------------------
# Text normalization and the index
# ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Return text in the form anchors are matched against.

    NFKC, typographic quotes and dashes folded to ASCII, whitespace collapsed,
    lower case. Applied to both sides of every anchor comparison.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[‘’‛′]", "'", text)
    text = re.sub("[“”]", '"', text)
    text = re.sub("[‐-―−]", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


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
    """Collect heading and block text from ``<main>``, skipping page furniture."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth_in_main = 0
        self.skip_depth = 0
        self.stack: list[tuple[str, bool]] = []
        self.items: list[tuple[int, str]] = []  # (heading level or 0 for text, text)
        self.buffer: list[str] = []
        self.heading: int = 0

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


def document_text(page_title: str, sections: Sequence[Section]) -> str:
    """Return a page's extracted text as one string: layer 2, before chunking.

    The page title is the first line. Each section follows after a blank line,
    headed by ``## <heading>`` except the untitled "Overview" section, with one
    extracted line per line. Its SHA-256 is the page's ``text_sha256``; changing
    this layout changes every hash, so it requires an :data:`EXTRACTION_VERSION`
    bump.
    """
    blocks = [page_title]
    for section in sections:
        head = [] if section.heading == "Overview" else [f"## {section.heading}"]
        blocks.append("\n".join([*head, *section.lines]))
    return "\n\n".join(blocks) + "\n"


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


def chunk_sections(
    publication: Publication,
    page_title: str,
    sections: Sequence[Section],
    *,
    limit: int = MAX_PASSAGE_CHARS,
) -> list[Passage]:
    """Split sections into passages of at most ``limit`` characters at line boundaries.

    Passage IDs are ``fintrac::<slug>::<nnn>`` in page order. The title carries
    the page title and section heading so a passage read alone keeps its context.
    """
    passages: list[Passage] = []
    for section in sections:
        lines = [piece for line in section.lines for piece in _split_long(line, limit)]
        current: list[str] = []
        for line in lines:
            if current and sum(len(x) + 1 for x in current) + len(line) > limit:
                passages.append(
                    _passage(
                        publication, page_title, section.heading, current, len(passages)
                    )
                )
                current = []
            current.append(line)
        if current:
            passages.append(
                _passage(
                    publication, page_title, section.heading, current, len(passages)
                )
            )
    return passages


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


def snapshot_from_raw(raw_dir: Path) -> Snapshot:
    """Extract and chunk a raw fetch directory without network access.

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
    passages: list[Passage] = []
    digests: dict[str, str] = {}
    raw_digests: dict[str, str] = {}
    text_digests: dict[str, str] = {}
    for page in record["pages"]:
        path = raw_page_path(raw_dir, page["slug"])
        if not path.exists():
            raise ValueError(f"raw page missing: {path}")
        html = path.read_bytes()
        if _sha256(html) != page["sha256"]:
            raise ValueError(f"{path} does not match its recorded SHA-256")
        publication = by_slug[page["slug"]]
        page_title, sections = extract_sections(html.decode("utf-8", errors="replace"))
        chunked = chunk_sections(publication, page_title, sections)
        digests[publication.slug] = document_digest(chunked)
        raw_digests[publication.slug] = page["sha256"]
        text = document_text(page_title, sections)
        text_digests[publication.slug] = _sha256(text.encode())
        publications.append(publication)
        passages.extend(chunked)
    return Snapshot(
        record["fetched_at"],
        publications,
        passages,
        digests,
        raw_dir.name,
        raw_digests,
        text_digests,
        EXTRACTION_VERSION,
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


def write_snapshot(snapshot: Snapshot, path: Path) -> None:
    """Write the snapshot (contains article text: local cache only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "parser_version": PARSER_VERSION,
        "fetched_at": snapshot.fetched_at,
        "index_url": INDEX_URL,
        "licence": asdict(FINTRAC_LICENCE),
        "publications": [asdict(p) for p in snapshot.publications],
        "passages": [asdict(p) for p in snapshot.passages],
        "digests": snapshot.digests,
        "raw_fetch": snapshot.raw_fetch,
        "raw_digests": snapshot.raw_digests,
        "text_digests": snapshot.text_digests,
        "extraction_version": snapshot.extraction_version,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def read_snapshot(path: Path) -> Snapshot:
    """Read a snapshot written by :func:`write_snapshot`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("parser_version") != PARSER_VERSION:
        raise ValueError(
            f"snapshot parser {payload.get('parser_version')!r} differs from {PARSER_VERSION!r}; rebuild it"
        )
    publications = [
        Publication(**{**p, "topics": tuple(p["topics"])})
        for p in payload["publications"]
    ]
    passages = [Passage(**p) for p in payload["passages"]]
    return Snapshot(
        payload["fetched_at"],
        publications,
        passages,
        payload["digests"],
        payload.get("raw_fetch"),
        payload.get("raw_digests", {}),
        payload.get("text_digests", {}),
        payload.get("extraction_version"),
    )


def corpus_digest(snapshot: Snapshot) -> str:
    """Return one SHA-256 over every document's chunk digest (layer 3).

    It changes whenever any passage ID, title or text changes, so it names the
    exact passages a vector index was built from.
    """
    joined = "".join(f"{slug}:{d};" for slug, d in sorted(snapshot.digests.items()))
    return _sha256(joined.encode())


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
    counts: dict[str, int] = {}
    for p in snapshot.passages:
        slug = p.passage_id.split("::")[1]
        counts[slug] = counts.get(slug, 0) + 1
    return {
        "manifest_version": MANIFEST_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "parser_version": PARSER_VERSION,
        "fetched_at": snapshot.fetched_at,
        "raw_fetch": snapshot.raw_fetch,
        "index_url": INDEX_URL,
        "licence": asdict(FINTRAC_LICENCE),
        "documents": [
            {
                **asdict(p),
                "passages": counts.get(p.slug, 0),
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


def resolve_anchor(anchor: str, passages: Sequence[Passage]) -> list[str]:
    """Return the passage IDs holding the first occurrence of ``anchor``.

    One passage normally; two when a sentence-level split put the anchor across
    a passage boundary. Empty when the anchor is not in the document.
    """
    needle = normalize(anchor)
    for p in passages:
        if needle in normalize(p.text):
            return [p.passage_id]
    for a, b in zip(passages, passages[1:]):
        if needle in normalize(f"{a.text} {b.text}"):
            return [a.passage_id, b.passage_id]
    return []


def load_questions(
    path: Path,
    passages: Sequence[Passage],
    *,
    split: str | None = None,
    include_null: bool = True,
) -> list[FintracQuestion]:
    """Resolve the committed question file against extracted passages.

    Every evidence anchor must resolve inside its named document; unresolved
    anchors raise with the question IDs so a changed page is caught at load.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    by_doc: dict[str, list[Passage]] = {}
    for p in passages:
        by_doc.setdefault(p.passage_id.split("::")[1], []).append(p)
    questions, missing = [], []
    for row in payload["questions"]:
        if split is not None and row["split"] != split:
            continue
        if not include_null and not row["answers"]:
            continue
        supports: list[str] = []
        for evidence in row["evidence"]:
            found = resolve_anchor(
                evidence["anchor"], by_doc.get(evidence["document"], [])
            )
            if not found:
                missing.append(f"{row['id']} -> {evidence['document']}")
            supports.extend(found)
        if bool(row["answers"]) != bool(row["evidence"]):
            raise ValueError(
                f"{row['id']}: answerable questions need evidence and nulls need none"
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
            )
        )
    if missing:
        raise ValueError(
            "question evidence does not resolve in the snapshot: " + "; ".join(missing)
        )
    return questions


def questions_sha256(path: Path) -> str:
    """Digest of the committed question file, recorded in run provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
