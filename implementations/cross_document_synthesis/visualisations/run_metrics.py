"""Chart the performance recorded in ``run_benchmark.py`` reports.

Give it one or more ``*_judged.json`` reports, or folders holding them. Each
report gets a folder named after the file, beside this script::

    visualisations/<report name>/
        overview.png            headline scores for the run
        diagnostic_matrices.png retrieval x judge and grounded x correct, 2x2 each
        recall_precision_at_k.png  recall@k and precision@k, overall and per category
        rank_distribution.png   where the gold passages landed in the ranking
        category_heatmap.png    every metric for every question category
        umap_projection.png     passages and questions in embedding space
        per_question.csv        the table behind the charts, one row per question

When two or more reports on the same corpus are given, a
``comparison_<corpus>/`` folder sets them side by side as well.

Run from the repository root::

    python implementations/cross_document_synthesis/visualisations/run_metrics.py \\
        'Arm Store/ri2-experiments/fintrac-test'

No model is called. The gold passages and categories come from the corpus the
report names, and the UMAP projection reuses the cached passage vectors and the
local BGE encoder (``--no-umap`` skips it).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


HERE = Path(__file__).resolve().parent
LAB_DIR = HERE.parent
REPO_ROOT = LAB_DIR.parents[1]
for path in (LAB_DIR, REPO_ROOT / "aieng-advanced-rag"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from synthesis_lab.corpora import Corpus, Question, load_corpus  # noqa: E402
from synthesis_lab.evaluation import question_scores  # noqa: E402
from synthesis_lab.runtime import DEFAULT_CACHE  # noqa: E402


# --------------------------------------------------------------------------
# Palette: the dataviz skill's validated reference instance, light mode.
# Categorical slots are assigned in this fixed order and follow the entity
# (a category or a run), never its rank.
# --------------------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GOOD = "#0aac23"
CRITICAL = "#dc3c3d"
MUTED = "#c2c2c2"
BLUE_RAMP = (
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
)  # fmt: skip
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)

#: Metrics shown in the overview and heatmaps, in reading order. Judge metrics
#: are dropped for a report that was not judged.
METRICS: tuple[tuple[str, str], ...] = (
    ("judge_correct", "Judge: correct"),
    ("judge_grounded", "Judge: grounded"),
    ("exact_match", "Exact match"),
    ("token_f1", "Token F1"),
    ("generation_all_supports", "All gold given to generator"),
    ("recall_at_5", "Recall@5"),
    ("recall_at_10", "Recall@10"),
    ("recall_at_20", "Recall@20"),
    ("answered_with_valid_citations", "Valid citations"),
    ("abstained", "Abstained"),
)
JUDGE_METRICS = {"judge_correct", "judge_grounded"}


def _font() -> str:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "Inter", "Helvetica", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "sans-serif"


plt.rcParams.update(
    {
        "font.family": _font(),
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
        "svg.fonttype": "none",
    }
)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@dataclass
class Row:
    """One question's outcome, joined with its gold annotation."""

    question: Question
    record: dict[str, Any]
    scores: dict[str, float]
    ranked: list[str]
    gold: list[str]
    gold_ranks: dict[str, int]
    verdict: dict[str, Any] | None
    failed: bool

    @property
    def correct(self) -> bool | None:
        return None if self.verdict is None else bool(self.verdict["correct"])

    @property
    def grounded(self) -> bool | None:
        return None if self.verdict is None else bool(self.verdict["grounded"])

    @property
    def retrieval_ok(self) -> bool:
        return bool(self.scores["generation_all_supports"])

    @property
    def first_gold_rank(self) -> int | None:
        return min(self.gold_ranks.values(), default=None)

    def curve(self, depth: int) -> tuple[np.ndarray, np.ndarray]:
        """Recall@k and precision@k for k = 1..depth."""
        hits = np.zeros(depth)
        for rank in self.gold_ranks.values():
            if rank <= depth:
                hits[rank - 1] += 1
        found = np.cumsum(hits)
        ks = np.arange(1, depth + 1)
        return found / len(self.gold), found / ks


@dataclass
class Run:
    """A loaded report and the corpus behind it."""

    path: Path
    name: str
    report: dict[str, Any]
    corpus: Corpus
    rows: list[Row]
    categories: list[str] = field(default_factory=list)

    @property
    def method(self) -> str:
        return self.report["spec"]["method"]

    @property
    def judged(self) -> bool:
        return "judge" in self.report["spec"]

    @property
    def depth(self) -> int:
        return max((len(r.ranked) for r in self.rows), default=0) or self.report["spec"]["bounds"]["retrieval_depth"]

    @property
    def generation_k(self) -> int:
        return int(self.report["spec"]["bounds"]["generation_passages"])

    @property
    def title(self) -> str:
        return f"{self.name}  ·  {self.method} on {self.corpus.name}  ·  {len(self.rows)} questions"

    def value(self, row: Row, metric: str) -> float:
        """A row's score; a missing verdict earns no judge credit, as in run_benchmark."""
        if metric == "judge_correct":
            return float(bool(row.correct))
        if metric == "judge_grounded":
            return float(bool(row.grounded))
        return row.scores[metric]

    def metrics(self) -> list[tuple[str, str]]:
        return [(k, label) for k, label in METRICS if self.judged or k not in JUDGE_METRICS]

    def mean(self, metric: str, rows: list[Row] | None = None) -> float:
        rows = self.rows if rows is None else rows
        return float(np.mean([self.value(r, metric) for r in rows])) if rows else float("nan")

    def by_category(self) -> dict[str, list[Row]]:
        return {c: [r for r in self.rows if r.question.category == c] for c in self.categories}


def load_run(path: Path, name: str, corpora: dict[str, Corpus], args: argparse.Namespace) -> Run:
    """Join a report's records with its corpus's gold passages and categories."""
    report = json.loads(path.read_text())
    if "spec" not in report or "records" not in report:
        raise ValueError(f"{path} is not a run_benchmark report")
    corpus_name = report["spec"]["corpus"]
    if corpus_name not in corpora:
        cache = DEFAULT_CACHE if corpus_name == "musique" else args.cache_dir / corpus_name
        corpora[corpus_name] = load_corpus(corpus_name, cache, ruling=args.article_ruling)
    corpus = corpora[corpus_name]
    by_id = {q.question_id: q for q in corpus.questions}
    missing = [rec["question_id"] for rec in report["records"] if rec["question_id"] not in by_id]
    if missing:
        raise ValueError(
            f"{path}: {len(missing)} question(s) are not in the {corpus_name} corpus, e.g. {missing[0]}. "
            "Was the run made with --rewrites?"
        )
    rows = []
    for rec in report["records"]:
        q = by_id[rec["question_id"]]
        failed = bool(rec.get("failure"))
        ranked = [] if failed else list(rec.get("retrieved_ids", []))
        gold = list(dict.fromkeys(q.supporting_ids))
        positions: dict[str, int] = {}
        for i, pid in enumerate(ranked, start=1):
            positions.setdefault(pid, i)
        rows.append(
            Row(
                question=q,
                record=rec,
                scores=question_scores(q, rec),
                ranked=ranked,
                gold=gold,
                gold_ranks={g: positions[g] for g in gold if g in positions},
                verdict=rec.get("judge") or None,
                failed=failed,
            )
        )
    order = {q.question_id: i for i, q in enumerate(corpus.questions)}
    rows.sort(key=lambda r: order[r.question.question_id])
    # Category order follows the corpus, so a category keeps its colour across runs.
    categories = list(dict.fromkeys(q.category for q in corpus.questions))
    present = {r.question.category for r in rows}
    return Run(path, name, report, corpus, rows, [c for c in categories if c in present])


# --------------------------------------------------------------------------
# Chart helpers
# --------------------------------------------------------------------------
def style(ax: plt.Axes, grid: str = "y") -> None:
    """Recessive chrome: no top/right spines, solid hairline grid behind marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, linestyle="-")
    ax.tick_params(length=0, pad=4)


def header(fig: plt.Figure, title: str, subtitle: str = "", *, room: float = 0.0) -> None:
    """Title and subtitle at fixed distances (in inches) from the top, then leave room for the plot.

    ``room`` is extra space in inches below the subtitle, for column labels or a
    legend that sits above the axes.
    """
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / height, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, 1 - 0.36 / height, subtitle, ha="left", va="top", fontsize=9, color=INK_2)
    fig.subplots_adjust(top=1 - (0.75 + room) / height)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE, pad_inches=0.25)
    plt.close(fig)
    print(f"  wrote {path}")


def category_colors(run: Run) -> dict[str, str]:
    if len(run.categories) > len(SERIES):
        warnings.warn("more than 8 categories; the extras share the 'other' grey", stacklevel=2)
    return {c: SERIES[i] if i < len(SERIES) else MUTED for i, c in enumerate(run.categories)}


def pct(value: float) -> str:
    return "–" if np.isnan(value) else f"{value:.0%}"


# --------------------------------------------------------------------------
# Per-report charts
# --------------------------------------------------------------------------
def plot_overview(run: Run, out: Path) -> None:
    """Headline scores as one series of ranked-in-reading-order bars."""
    metrics = run.metrics()
    values = [run.mean(k) for k, _ in metrics]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(metrics) + 1.3))
    y = np.arange(len(metrics))[::-1]
    ax.barh(y, values, height=0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    for yi, v in zip(y, values, strict=True):
        ax.text(v + 0.012, yi, pct(v), va="center", ha="left", color=INK, fontsize=9)
    ax.set_yticks(y, [label for _, label in metrics], color=INK)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, grid="x")
    unjudged = sum(1 for r in run.rows if r.verdict is None)
    note = "Share of all questions. Failed runs count as zero."
    if run.judged:
        note += f" {unjudged} question(s) had no readable verdict." if unjudged else " Every answer was judged."
    else:
        note += " Report was not judged (--judge), so judge scores are absent."
    header(fig, run.title, note)
    save(fig, out / "overview.png")


QUADRANTS_RETRIEVAL = {
    (True, True): "Success",
    (True, False): "Generation failure",
    (False, True): "Correct without\nall evidence",
    (False, False): "Retrieval failure",
}
QUADRANTS_GROUNDING = {
    (True, True): "Faithful & correct",
    (True, False): "Faithful but wrong",
    (False, True): "Correct but\nunsupported",
    (False, False): "Unsupported & wrong",
}


def _matrix(ax: plt.Axes, counts: np.ndarray, names: dict, row_label: str, col_label: str, total: int) -> None:
    """Draw one 2x2: rows (yes, no) x columns (correct, incorrect)."""
    peak = counts.max() or 1
    for i, row_value in enumerate((True, False)):
        for j, col_value in enumerate((True, False)):
            n = int(counts[i, j])
            shade = SEQUENTIAL(0.08 + 0.85 * n / peak)
            ax.add_patch(plt.Rectangle((j, 1 - i), 0.97, 0.97, color=shade, linewidth=0))
            dark = n / peak > 0.55
            ink = SURFACE if dark else INK
            ax.text(j + 0.485, 1 - i + 0.66, names[(row_value, col_value)], ha="center", va="center",
                    fontsize=9, color=ink, fontweight="bold")  # fmt: skip
            ax.text(j + 0.485, 1 - i + 0.3, f"{n}  ({n / total:.0%})" if total else "0", ha="center",
                    va="center", fontsize=11, color=ink)  # fmt: skip
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.485, 1.485], ["Correct", "Incorrect"], color=INK)
    ax.set_yticks([1.485, 0.485], ["Yes", "No"], color=INK)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(col_label, labelpad=8)
    ax.set_ylabel(row_label, labelpad=8)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_aspect("equal")


def plot_diagnostics(run: Run, out: Path) -> None:
    """Locate each failure: did retrieval or generation lose it, and is the answer supported?"""
    if run.judged:
        rows = [r for r in run.rows if r.verdict is not None and not r.failed]
        correct = {id(r): bool(r.correct) for r in rows}
        col_label = "Judge: answer"
    else:
        rows = [r for r in run.rows if not r.failed]
        correct = {id(r): bool(r.scores["exact_match"]) for r in rows}
        col_label = "Exact match"
    left = np.zeros((2, 2))
    for r in rows:
        left[0 if r.retrieval_ok else 1, 0 if correct[id(r)] else 1] += 1
    panels = 2 if run.judged else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 5))
    axes = np.atleast_1d(axes)
    _matrix(axes[0], left, QUADRANTS_RETRIEVAL, "All gold passages given to the generator?", col_label, len(rows))
    if run.judged:
        right = np.zeros((2, 2))
        for r in rows:
            right[0 if r.grounded else 1, 0 if r.correct else 1] += 1
        _matrix(axes[1], right, QUADRANTS_GROUNDING, "Judge: grounded in the passages given?", col_label, len(rows))
    excluded = len(run.rows) - len(rows)
    sub = "Left: did retrieval or generation lose the answer? Right: is the answer supported by its passages?"
    if excluded:
        sub += f" {excluded} excluded (failed run or no verdict)."
    if not run.judged:
        sub += " Not judged: correctness is exact match."
    header(fig, run.title, sub, room=0.4)
    fig.subplots_adjust(wspace=0.45)
    save(fig, out / "diagnostic_matrices.png")


def plot_recall_precision(run: Run, out: Path) -> None:
    """Recall@k and precision@k on separate axes, overall plus one line per category."""
    depth = run.depth
    ks = np.arange(1, depth + 1)
    colors = category_colors(run)
    groups = {"Overall": run.rows, **run.by_category()}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, rows in groups.items():
        rows = [r for r in rows if r.gold]
        if not rows:
            continue
        curves = [r.curve(depth) for r in rows]
        recall = np.mean([c[0] for c in curves], axis=0)
        precision = np.mean([c[1] for c in curves], axis=0)
        overall = name == "Overall"
        kw = {
            "color": INK if overall else colors[name],
            "linewidth": 2.4 if overall else 1.6,
            "label": f"{name} (n={len(rows)})",
            "zorder": 3 if overall else 2,
        }
        axes[0].plot(ks, recall, **kw)
        axes[1].plot(ks, precision, **kw)
        if overall:
            axes[0].annotate(pct(recall[-1]), (ks[-1], recall[-1]), xytext=(6, 0), textcoords="offset points",
                             va="center", color=INK, fontsize=9, fontweight="bold")  # fmt: skip
    for ax, ylabel in zip(axes, ("Recall@k (gold passages found / all gold)", "Precision@k (gold found / k)"), strict=True):
        style(ax, grid="both")
        ax.axvline(run.generation_k, color=AXIS, linewidth=1)
        ax.text(run.generation_k + 0.25, 0.015, f"top {run.generation_k} sent to generator", va="bottom",
                fontsize=8, color=INK_2)  # fmt: skip
        ax.set_xlim(1, depth + 1.5)
        ax.set_ylim(0, 1.04)
        ax.set_xticks([1, 5, 10, 15, 20] if depth >= 20 else ks)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("k (rank cut-off)")
        ax.set_ylabel(ylabel)
    mean_gold = np.mean([len(r.gold) for r in run.rows if r.gold])
    axes[1].legend(loc="upper right", fontsize=8)
    header(
        fig,
        run.title,
        f"Ranking quality over the {depth} retrieved passages. Questions have {mean_gold:.1f} gold passages on average, "
        "so precision@k cannot exceed that over k.",
    )
    fig.subplots_adjust(wspace=0.28)
    save(fig, out / "recall_precision_at_k.png")


def plot_rank_distribution(run: Run, out: Path) -> None:
    """Where the first gold passage ranked (split by judge verdict) and where every gold passage ranked."""
    depth = run.depth
    bins = np.append(np.arange(1, depth + 1), depth + 2)  # "not retrieved" sits one gap to the right
    labels = [str(k) for k in range(1, depth + 1)] + ["Not\nfound"]

    def slot(rank: int | None) -> int:
        return depth if rank is None else rank - 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    stacks = (
        [("Judge: correct", GOOD, lambda r: r.correct is True), ("Judge: incorrect", CRITICAL, lambda r: r.correct is False),
         ("No verdict", MUTED, lambda r: r.correct is None)]
        if run.judged
        else [("Exact match", GOOD, lambda r: bool(r.scores["exact_match"])),
              ("Not exact match", CRITICAL, lambda r: not r.scores["exact_match"])]
    )  # fmt: skip
    bottom = np.zeros(depth + 1)
    for label, color, keep in stacks:
        heights = np.zeros(depth + 1)
        for r in run.rows:
            if r.gold and keep(r):
                heights[slot(r.first_gold_rank)] += 1
        if heights.any():
            axes[0].bar(bins, heights, bottom=bottom, width=0.75, color=color, edgecolor=SURFACE, linewidth=1, label=label)
        bottom += heights
    axes[0].set_title("Rank of the first gold passage, per question", loc="left", fontsize=10)
    axes[0].set_ylabel("Questions")
    axes[0].legend(loc="upper right", fontsize=8)

    every = np.zeros(depth + 1)
    for r in run.rows:
        for g in r.gold:
            every[slot(r.gold_ranks.get(g))] += 1
    axes[1].bar(bins, every, width=0.75, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    axes[1].set_title("Rank of every gold passage", loc="left", fontsize=10)
    axes[1].set_ylabel("Gold passages")
    found = every[:depth].sum()
    axes[1].text(0.98, 0.95, f"{found:.0f} of {every.sum():.0f} found in top {depth}", transform=axes[1].transAxes,
                 ha="right", va="top", fontsize=9, color=INK)  # fmt: skip

    for ax in axes:
        style(ax, grid="y")
        ax.axvspan(0.5, run.generation_k + 0.5, color="#f4f8fe", zorder=0, linewidth=0)
        ax.set_xticks(bins, labels, fontsize=8)
        ax.set_xlabel(f"Rank in the retrieved list (shaded: top {run.generation_k}, sent to the generator)")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    header(fig, run.title, "Rank distribution. Earlier is better; 'Not found' means outside the retrieved list.", room=0.2)
    fig.subplots_adjust(wspace=0.22)
    save(fig, out / "rank_distribution.png")


def _heatmap(ax: plt.Axes, values: np.ndarray, rows: list[str], cols: list[str]) -> Any:
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            ax.text(j, i, pct(v), ha="center", va="center", fontsize=8.5,
                    color=SURFACE if not np.isnan(v) and v > 0.55 else INK)  # fmt: skip
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right", color=INK)
    ax.set_yticks(range(len(rows)), rows, color=INK)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    return image


def plot_category_heatmap(run: Run, out: Path) -> None:
    metrics = run.metrics()
    groups = {"Overall": run.rows, **run.by_category()}
    values = np.array([[run.mean(k, rows) for k, _ in metrics] for rows in groups.values()])
    names = [f"{name} (n={len(rows)})" for name, rows in groups.items()]
    fig, ax = plt.subplots(figsize=(1.0 * len(metrics) + 2.5, 0.5 * len(names) + 2.2))
    image = _heatmap(ax, values, names, [label for _, label in metrics])
    ax.axhline(0.5, color=INK, linewidth=1.2)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, format=matplotlib.ticker.PercentFormatter(1.0))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    header(fig, run.title, "Per-category heatmap. Share of questions; for 'Abstained', lower is usually better.")
    save(fig, out / "category_heatmap.png")


def plot_umap(run: Run, out: Path, cache_dir: Path) -> None:
    """Project every passage and each question into 2-D, linking questions to their gold passages."""
    try:
        import umap  # noqa: PLC0415
        from synthesis_lab.vectors import corpus_vectors  # noqa: PLC0415
    except ImportError as error:
        print(f"  skipped UMAP: {error}")
        return
    docs, encode, _ = corpus_vectors(run.corpus, cache_dir)
    queries = np.asarray(encode([r.question.question for r in run.rows]), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
        points = reducer.fit_transform(np.vstack([docs, queries]))
    passage_xy, query_xy = points[: len(docs)], points[len(docs) :]
    index = {p.passage_id: i for i, p in enumerate(run.corpus.passages)}

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(*passage_xy.T, s=4, color=MUTED, alpha=0.5, linewidth=0, label="Passage", zorder=1)
    gold_ids = {g for r in run.rows for g in r.gold if g in index}
    for r, q in zip(run.rows, query_xy, strict=True):
        for g in r.gold:
            if g in index:
                ax.plot(*np.column_stack([q, passage_xy[index[g]]]), color=AXIS, linewidth=0.6, zorder=2)
    gold_xy = np.array([passage_xy[index[g]] for g in sorted(gold_ids)])
    if len(gold_xy):
        ax.scatter(*gold_xy.T, s=34, marker="D", color=SERIES[0], edgecolor=SURFACE, linewidth=1, zorder=3)
    groups = (
        [("Question, judged correct", GOOD, "o", lambda r: r.correct is True),
         ("Question, judged incorrect", CRITICAL, "X", lambda r: r.correct is False),
         ("Question, no verdict", INK_2, "s", lambda r: r.correct is None)]
        if run.judged
        else [("Question, exact match", GOOD, "o", lambda r: bool(r.scores["exact_match"])),
              ("Question, not exact match", CRITICAL, "X", lambda r: not r.scores["exact_match"])]
    )  # fmt: skip
    handles = [
        Line2D([], [], marker="o", color=MUTED, linestyle="", markersize=4, label=f"Passage ({len(docs):,})"),
        Line2D([], [], marker="D", color=SERIES[0], linestyle="", markersize=7, label="Gold passage"),
        Line2D([], [], color=AXIS, linewidth=1, label="Question → its gold passages"),
    ]
    for label, color, marker, keep in groups:
        mask = np.array([keep(r) for r in run.rows])
        if mask.any():
            ax.scatter(*query_xy[mask].T, s=70, marker=marker, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
            handles.append(Line2D([], [], marker=marker, color=color, linestyle="", markersize=8,
                                  label=f"{label} ({mask.sum()})"))  # fmt: skip
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    header(
        fig,
        run.title,
        "UMAP of BGE embeddings (cosine). Long links mean a question sits far from the passages it needs.",
    )
    save(fig, out / "umap_projection.png")


def write_table(run: Run, out: Path) -> None:
    """The table view behind every chart."""
    path = out / "per_question.csv"
    fields = [
        "question_id", "category", "question", "answer", "reference", "stop_reason", "failure",
        "judge_correct", "judge_grounded", "judge_abstained", "judge_reason", "retrieval_quadrant",
        "gold_passages", "first_gold_rank", "gold_ranks", "generation_all_supports",
        "exact_match", "token_f1", "recall_at_5", "recall_at_10", "recall_at_20", "answered_with_valid_citations",
    ]  # fmt: skip
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in run.rows:
            correct = r.correct if run.judged else bool(r.scores["exact_match"])
            quadrant = "" if r.failed or correct is None else QUADRANTS_RETRIEVAL[(r.retrieval_ok, correct)]
            writer.writerow(
                {
                    "question_id": r.question.question_id,
                    "category": r.question.category,
                    "question": r.question.question,
                    "answer": r.record.get("answer", ""),
                    "reference": " | ".join(r.question.answers),
                    "stop_reason": r.record.get("stop_reason", ""),
                    "failure": (r.record.get("failure") or {}).get("type", ""),
                    "judge_correct": "" if r.verdict is None else r.verdict["correct"],
                    "judge_grounded": "" if r.verdict is None else r.verdict["grounded"],
                    "judge_abstained": "" if r.verdict is None else r.verdict["abstained"],
                    "judge_reason": "" if r.verdict is None else r.verdict.get("reason", ""),
                    "retrieval_quadrant": quadrant.replace("\n", " "),
                    "gold_passages": len(r.gold),
                    "first_gold_rank": r.first_gold_rank or "",
                    "gold_ranks": " ".join(str(r.gold_ranks.get(g, "-")) for g in r.gold),
                    **{k: r.scores[k] for k in fields[15:]},
                }
            )
    print(f"  wrote {path}")


# --------------------------------------------------------------------------
# Comparison across reports on one corpus
# --------------------------------------------------------------------------
def run_colors(runs: list[Run]) -> dict[str, str]:
    return {run.name: SERIES[i % len(SERIES)] for i, run in enumerate(runs)}


def plot_compare_metrics(runs: list[Run], out: Path) -> None:
    judged = all(r.judged for r in runs)
    metrics = [(k, label) for k, label in METRICS if judged or k not in JUDGE_METRICS]
    colors = run_colors(runs)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(metrics) * len(runs) + 1.8))
    band = 0.8 / len(runs)
    y = np.arange(len(metrics))[::-1]
    for i, run in enumerate(runs):
        values = [run.mean(k) for k, _ in metrics]
        ax.barh(y + 0.4 - band * (i + 0.5), values, height=band * 0.85, color=colors[run.name],
                edgecolor=SURFACE, linewidth=1, label=f"{run.name} ({run.method})")  # fmt: skip
    ax.set_yticks(y, [label for _, label in metrics], color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, grid="x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(runs), 4), fontsize=8.5)
    header(fig, f"Method comparison on {runs[0].corpus.name}", "Exact values in comparison.csv.")
    save(fig, out / "metrics_by_run.png")


def plot_compare_recall(runs: list[Run], out: Path) -> None:
    colors = run_colors(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for run in runs:
        rows = [r for r in run.rows if r.gold]
        curves = [r.curve(run.depth) for r in rows]
        ks = np.arange(1, run.depth + 1)
        for ax, part in zip(axes, (0, 1), strict=True):
            ax.plot(ks, np.mean([c[part] for c in curves], axis=0), color=colors[run.name], linewidth=1.8,
                    label=f"{run.name} ({run.method})")  # fmt: skip
    for ax, ylabel in zip(axes, ("Recall@k", "Precision@k"), strict=True):
        style(ax, grid="both")
        ax.set_ylim(0, 1.04)
        ax.set_xlim(1, max(r.depth for r in runs))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("k (rank cut-off)")
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="lower right", fontsize=8.5)
    header(fig, f"Retrieval comparison on {runs[0].corpus.name}", "Mean over each run's questions.")
    fig.subplots_adjust(wspace=0.25)
    save(fig, out / "recall_precision_by_run.png")


def plot_compare_categories(runs: list[Run], out: Path) -> None:
    judged = all(r.judged for r in runs)
    metric, label = ("judge_correct", "Judge: correct") if judged else ("exact_match", "Exact match")
    categories = list(dict.fromkeys(c for run in runs for c in run.categories))
    panels = [(metric, label), ("recall_at_10", "Recall@10")]
    fig, axes = plt.subplots(1, 2, figsize=(1.2 * len(categories) * 2 + 4, 0.55 * len(runs) + 2.4))
    for ax, (key, title) in zip(axes, panels, strict=True):
        values = np.array(
            [[run.mean(key, run.by_category().get(c, [])) for c in ["Overall", *categories]] for run in runs]
        )
        values[:, 0] = [run.mean(key) for run in runs]
        _heatmap(ax, values, [run.name for run in runs], ["Overall", *categories])
        ax.axvline(0.5, color=INK, linewidth=1.2)
        ax.set_title(title, loc="left", fontsize=10)
    header(fig, f"Per-category comparison on {runs[0].corpus.name}", "Share of questions in each category.", room=0.15)
    fig.subplots_adjust(wspace=0.35)
    save(fig, out / "category_by_run.png")


def plot_compare_questions(runs: list[Run], out: Path) -> None:
    """Which questions each run got right: find the ones every method misses."""
    judged = all(r.judged for r in runs)
    ids = [q for q in dict.fromkeys(r.question.question_id for run in runs for r in run.rows)]
    lookup = [{r.question.question_id: r for r in run.rows} for run in runs]

    def outcome(i: int, qid: str) -> float:
        r = lookup[i].get(qid)
        if r is None:
            return np.nan
        if judged:
            return np.nan if r.correct is None else float(r.correct)
        return r.scores["exact_match"]

    grid = np.array([[outcome(i, q) for i in range(len(runs))] for q in ids])
    order = np.argsort(np.nansum(grid, axis=1), kind="stable")
    grid, ids = grid[order], [ids[i] for i in order]
    height = max(4, min(0.18 * len(ids) + 1.5, 40))
    fig, ax = plt.subplots(figsize=(2.0 * len(runs) + 4, height))
    from matplotlib.colors import ListedColormap  # noqa: PLC0415

    ax.imshow(grid, cmap=ListedColormap([CRITICAL, GOOD]), vmin=0, vmax=1, aspect="auto", interpolation="none")
    if len(ids) <= 120:
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, "–" if np.isnan(v) else ("✓" if v else "✗"), ha="center", va="center",
                    fontsize=7, color=SURFACE)  # fmt: skip
        ax.set_yticks(range(len(ids)), [q.split("::")[-1] for q in ids], fontsize=6.5, color=INK)
    else:
        ax.set_yticks([])
    ax.set_xticks(range(len(runs)), [f"{run.name}\n({run.method})" for run in runs], color=INK)
    ax.xaxis.set_ticks_position("top")
    ax.set_xticks(np.arange(-0.5, len(runs)), minor=True)
    ax.grid(which="minor", axis="x", color=SURFACE, linewidth=3)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.legend(
        handles=[Patch(color=GOOD, label="✓ correct"), Patch(color=CRITICAL, label="✗ incorrect")],
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=8.5,
    )
    missed = int((np.nansum(grid, axis=1) == 0).sum())
    what = "judge verdict" if judged else "exact match"
    header(fig, f"Per-question outcomes on {runs[0].corpus.name}",
           f"By {what}; questions every run missed are at the top ({missed}).", room=0.35)  # fmt: skip
    save(fig, out / "per_question_by_run.png")


def write_comparison_table(runs: list[Run], out: Path) -> None:
    path = out / "comparison.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "method", "category", "questions", *(k for k, _ in METRICS)])
        for run in runs:
            for name, rows in {"overall": run.rows, **run.by_category()}.items():
                writer.writerow(
                    [run.name, run.method, name, len(rows)]
                    + [
                        "" if k in JUDGE_METRICS and not run.judged else round(run.mean(k, rows), 4)
                        for k, _ in METRICS
                    ]
                )
    print(f"  wrote {path}")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def collect(inputs: list[Path]) -> list[Path]:
    """Expand folders to their *_judged.json reports, keeping the order given."""
    paths: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found = sorted(item.glob("*_judged.json"))
            if not found:
                print(f"no *_judged.json reports in {item}", file=sys.stderr)
            paths.extend(found)
        elif item.is_file():
            paths.append(item)
        else:
            raise SystemExit(f"no such file or folder: {item}")
    return list(dict.fromkeys(p.resolve() for p in paths))


def folder_names(paths: list[Path]) -> list[str]:
    """Name each output folder after its report; prefix the parent folder when two share a name."""
    stems = Counter(p.stem for p in paths)
    return [f"{p.parent.name}_{p.stem}" if stems[p.stem] > 1 else p.stem for p in paths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+", type=Path, help="report files, or folders of *_judged.json")
    parser.add_argument("--out-dir", type=Path, default=HERE, help="where report folders go (default: beside this script)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE.parent / "ri2-complete",
                        help="run_benchmark's --cache-dir: corpora and passage vectors")  # fmt: skip
    parser.add_argument("--article-ruling", type=Path, help="MultiHop-RAG rights record, as for run_benchmark")
    parser.add_argument("--no-umap", action="store_true", help="skip the embedding projection")
    parser.add_argument("--no-compare", action="store_true", help="skip the cross-report comparison")
    args = parser.parse_args()

    paths = collect(args.reports)
    if not paths:
        raise SystemExit("no reports to chart")
    corpora: dict[str, Corpus] = {}
    runs: list[Run] = []
    for path, name in zip(paths, folder_names(paths), strict=True):
        print(f"{name}: {path}")
        run = load_run(path, name, corpora, args)
        out = args.out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        if not run.judged:
            print("  note: report was not judged; judge charts fall back to exact match")
        plot_overview(run, out)
        plot_diagnostics(run, out)
        plot_recall_precision(run, out)
        plot_rank_distribution(run, out)
        plot_category_heatmap(run, out)
        if not args.no_umap:
            plot_umap(run, out, args.cache_dir)
        write_table(run, out)
        runs.append(run)

    if args.no_compare:
        return
    by_corpus: dict[str, list[Run]] = {}
    for run in runs:
        by_corpus.setdefault(run.corpus.name, []).append(run)
    for corpus_name, group in by_corpus.items():
        if len(group) < 2:
            continue
        if len(group) > len(SERIES):
            print(f"comparison on {corpus_name}: only the first {len(SERIES)} reports are compared")
            group = group[: len(SERIES)]
        out = args.out_dir / f"comparison_{corpus_name}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"comparison_{corpus_name}: {', '.join(r.name for r in group)}")
        plot_compare_metrics(group, out)
        plot_compare_recall(group, out)
        plot_compare_categories(group, out)
        plot_compare_questions(group, out)
        write_comparison_table(group, out)


if __name__ == "__main__":
    main()
