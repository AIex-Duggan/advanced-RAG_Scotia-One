"""Chart the performance recorded in ``run_benchmark.py`` reports.

Give it one or more reports, or folders holding them: a folder contributes its
``*_scored.json`` reports (re-judged with a 0-100 score by
``python -m aieng.advanced_rag.evaluation.run_judge``) and any
``*_judged.json`` report that has no scored version. Each report gets a folder
named after the file, beside this script::

    visualisations/<report name>/
        overview.png            headline scores for the run
        diagnostic_matrices.png retrieval x judge and grounded x correct, 2x2 each
        recall_precision_at_k.png  recall@k and precision@k, overall and per category
        rank_distribution.png   where the gold passages landed in the ranking
        category_heatmap.png    every metric for every question category
        complexity_scores.png   0-100 score binned by how complex each question is
        umap_projection.png     passages and questions in embedding space
        per_question.csv        the table behind the charts, one row per question
        complexity.csv          the table behind complexity_scores.png

When two or more reports on the same corpus are given, a
``comparison_<corpus>/`` folder sets them side by side as well.

Complexity is binned three ways: by how many gold passages a question needs
(its hops), by how many distinct source documents those passages come from
(FINTRAC publications, Wikipedia articles), and by the corpus's own question
category. Bins with fewer than ``MIN_BIN`` questions merge into the bin below,
labelled ``n+``. The score is the judge's 0-100 ``score``; a report without
one shows the share judged correct (or exact match) on the same 0-100 scale.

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
#: are dropped for a report that was not judged, and the 0-100 judge score for
#: one judged before the score existed. Every metric is stored on a 0-1 scale;
#: the score is shown out of 100.
METRICS: tuple[tuple[str, str], ...] = (
    ("judge_score", "Judge score (0-100)"),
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
JUDGE_METRICS = {"judge_score", "judge_correct", "judge_grounded"}

#: Question-level scores copied into per_question.csv.
SCORE_FIELDS = (
    "generation_all_supports", "exact_match", "token_f1", "recall_at_5", "recall_at_10", "recall_at_20",
    "answered_with_valid_citations",
)  # fmt: skip

#: A complexity bin with fewer questions than this merges into the bin below.
MIN_BIN = 5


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
    documents: int = 0  # distinct source documents the gold passages come from

    @property
    def hops(self) -> int:
        """Gold passages the question needs: MuSiQue's hop count, FINTRAC's evidence count."""
        return len(self.gold)

    @property
    def score(self) -> int | None:
        """The judge's 0-100 score, or None without a verdict or a score."""
        return None if self.verdict is None else self.verdict.get("score")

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
    def scored(self) -> bool:
        """Whether the judge gave 0-100 scores (reports judged before the score existed did not)."""
        return any(r.score is not None for r in self.rows)

    def has(self, metric: str) -> bool:
        if metric == "judge_score":
            return self.scored
        return self.judged or metric not in JUDGE_METRICS

    @property
    def measure(self) -> str:
        """What complexity_value measures, for chart labels."""
        if self.scored:
            return "Judge score (0-100)"
        return "Judged correct (%)" if self.judged else "Exact match (%)"

    def complexity_value(self, row: Row) -> float:
        """A row's 0-100 quality: the judge's score, else correct or exact match x100.

        A failed run or a verdict without a score earns zero, as everywhere else.
        """
        if self.scored:
            return float(row.score or 0)
        if self.judged:
            return 100.0 * bool(row.correct)
        return 100.0 * row.scores["exact_match"]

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
        if metric == "judge_score":
            return (row.score or 0) / 100
        if metric == "judge_correct":
            return float(bool(row.correct))
        if metric == "judge_grounded":
            return float(bool(row.grounded))
        return row.scores[metric]

    def metrics(self) -> list[tuple[str, str]]:
        return [(k, label) for k, label in METRICS if self.has(k)]

    def mean(self, metric: str, rows: list[Row] | None = None) -> float:
        rows = self.rows if rows is None else rows
        return float(np.mean([self.value(r, metric) for r in rows])) if rows else float("nan")

    def by_category(self) -> dict[str, list[Row]]:
        return {c: [r for r in self.rows if r.question.category == c] for c in self.categories}


def source_document(passage_id: str, titles: dict[str, str]) -> str:
    """The document a passage belongs to.

    A three-part identifier names it (``fintrac::operation/dpms::015`` is
    publication ``operation/dpms``; its title is only the section's). Otherwise
    the passage title is the document, as for MuSiQue's Wikipedia articles.
    """
    parts = passage_id.split("::")
    return parts[1] if len(parts) >= 3 else titles.get(passage_id, passage_id)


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
    titles = {p.passage_id: p.title for p in corpus.passages}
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
                documents=len({source_document(g, titles) for g in gold}),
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


def fmt_metric(metric: str, value: float) -> str:
    """A metric's 0-1 value as shown: the judge score out of 100, the rest as a share."""
    if metric == "judge_score" and not np.isnan(value):
        return f"{value * 100:.0f}"
    return pct(value)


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
    for yi, v, (key, _) in zip(y, values, metrics, strict=True):
        ax.text(v + 0.012, yi, fmt_metric(key, v), va="center", ha="left", color=INK, fontsize=9)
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
    # Agents can return 40+ passages; past 20 ranks, label only 1 and every fifth.
    labels = [str(k) if depth <= 20 or k == 1 or k % 5 == 0 else "" for k in range(1, depth + 1)] + ["Not\nfound"]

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


def _heatmap(ax: plt.Axes, values: np.ndarray, rows: list[str], cols: list[str], keys: list[str] | None = None) -> Any:
    """Shade 0-1 values; ``keys`` names each column's metric for its number format."""
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            text = fmt_metric(keys[j], v) if keys else pct(v)
            ax.text(j, i, text, ha="center", va="center", fontsize=8.5,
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
    image = _heatmap(ax, values, names, [label for _, label in metrics], [k for k, _ in metrics])
    ax.axhline(0.5, color=INK, linewidth=1.2)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, format=matplotlib.ticker.PercentFormatter(1.0))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    header(fig, run.title, "Per-category heatmap. Share of questions; for 'Abstained', lower is usually better.")
    save(fig, out / "category_heatmap.png")


def count_bins(counts: list[int]) -> dict[int, str]:
    """Label each count, merging thin bins at the top into the bin below.

    Counts are binned as they are (1, 2, 3, ...) until a bin at the top holds
    fewer than ``MIN_BIN`` questions; that bin merges downwards and the merged
    bin reads ``2+``. At most four bins are kept, so a long tail ends in ``4+``.
    """
    sizes = Counter(counts)
    groups = [[value] for value in sorted(sizes)]
    while len(groups) > 1 and sum(sizes[v] for v in groups[-1]) < MIN_BIN:
        tail = groups.pop()
        groups[-1].extend(tail)
    while len(groups) > 4:
        tail = groups.pop()
        groups[-1].extend(tail)
    return {v: str(g[0]) if len(g) == 1 else f"{g[0]}+" for g in groups for v in g}


def complexity_binnings(rows: list[Row], categories: list[str]) -> list[tuple[str, list[tuple[str, set[str]]]]]:
    """The three ways questions are binned, each as ordered (label, question ids).

    Bins come from the questions themselves, so runs on one corpus share them.
    """
    unique = list({r.question.question_id: r for r in rows}.values())
    binnings: list[tuple[str, list[tuple[str, set[str]]]]] = []
    for title, count in (
        ("Gold passages needed (hops)", lambda r: r.hops),
        ("Source documents needed", lambda r: r.documents),
    ):
        labels = count_bins([count(r) for r in unique])
        ordered = list(dict.fromkeys(labels[c] for c in sorted(labels)))
        binnings.append(
            (title, [(lab, {r.question.question_id for r in unique if labels[count(r)] == lab}) for lab in ordered])
        )
    present = [c for c in categories if any(r.question.category == c for r in unique)]
    binnings.append(
        ("Question category", [(c, {r.question.question_id for r in unique if r.question.category == c}) for c in present])
    )
    return binnings


def bootstrap_ci(values: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    """95% percentile bootstrap interval for a mean, with a fixed seed so charts are stable."""
    if len(values) < 2:
        return (float(values.mean()), float(values.mean())) if len(values) else (np.nan, np.nan)
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def complexity_table(run: Run, binnings: list[tuple[str, list[tuple[str, set[str]]]]]) -> list[dict[str, Any]]:
    """Mean 0-100 quality per bin, with its interval and the share judged correct."""
    table = []
    for binning, bins in binnings:
        for label, ids in bins:
            rows = [r for r in run.rows if r.question.question_id in ids]
            values = np.array([run.complexity_value(r) for r in rows])
            low, high = bootstrap_ci(values)
            table.append(
                {
                    "run": run.name,
                    "method": run.method,
                    "binning": binning,
                    "bin": label,
                    "questions": len(rows),
                    "measure": run.measure,
                    "mean": round(float(values.mean()), 2) if len(values) else "",
                    "ci_low": round(low, 2),
                    "ci_high": round(high, 2),
                    "judged_correct_pct": round(100 * run.mean("judge_correct", rows), 1) if run.judged else "",
                }
            )
    return table


def write_complexity_table(table: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"  wrote {path}")


def _complexity_note(runs: list[Run]) -> str:
    note = f"Mean per bin with its 95% bootstrap interval. Bins under {MIN_BIN} questions merge into the bin below."
    if not all(run.scored for run in runs):
        note += " No 0-100 judge score in this report: run run_judge.py to add one."
    return note


def plot_complexity(run: Run, out: Path) -> None:
    """How quality changes as questions need more passages, more documents, or another kind of reasoning."""
    binnings = complexity_binnings(run.rows, run.categories)
    table = complexity_table(run, binnings)
    overall = float(np.mean([run.complexity_value(r) for r in run.rows]))
    rng = np.random.default_rng(1)
    widths = [max(len(bins), 2) for _, bins in binnings]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=True, gridspec_kw={"width_ratios": widths})
    for ax, (binning, bins) in zip(axes, binnings, strict=True):
        cells = [t for t in table if t["binning"] == binning]
        x = np.arange(len(bins))
        means = np.array([c["mean"] if c["mean"] != "" else np.nan for c in cells], dtype=float)
        ax.bar(x, means, width=0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=1, zorder=2)
        errors = np.array([[m - c["ci_low"], c["ci_high"] - m] for m, c in zip(means, cells, strict=True)]).T
        ax.errorbar(x, means, yerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
        for xi, (_, ids) in zip(x, bins, strict=True):
            values = [run.complexity_value(r) for r in run.rows if r.question.question_id in ids]
            jitter = rng.uniform(-0.17, 0.17, len(values))
            ax.scatter(xi + jitter, values, s=9, color=INK_2, alpha=0.45, linewidth=0, zorder=3)
        for xi, m, c in zip(x, means, cells, strict=True):
            if not np.isnan(m):
                ax.text(xi + 0.31, m, f"{m:.0f}", va="center", ha="left", fontsize=9, color=INK, fontweight="bold")
        ax.axhline(overall, color=AXIS, linewidth=1, zorder=1)
        ax.set_xticks(x, [f"{label}\nn={c['questions']}" for (label, _), c in zip(bins, cells, strict=True)], color=INK)
        ax.set_xlim(-0.6, len(bins) - 0.4)
        ax.set_title(binning, loc="left", fontsize=10)
        style(ax, grid="y")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel(run.measure)
    axes[-1].text(1.0, overall, f" all\n {overall:.0f}", transform=axes[-1].get_yaxis_transform(),
                  va="center", ha="left", fontsize=8, color=INK_2)  # fmt: skip
    header(fig, run.title, f"{run.measure} by question complexity; dots are single questions. "
           + _complexity_note([run]), room=0.25)  # fmt: skip
    fig.subplots_adjust(wspace=0.12)
    save(fig, out / "complexity_scores.png")
    write_complexity_table(table, out / "complexity.csv")


def plot_compare_complexity(runs: list[Run], out: Path) -> None:
    """Each run's 0-100 quality per complexity bin, side by side."""
    rows = [r for run in runs for r in run.rows]
    categories = list(dict.fromkeys(c for run in runs for c in run.categories))
    binnings = complexity_binnings(rows, categories)
    tables = {run.name: complexity_table(run, binnings) for run in runs}
    colors = run_colors(runs)
    measures = {run.measure for run in runs}
    measure = measures.pop() if len(measures) == 1 else "Score (0-100; see complexity_by_run.csv)"
    widths = [max(len(bins), 2) for _, bins in binnings]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), sharey=True, gridspec_kw={"width_ratios": widths})
    band = 0.8 / len(runs)
    for ax, (binning, bins) in zip(axes, binnings, strict=True):
        x = np.arange(len(bins))
        for i, run in enumerate(runs):
            cells = [t for t in tables[run.name] if t["binning"] == binning]
            means = np.array([c["mean"] if c["mean"] != "" else np.nan for c in cells], dtype=float)
            offset = -0.4 + band * (i + 0.5)
            ax.bar(x + offset, means, width=band * 0.85, color=colors[run.name], edgecolor=SURFACE, linewidth=1,
                   label=run_label(run), zorder=2)  # fmt: skip
            errors = np.array([[m - c["ci_low"], c["ci_high"] - m] for m, c in zip(means, cells, strict=True)]).T
            ax.errorbar(x + offset, means, yerr=errors, fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2, zorder=3)
        sizes = [len(ids) for _, ids in bins]
        ax.set_xticks(x, [f"{label}\nn={n}" for (label, _), n in zip(bins, sizes, strict=True)], color=INK)
        ax.set_xlim(-0.6, len(bins) - 0.4)
        ax.set_title(binning, loc="left", fontsize=10)
        style(ax, grid="y")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel(measure)
    columns = min(len(runs), 5)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=columns, fontsize=8.5)
    legend_rows = -(-len(runs) // columns)
    header(fig, f"Complexity comparison on {runs[0].corpus.name}", _complexity_note(runs),
           room=0.45 + 0.25 * (legend_rows - 1))  # fmt: skip
    fig.subplots_adjust(wspace=0.12)
    save(fig, out / "complexity_by_run.png")
    write_complexity_table([t for run in runs for t in tables[run.name]], out / "complexity_by_run.csv")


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
        "judge_score", "judge_correct", "judge_grounded", "judge_abstained", "judge_reason", "retrieval_quadrant",
        "gold_passages", "source_documents", "first_gold_rank", "gold_ranks", *SCORE_FIELDS,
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
                    "judge_score": "" if r.score is None else r.score,
                    "judge_correct": "" if r.verdict is None else r.verdict["correct"],
                    "judge_grounded": "" if r.verdict is None else r.verdict["grounded"],
                    "judge_abstained": "" if r.verdict is None else r.verdict["abstained"],
                    "judge_reason": "" if r.verdict is None else r.verdict.get("reason", ""),
                    "retrieval_quadrant": quadrant.replace("\n", " "),
                    "gold_passages": r.hops,
                    "source_documents": r.documents,
                    "first_gold_rank": r.first_gold_rank or "",
                    "gold_ranks": " ".join(str(r.gold_ranks.get(g, "-")) for g in r.gold),
                    **{k: r.scores[k] for k in SCORE_FIELDS},
                }
            )
    print(f"  wrote {path}")


# --------------------------------------------------------------------------
# Comparison across reports on one corpus
# --------------------------------------------------------------------------
def run_colors(runs: list[Run]) -> dict[str, str]:
    return {run.name: SERIES[i % len(SERIES)] for i, run in enumerate(runs)}


def run_label(run: Run, sep: str = " ") -> str:
    """A run's name, with its method added only when the name does not already say it."""
    return run.name if run.method in run.name else f"{run.name}{sep}({run.method})"


def plot_compare_metrics(runs: list[Run], out: Path) -> None:
    metrics = [(k, label) for k, label in METRICS if all(run.has(k) for run in runs)]
    colors = run_colors(runs)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(metrics) * len(runs) + 1.8))
    band = 0.8 / len(runs)
    y = np.arange(len(metrics))[::-1]
    for i, run in enumerate(runs):
        values = [run.mean(k) for k, _ in metrics]
        ax.barh(y + 0.4 - band * (i + 0.5), values, height=band * 0.85, color=colors[run.name],
                edgecolor=SURFACE, linewidth=1, label=run_label(run))  # fmt: skip
    ax.set_yticks(y, [label for _, label in metrics], color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, grid="x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(runs), 5), fontsize=8.5)
    note = "Exact values in comparison.csv."
    if any(k == "judge_score" for k, _ in metrics):
        note = "Judge score shown /100 on the same axis. " + note
    header(fig, f"Method comparison on {runs[0].corpus.name}", note)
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
                    label=run_label(run))  # fmt: skip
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
    ax.set_xticks(range(len(runs)), [run_label(run, "\n") for run in runs], color=INK)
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
                    + [round(run.mean(k, rows), 4) if run.has(k) else "" for k, _ in METRICS]
                )
    print(f"  wrote {path}")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def collect(inputs: list[Path]) -> list[Path]:
    """Expand folders to their reports, keeping the order given.

    A folder contributes each ``*_scored.json`` report and each
    ``*_judged.json`` report without a scored version beside it, since a scored
    report holds the same answers re-judged.
    """
    paths: list[Path] = []
    for item in inputs:
        if item.is_dir():
            scored = {p.name.replace("_scored", "_judged") for p in item.glob("*_scored.json")}
            found = sorted(
                [*item.glob("*_scored.json"), *(p for p in item.glob("*_judged.json") if p.name not in scored)],
                key=lambda p: p.name.replace("_scored", "_judged"),
            )
            if not found:
                print(f"no *_judged.json or *_scored.json reports in {item}", file=sys.stderr)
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
    parser.add_argument("reports", nargs="+", type=Path, help="report files, or folders of *_scored/*_judged.json")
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
        plot_complexity(run, out)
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
        plot_compare_complexity(group, out)
        plot_compare_questions(group, out)
        write_comparison_table(group, out)


if __name__ == "__main__":
    main()
