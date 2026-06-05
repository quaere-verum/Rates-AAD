#!/usr/bin/env python3
"""Generate compact figures for the LinkedIn-style PDF report."""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("docs/benchmark_artifacts")
OUT = ROOT / "figures"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0") or 0.0)
    except ValueError:
        return 0.0


def runtime_ms(row: dict[str, str]) -> float:
    for key in ("warm_median_ms", "prepared_median_ms", "cold_total_ms"):
        value = f(row, key)
        if value > 0.0:
            return value
    return 1000.0 * (f(row, "median_run_seconds") or f(row, "run_seconds"))


def method_key(method: str) -> str:
    text = method.lower()
    if "scalar" in text:
        return "scalar"
    if "avx2" in text or "compiled" in text:
        return "avx2"
    return text


def short_book(name: str) -> str:
    return {
        "ing_based": "Large synthetic 50k",
        "mixed_production_medium": "Mixed 10k",
        "mixed_production_csa_50k": "CSA 50k",
        "sparse_netting_50k": "Sparse 50k",
        "dense_netting_50k": "Dense 50k",
        "skewed_netting_50k": "Skewed 50k",
        "swaption_heavy_10k": "Swaption 10k",
        "bermudan_heavy_2k": "Bermudan 2.5k",
    }.get(name, name)


def method_label(method: str) -> str:
    text = method.lower()
    if "savine" in text:
        return "Savine\nmcParallelSimulAAD"
    if "bump" in text:
        return "central\nbump-and-revalue"
    if "scalar" in text:
        return "structure-aware\nscalar"
    if "avx2" in text:
        return "structure-aware\nAVX2 batch-4"
    return method


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def production_rows() -> dict[str, list[dict[str, str]]]:
    rows: dict[str, list[dict[str, str]]] = {}
    for path in (ROOT / "headline").glob("*.csv"):
        loaded = read_rows(path)
        if not loaded:
            continue
        rows[loaded[0]["book_name"]] = loaded
    return rows


def figure_production_runtime(rows_by_book: dict[str, list[dict[str, str]]]) -> None:
    books = ["ing_based", "mixed_production_medium"]
    labels = [short_book(book) for book in books]
    scalar = []
    avx2 = []
    for book in books:
        rows = rows_by_book[book]
        scalar.append(runtime_ms(next(row for row in rows if method_key(row["method"]) == "scalar")))
        avx2.append(runtime_ms(next(row for row in rows if method_key(row["method"]) == "avx2")))

    y = range(len(books))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.barh([v + 0.18 for v in y], scalar, height=0.32, label="compiled scalar", color="#9AA4B2")
    ax.barh([v - 0.18 for v in y], avx2, height=0.32, label="compiled AVX2 batch-4", color="#2F6FBB")
    ax.set_xscale("log")
    min_runtime = min([*scalar, *avx2])
    max_runtime = max([*scalar, *avx2])
    ax.set_xlim(min_runtime * 0.34, max_runtime * 1.75)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("runtime, ms (log scale)")
    ax.set_title("Production-shaped same-basis runtime")
    ax.legend(loc="lower right")
    ratio_x = min_runtime * 0.39
    for i, (s_val, a_val) in enumerate(zip(scalar, avx2)):
        ax.text(a_val * 1.07, i - 0.18, f"{a_val:,.0f} ms", va="center", fontsize=8)
        ax.text(s_val * 1.07, i + 0.18, f"{s_val:,.0f} ms", va="center", fontsize=8)
        ax.text(
            ratio_x,
            i,
            f"{s_val / a_val:.2f}x\nscalar/AVX2",
            va="center",
            ha="left",
            fontsize=8,
            color="#1F4E85",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#B7C7D8", "linewidth": 0.8},
        )
    fig.tight_layout()
    fig.savefig(OUT / "linkedin_production_runtime_log.png")
    plt.close(fig)


def figure_production_throughput(rows_by_book: dict[str, list[dict[str, str]]]) -> None:
    books = ["ing_based", "mixed_production_medium", "mixed_production_csa_50k"]
    values = []
    labels = []
    for book in books:
        row = next(row for row in rows_by_book[book] if method_key(row["method"]) == "avx2")
        labels.append(short_book(book))
        values.append(f(row, "path_trade_exposure_evals_per_second") / 1.0e9)

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    bars = ax.bar(labels, values, color=["#2F6FBB", "#2F6FBB", "#5B8C5A"])
    ax.set_ylabel("billion path-trade-date evals/sec")
    ax.set_title("AVX2 throughput, including normal generation")
    ax.set_ylim(0.0, max(values) * 1.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.04, f"{value:.2f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "linkedin_production_throughput.png")
    plt.close(fig)


def figure_small_method_runtime() -> None:
    rows = read_rows(ROOT / "validation" / "small_method_comparison.csv")
    order = ["Compiled AVX2", "Compiled scalar", "Savine", "bump"]

    def rank(row: dict[str, str]) -> int:
        method = row["method"].lower()
        if "avx2" in method:
            return 0
        if "scalar" in method:
            return 1
        if "savine" in method:
            return 2
        if "bump" in method:
            return 3
        return 99

    rows = sorted(rows, key=rank)
    labels = [method_label(row["method"]) for row in rows]
    values = [runtime_ms(row) for row in rows]
    colors = ["#2F6FBB", "#9AA4B2", "#6C8EBF", "#5B8C5A"]

    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    bars = ax.bar(labels, values, color=colors[: len(values)])
    ax.set_yscale("log")
    ax.set_ylabel("runtime, ms (log scale)")
    ax.set_title("Small validation book: runtime by method")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value * 1.18, f"{value:.3g} ms", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "linkedin_small_method_runtime.png")
    plt.close(fig)


def figure_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ax.axis("off")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)

    def wrap(text: str, width: int) -> str:
        return "\n".join(textwrap.wrap(text, width=width))

    def box(x: float, y: float, w: float, h: float, title: str, body: str, color: str = "#F4F6F8", chars: int = 26) -> None:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#5B6770", linewidth=1.1)
        ax.add_patch(rect)
        ax.text(x + 0.16, y + h - 0.24, title, fontsize=8.8, fontweight="bold", va="top")
        ax.text(x + 0.16, y + h - 0.68, wrap(body, chars), fontsize=6.9, va="top", linespacing=1.12)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#334E68"})
        if label:
            ax.text((x1 + x2) / 2.0, (y1 + y2) / 2.0 + 0.18, label, fontsize=8, ha="center", color="#334E68")

    box(0.40, 3.60, 2.10, 1.55, "Rates book", "swaps, swaptions, callable diagnostics, netting sets, CSA terms", "#EAF2FB", 22)
    box(2.90, 3.60, 2.35, 1.55, "Compile once", "flatten schedules and event topology; prepare AAD inputs", "#F4F6F8", 25)
    box(5.65, 3.60, 2.95, 1.55, "Event-time plan", "cashflow arrays, exposure dates, netting map, risk-factor layout, fixed AAD node/edge topology", "#EAF2FB", 27)
    box(9.10, 3.60, 2.55, 1.55, "Execution backends", "scalar reference path; AVX2 batch-4 hot path", "#E8F4EA", 25)
    box(12.20, 3.60, 2.45, 1.55, "xVA outputs", "EPE/ENE, CVA/DVA/BVA, quote-level Greeks", "#FFF4E5", 23)

    box(5.00, 1.25, 2.95, 1.25, "Thread workspaces", "path-local state and reductions reused across runs", "#F4F6F8", 29)
    box(8.85, 1.25, 3.20, 1.25, "Validation ladder", "scalar/AVX2 agreement, Savine small-book reference, finite differences", "#F4F6F8", 31)

    arrow(2.50, 4.38, 2.90, 4.38)
    arrow(5.25, 4.38, 5.65, 4.38)
    arrow(8.60, 4.38, 9.10, 4.38)
    arrow(11.65, 4.38, 12.20, 4.38)
    arrow(7.18, 3.60, 6.70, 2.50)
    arrow(7.95, 1.88, 9.10, 3.60)
    arrow(10.38, 3.60, 10.38, 2.50)

    ax.text(
        8.0,
        0.38,
        wrap('The structure-aware claim is about removing product and topology work from the Monte Carlo path loop; fixed graph shape is replayed across paths; no JIT code generation is used.', 112),
        ha="center",
        fontsize=7.7,
        color="#1F2933",
    )
    fig.tight_layout()
    fig.savefig(OUT / "linkedin_architecture.png")
    plt.close(fig)


def credibility_rows() -> list[dict[str, str]]:
    rows = []
    for path in (ROOT / "credibility").glob("*.csv"):
        loaded = read_rows(path)
        if loaded:
            rows.append(loaded[0])
    return sorted(rows, key=lambda row: runtime_ms(row))


def figure_credibility_runtime(rows: list[dict[str, str]]) -> None:
    labels = [short_book(row["book_name"]) for row in rows]
    values = [runtime_ms(row) for row in rows]
    colors = ["#2F6FBB" if row["book_name"] != "skewed_netting_50k" else "#C44E52" for row in rows]

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bars = ax.barh(labels, values, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel("median runtime, ms (log scale)")
    ax.set_title("Runtime across stress-test books")
    for bar, value in zip(bars, values):
        ax.text(value * 1.08, bar.get_y() + bar.get_height() / 2.0, f"{value:.1f} ms", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "linkedin_credibility_runtime_log.png")
    plt.close(fig)


def figure_netting_tail(rows: list[dict[str, str]]) -> None:
    selected = [row for row in rows if row["book_name"] in {"sparse_netting_50k", "dense_netting_50k", "skewed_netting_50k"}]
    selected.sort(key=lambda row: ["sparse_netting_50k", "dense_netting_50k", "skewed_netting_50k"].index(row["book_name"]))
    labels = [short_book(row["book_name"]) for row in selected]
    avg = [f(row, "avg_trades_per_netting_set") for row in selected]
    p95 = [f(row, "p95_trades_per_netting_set") for row in selected]
    max_v = [f(row, "max_trades_per_netting_set") for row in selected]
    compression = [f(row, "compression_ratio") for row in selected]

    x = list(range(len(selected)))
    width = 0.24
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.4, 1.0]})
    ax1.bar([v - width for v in x], avg, width=width, label="average", color="#9AA4B2")
    ax1.bar(x, p95, width=width, label="p95", color="#6C8EBF")
    ax1.bar([v + width for v in x], max_v, width=width, label="max", color="#C44E52")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("trades per netting set (log)")
    ax1.set_title("Tail concentration")
    ax1.legend(loc="upper left")

    bars = ax2.bar(labels, compression, color=["#2F6FBB", "#2F6FBB", "#C44E52"])
    ax2.set_ylim(0.0, max(compression) * 1.3)
    ax2.set_title("Compression ratio")
    ax2.set_ylabel("compressed / raw cashflows")
    ax2.tick_params(axis="x", rotation=18)
    for bar, value in zip(bars, compression):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "linkedin_netting_tail.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    prod = production_rows()
    cred = credibility_rows()
    figure_production_runtime(prod)
    figure_production_throughput(prod)
    figure_small_method_runtime()
    figure_architecture()
    figure_credibility_runtime(cred)
    figure_netting_tail(cred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
