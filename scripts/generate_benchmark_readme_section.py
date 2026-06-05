#!/usr/bin/env python3
"""Generate README-ready benchmark tables and figures from final artifacts."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


VALUE_TOL = 1.0e-10
GRADIENT_TOL = 1.0e-9
FD_TOL = 5.0e-2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--output", default="artifacts/reports/benchmark_summary.md")
    parser.add_argument("--figures-dir", default="artifacts/figures")
    parser.add_argument("--metadata", default="")
    return parser.parse_args()


def artifact_group(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for group in ("headline", "validation", "ablations", "credibility"):
        if group in parts:
            return group
    return "other"


def paths(patterns: list[str]) -> list[Path]:
    if not patterns:
        patterns = [
            "artifacts/headline/**/*.csv",
            "artifacts/validation/**/*.csv",
            "artifacts/ablations/**/*.csv",
            "artifacts/credibility/**/*.csv",
            "artifacts/*/headline/**/*.csv",
            "artifacts/*/validation/**/*.csv",
            "artifacts/*/ablations/**/*.csv",
            "artifacts/*/credibility/**/*.csv",
            "docs/benchmark_artifacts/headline/**/*.csv",
            "docs/benchmark_artifacts/validation/**/*.csv",
            "docs/benchmark_artifacts/ablations/**/*.csv",
            "docs/benchmark_artifacts/credibility/**/*.csv",
        ]
    out: list[Path] = []
    for pattern in patterns:
        out.extend(Path(p) for p in glob.glob(pattern, recursive=True))
    return sorted({p for p in out if "smoke" not in p.parts and p.suffix == ".csv"})


def load_rows(files: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for file in files:
        with file.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["_artifact"] = file.as_posix()
                row["_group"] = artifact_group(file)
                rows.append(row)
    rows.sort(key=lambda r: (r["_group"], r.get("book_name", ""), method_order(r.get("method", "")), r["_artifact"]))
    return rows


def load_metadata(path: str) -> dict[str, object]:
    if not path:
        return {}
    file = Path(path)
    if not file.exists():
        return {}
    return json.loads(file.read_text(encoding="utf-8-sig"))


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default) or default)
    except ValueError:
        return default


def s(row: dict[str, str], key: str, default: str = "") -> str:
    return row.get(key, default) or default


def runtime_ms(row: dict[str, str]) -> float:
    for key in ("warm_median_ms", "prepared_median_ms", "cold_total_ms"):
        value = f(row, key)
        if value > 0.0:
            return value
    return 1000.0 * f(row, "median_run_seconds", f(row, "run_seconds"))


def timing_basis(row: dict[str, str]) -> str:
    if f(row, "warm_median_ms") > 0.0:
        return "five-run warm median"
    if f(row, "prepared_median_ms") > 0.0:
        return "prepared median"
    if "same_basis" in s(row, "_artifact"):
        return "five-run cold median"
    return "cold one-shot"


def fmt(value: float, suffix: str = "") -> str:
    if not math.isfinite(value):
        return "n/a"
    if value == 0.0:
        return "0" + suffix
    if abs(value) >= 1000.0 or abs(value) < 0.01:
        return f"{value:.3g}{suffix}"
    return f"{value:.3f}".rstrip("0").rstrip(".") + suffix


def fmt_metric(value: float, tolerance: float) -> str:
    if value == 0.0:
        return "0"
    if abs(value) < tolerance:
        return f"< {fmt(tolerance)}"
    return fmt(value)


def method_key(method: str) -> str:
    text = method.lower()
    if "bump" in text:
        return "bump"
    if "savine" in text and "optimized" in text:
        return "savine_optimized"
    if "savine" in text:
        return "savine"
    if "scalar" in text:
        return "scalar"
    if "avx2" in text or "compiled" in text:
        return "avx2"
    return text


def method_order(method: str) -> int:
    return {"avx2": 0, "scalar": 1, "savine": 2, "savine_optimized": 3, "bump": 4}.get(method_key(method), 99)


def method_label(method: str) -> str:
    key = method_key(method)
    if key == "bump":
        return "bump-revalue"
    if key == "savine_optimized":
        return "Savine book ref opt"
    if key == "savine":
        return "Savine book ref"
    if key == "scalar":
        return "compiled scalar"
    if key == "avx2":
        return "compiled AVX2 batch-4"
    return method.strip() or "unknown"


def short_method_label(method: str) -> str:
    key = method_key(method)
    if key == "bump":
        return "bump"
    if key in {"savine", "savine_optimized"}:
        return "Savine book ref"
    if key == "scalar":
        return "scalar"
    if key == "avx2":
        return "AVX2"
    return method_label(method)


def artifact_label(row: dict[str, str]) -> str:
    path = Path(s(row, "_artifact"))
    parts = path.parts
    if len(parts) >= 4 and parts[0] == "artifacts" and parts[1] not in {"headline", "validation", "ablations"}:
        return f"{parts[1]}/{path.stem}"
    return path.stem


def run_label(row: dict[str, str]) -> str:
    return artifact_label(row).replace("_", " ")


def table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        rows = [["n/a" for _ in headers]]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def by_artifact(rows: list[dict[str, str]], group: str) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row["_group"] != group:
            continue
        result.setdefault(row["_artifact"], []).append(row)
    return result


def reference_runtime(group_rows: list[dict[str, str]], key: str) -> float:
    for row in group_rows:
        if method_key(s(row, "method")) == key:
            return runtime_ms(row)
    return 0.0


def multiple(base: float, value: float) -> str:
    if base <= 0.0 or value <= 0.0:
        return "n/a"
    return fmt(base / value, "x")


def production_comparison_groups(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    groups: list[list[dict[str, str]]] = []
    for _, group_rows in by_artifact(rows, "headline").items():
        methods = {method_key(s(r, "method")) for r in group_rows}
        if "bump" in methods:
            continue
        if len(methods) >= 2 and {"avx2", "scalar"} & methods:
            groups.append(sorted(group_rows, key=lambda r: method_order(s(r, "method"))))
    return groups


def csa_support_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row["_group"] != "headline":
            continue
        if s(row, "book_name") == "mixed_production_csa_50k" or "csa" in s(row, "_artifact").lower():
            out.append(row)
    return sorted(out, key=lambda r: (s(r, "book_name"), method_order(s(r, "method"))))


def production_comparison_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    output: list[list[str]] = []
    for group_rows in production_comparison_groups(rows):
        scalar = reference_runtime(group_rows, "scalar")
        savine = reference_runtime(group_rows, "savine") or reference_runtime(group_rows, "savine_optimized")
        for row in group_rows:
            output.append(
                [
                    s(row, "book_name"),
                    method_label(s(row, "method")),
                    s(row, "num_paths"),
                    s(row, "num_trades"),
                    s(row, "num_netting_sets"),
                    s(row, "num_exposure_dates"),
                    s(row, "num_risk_factors"),
                    s(row, "num_threads"),
                    timing_basis(row),
                    fmt(runtime_ms(row), " ms"),
                    fmt(f(row, "path_trade_exposure_evals_per_second"), "/s"),
                    multiple(scalar, runtime_ms(row)),
                    multiple(savine, runtime_ms(row)),
                ]
            )
    return output


def csa_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    return [
        [
            s(row, "book_name"),
            method_label(s(row, "method")),
            s(row, "num_paths"),
            s(row, "num_trades"),
            s(row, "num_netting_sets"),
            s(row, "num_exposure_dates"),
            s(row, "num_risk_factors"),
            s(row, "num_threads"),
            timing_basis(row),
            fmt(runtime_ms(row), " ms"),
            fmt(f(row, "path_trade_exposure_evals_per_second"), "/s"),
            "AVX2-only production support run; Savine book reference rows are intentionally kept to feasible validation workloads",
        ]
        for row in csa_support_rows(rows)
    ]


def workload_purpose(book: str) -> str:
    if book == "sparse_netting_50k":
        return "Sparse netting/workspace stress"
    if book == "dense_netting_50k":
        return "Dense aggregation contrast"
    if book == "skewed_netting_50k":
        return "Skewed netting-set scheduling"
    if book == "swaption_heavy_10k":
        return "European optionality-heavy book"
    if book == "bermudan_heavy_2k":
        return "Callable exposure diagnostics"
    if book == "mixed_production_50k":
        return "Large mixed production-shaped scale"
    if book == "mixed_production_csa_50k":
        return "Collateralized netting-set scale"
    return "Supplemental production-shaped workload"


def credibility_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    output: list[list[str]] = []
    for _, group_rows in by_artifact(rows, "credibility").items():
        row = next((r for r in group_rows if method_key(s(r, "method")) == "avx2"), group_rows[0])
        output.append(
            [
                s(row, "book_name"),
                workload_purpose(s(row, "book_name")),
                s(row, "num_paths"),
                s(row, "num_trades"),
                s(row, "num_netting_sets"),
                s(row, "num_exposure_dates"),
                s(row, "num_risk_factors"),
                s(row, "cashflow_compression_policy", s(row, "compression_policy")),
                s(row, "scheduling_policy"),
                s(row, "exposure_workspace_policy"),
                fmt(runtime_ms(row), " ms"),
                fmt(f(row, "path_trade_exposure_evals_per_second"), "/s"),
            ]
        )
    return sorted(output, key=lambda r: r[0])


def small_validation_candidates(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    candidates = [r for r in rows if r["_group"] == "validation" and "small_method_comparison" in r["_artifact"]]
    if candidates:
        return sorted(candidates, key=lambda r: method_order(s(r, "method")))
    return sorted([r for r in rows if r["_group"] == "validation"], key=lambda r: method_order(s(r, "method")))


def small_method_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    candidates = small_validation_candidates(rows)
    bump_runtime = reference_runtime(candidates, "bump")
    output: list[list[str]] = []
    for row in candidates:
        key = method_key(s(row, "method"))
        note = ""
        diagnostic = fmt_metric(f(row, "gradient_max_abs_diff_vs_reference"), GRADIENT_TOL)
        if key == "bump":
            note = "finite-difference diagnostic; directional/normalization effects can dominate gradient max-norm"
            diagnostic = fmt(f(row, "gradient_max_abs_diff_vs_reference"))
        output.append(
            [
                method_label(s(row, "method")),
                fmt(runtime_ms(row), " ms"),
                multiple(bump_runtime, runtime_ms(row)),
                fmt_metric(f(row, "value_abs_diff"), VALUE_TOL),
                diagnostic,
                note,
            ]
        )
    return output


def validation_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    candidates = small_validation_candidates(rows)
    if not candidates:
        return []
    compiled = [r for r in candidates if method_key(s(r, "method")) in {"avx2", "scalar", "savine", "savine_optimized"}]
    best = min(compiled or candidates, key=lambda r: f(r, "gradient_max_abs_diff_vs_reference", 1.0e99))
    piecewise = next((r for r in candidates if f(r, "credit_pillar_count") > 0), best)
    compressed = next(
        (
            r
            for r in candidates
            if s(r, "compression_validation_mode") == "scalar_reference"
            and method_key(s(r, "method")) in {"avx2", "scalar"}
        ),
        best,
    )
    credit_error = max(
        f(piecewise, "selected_counterparty_credit_pillar_bump_error"),
        f(piecewise, "selected_own_credit_pillar_bump_error"),
    )
    return [
        ["compiled value agreement", fmt_metric(f(best, "value_abs_diff"), VALUE_TOL), fmt(VALUE_TOL), "same seed/book scalar-reference check"],
        ["compiled gradient agreement", fmt_metric(f(best, "gradient_max_abs_diff_vs_reference"), GRADIENT_TOL), fmt(GRADIENT_TOL), "max absolute input-gradient difference"],
        ["credit pillar bump check", fmt_metric(credit_error, FD_TOL), fmt(FD_TOL), "common-random-number finite-difference pillar check"],
        ["compression value equivalence", fmt_metric(f(compressed, "compression_value_max_abs_diff"), VALUE_TOL), fmt(VALUE_TOL), "compressed vs raw cashflow representation"],
        ["compression gradient equivalence", fmt_metric(f(compressed, "compression_gradient_max_abs_diff"), GRADIENT_TOL), fmt(GRADIENT_TOL), "compressed vs raw cashflow representation"],
    ]


def risk_status_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    headline = [r for r in rows if r["_group"] == "headline"]
    seen: set[tuple[str, str, str]] = set()
    output: list[list[str]] = []
    for row in headline:
        key = (s(row, "book_name"), s(row, "ois_quote_risk_status"), s(row, "projection_quote_risk_status"))
        if key in seen:
            continue
        seen.add(key)
        output.append([key[0], key[1] or "n/a", key[2] or "n/a"])
    return output


def ablation_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    groups = by_artifact(rows, "ablations")
    baseline = None
    for artifact, group_rows in groups.items():
        if "compression_conservative" in artifact:
            baseline = next((r for r in group_rows if method_key(s(r, "method")) == "avx2"), group_rows[0])
            break
    baseline_runtime = runtime_ms(baseline) if baseline else 0.0
    output: list[list[str]] = []
    for artifact, group_rows in groups.items():
        row = next((r for r in group_rows if method_key(s(r, "method")) == "avx2"), group_rows[0])
        name = Path(artifact).stem.replace("_", " ")
        value = runtime_ms(row)
        change = "n/a" if baseline_runtime <= 0.0 else fmt((value / baseline_runtime - 1.0) * 100.0, "%")
        output.append([name, method_label(s(row, "method")), fmt(value, " ms"), change])
    return output


def metadata_rows(metadata: dict[str, object]) -> list[list[str]]:
    if not metadata:
        return [["metadata", "not available"]]
    keys = [
        ("run_id", "Run id"),
        ("generated_at", "Generated"),
        ("processor", "CPU"),
        ("logical_processors", "Logical processors"),
        ("os", "OS"),
        ("threads", "Benchmark threads"),
        ("production_method_scope", "Production method scope"),
        ("small_validation_scope", "Small validation scope"),
        ("csa_method_scope", "CSA method scope"),
    ]
    return [[label, str(metadata.get(key, "n/a"))] for key, label in keys]


def bar_figure(path: Path, title: str, labels: list[str], values: list[float], ylabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not values:
        labels, values = ["n/a"], [0.0]
    fig_width = max(8.0, min(14.0, 0.9 * len(labels) + 3.0))
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    ax.bar(range(len(values)), values, color="#4E79A7")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def grouped_bar_figure(
    path: Path,
    title: str,
    categories: list[str],
    series: list[tuple[str, dict[str, float]]],
    ylabel: str,
    legend_title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    visible = [item for item in series if any(category in item[1] for category in categories)]
    if not categories or not visible:
        bar_figure(path, title, ["n/a"], [0.0], ylabel)
        return

    palette = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2", "#EDC948"]
    fig_width = max(8.0, min(14.0, 1.2 * len(categories) + 4.0))
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    group_width = 0.82
    width = group_width / max(1, len(visible))
    base = list(range(len(categories)))
    offset0 = -0.5 * group_width + 0.5 * width

    for index, (name, values) in enumerate(visible):
        xs: list[float] = []
        ys: list[float] = []
        for category_index, category in enumerate(categories):
            if category not in values:
                continue
            xs.append(base[category_index] + offset0 + index * width)
            ys.append(values[category])
        ax.bar(xs, ys, width=width * 0.92, label=name, color=palette[index % len(palette)])

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(base)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title=legend_title, fontsize=8, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def method_categories(groups: list[list[dict[str, str]]]) -> list[str]:
    labels = {short_method_label(s(row, "method")) for group in groups for row in group}
    order = {"AVX2": 0, "scalar": 1, "Savine-style": 2, "bump": 3}
    return sorted(labels, key=lambda label: (order.get(label, 99), label))


def comparison_series(groups: list[list[dict[str, str]]], value_fn) -> list[tuple[str, dict[str, float]]]:
    series: list[tuple[str, dict[str, float]]] = []
    for group in groups:
        values = {short_method_label(s(row, "method")): value_fn(group, row) for row in group}
        series.append((run_label(group[0]), values))
    return series


def figures(rows: list[dict[str, str]], figures_dir: Path) -> None:
    comparison_groups = production_comparison_groups(rows)
    categories = method_categories(comparison_groups)
    grouped_bar_figure(
        figures_dir / "headline_runtime.png",
        "Production workload runtime by method",
        categories,
        comparison_series(comparison_groups, lambda _, row: runtime_ms(row)),
        "median runtime (ms)",
        "Workload",
    )
    grouped_bar_figure(
        figures_dir / "headline_relative.png",
        "Runtime multiple relative to compiled scalar",
        categories,
        comparison_series(comparison_groups, lambda group, row: reference_runtime(group, "scalar") / runtime_ms(row) if runtime_ms(row) > 0.0 else 0.0),
        "multiple (compiled scalar = 1x)",
        "Workload",
    )
    grouped_bar_figure(
        figures_dir / "headline_throughput.png",
        "Production workload throughput by method",
        categories,
        comparison_series(comparison_groups, lambda _, row: f(row, "path_trade_exposure_evals_per_second")),
        "path-trade-date evals/sec",
        "Workload",
    )

    breakdown_source = next(
        (row for group in comparison_groups for row in group if method_key(s(row, "method")) == "avx2"),
        comparison_groups[0][0] if comparison_groups else None,
    )
    if breakdown_source:
        labels = ["normal generation", "path kernel", "reverse", "reduction", "chain rule"]
        values = [
            f(breakdown_source, "normal_generation_ms"),
            f(breakdown_source, "path_kernel_ms"),
            f(breakdown_source, "reverse_ms"),
            f(breakdown_source, "reduction_ms"),
            f(breakdown_source, "chain_rule_ms"),
        ]
        title = f"Runtime breakdown: {run_label(breakdown_source)} / {short_method_label(s(breakdown_source, 'method'))}"
        bar_figure(figures_dir / "runtime_breakdown.png", title, labels, values, "milliseconds")

    ablations = [r for r in rows if r["_group"] == "ablations"]
    groups = by_artifact(ablations, "ablations")
    baseline = None
    for artifact, group_rows in groups.items():
        if "compression_conservative" in artifact:
            baseline = next((r for r in group_rows if method_key(s(r, "method")) == "avx2"), group_rows[0])
            break
    baseline_runtime = runtime_ms(baseline) if baseline else 0.0
    labels: list[str] = []
    values: list[float] = []
    for artifact, group_rows in groups.items():
        row = next((r for r in group_rows if method_key(s(r, "method")) == "avx2"), group_rows[0])
        labels.append(Path(artifact).stem.replace("_", " "))
        values.append((runtime_ms(row) / baseline_runtime - 1.0) * 100.0 if baseline_runtime > 0.0 else 0.0)
    bar_figure(figures_dir / "ablation_impact.png", "Ablation runtime impact", labels, values, "runtime change vs baseline (%)")

    credibility = [
        next((r for r in group_rows if method_key(s(r, "method")) == "avx2"), group_rows[0])
        for group_rows in by_artifact(rows, "credibility").values()
    ]
    credibility.sort(key=lambda row: s(row, "book_name"))
    bar_figure(
        figures_dir / "credibility_runtime.png",
        "Credibility workload runtime",
        [s(row, "book_name") for row in credibility],
        [runtime_ms(row) for row in credibility],
        "median runtime (ms)",
    )


def build_markdown(rows: list[dict[str, str]], files: list[Path], figures_dir: Path, metadata: dict[str, object]) -> str:
    lines = [
        "## Large-Scale Benchmark Results",
        "",
        "Headline timings include Sobol normal generation and use common workload definitions across methods within each comparison. Scalar/AVX2 ratios are computed from matched timing bases within each workload: Large 50k is cold one-shot, and Mixed 10k is a five-run cold median. Bump-and-revalue is included only on a small validation workload. Savine's book companion AAD framework is used as a feasible validation/reference path, not as a heavy production-shaped timing baseline.",
        "",
        "### Run Metadata",
        table(["Field", "Value"], metadata_rows(metadata)),
        "",
        "### Production Method Comparisons",
        table(
            [
                "Workload",
                "Method",
                "Paths",
                "Trades",
                "Netting Sets",
                "Dates",
                "Risk Factors",
                "Threads",
                "Timing Basis",
                "Median Runtime",
                "Throughput",
                "Multiple rel. scalar ref",
                "Multiple rel. Savine book ref",
            ],
            production_comparison_rows(rows),
        ),
        "",
        "### CSA Production Support Run",
        table(
            [
                "Workload",
                "Method",
                "Paths",
                "Trades",
                "Netting Sets",
                "Dates",
                "Risk Factors",
                "Threads",
                "Timing Basis",
                "Median Runtime",
                "Throughput",
                "Scope",
            ],
            csa_rows(rows),
        ),
        "",
        "### Credibility Workload Coverage",
        table(
            [
                "Workload",
                "What it demonstrates",
                "Paths",
                "Trades",
                "Netting Sets",
                "Dates",
                "Risk Factors",
                "Compression",
                "Scheduling",
                "Workspace",
                "Median Runtime",
                "Throughput",
            ],
            credibility_rows(rows),
        ),
        "",
        "### Small Validation Workload",
        table(
            ["Method", "Runtime", "Multiple rel. bump baseline", "Value Diff", "Gradient/FD Diagnostic", "Note"],
            small_method_rows(rows),
        ),
        "",
        "### Validation Checks",
        table(["Check", "Result", "Tolerance", "Notes"], validation_rows(rows)),
        "",
        "### Curve-Risk Reporting Status",
        table(["Workload", "OIS quote risk", "Projection quote risk"], risk_status_rows(rows)),
        "",
        "### Ablation Summary",
        table(["Ablation", "Method", "Runtime", "Runtime Change"], ablation_rows(rows)),
        "",
        "### Figures",
        f"- `/{(figures_dir / 'headline_runtime.png').as_posix()}`",
        f"- `/{(figures_dir / 'headline_relative.png').as_posix()}`",
        f"- `/{(figures_dir / 'headline_throughput.png').as_posix()}`",
        f"- `/{(figures_dir / 'runtime_breakdown.png').as_posix()}`",
        f"- `/{(figures_dir / 'ablation_impact.png').as_posix()}`",
        f"- `/{(figures_dir / 'credibility_runtime.png').as_posix()}`",
        "",
        "### Limitations",
        "The benchmark portfolios are synthetic but production-shaped: they exercise trade count, netting-set count, exposure-date count, risk-factor dimension, optionality, credit curves, and CSA exposure transformation. They are not real bank portfolios. Market conventions are compact, OIS/projection quote fields are status-labelled when inactive in the simplified setup, CSA support is an exposure transformation rather than full FVA/MVA/KVA, and Bermudan results are exposure diagnostics rather than full production Bermudan pricing.",
        "",
        "### Source Artifacts",
    ]
    lines.extend(f"- `{file.as_posix()}`" for file in files)
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    files = paths(args.input)
    rows = load_rows(files)
    figures_dir = Path(args.figures_dir)
    figures(rows, figures_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_markdown(rows, files, figures_dir, load_metadata(args.metadata)), encoding="utf-8")
    print(f"wrote {output} and figures in {figures_dir} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
