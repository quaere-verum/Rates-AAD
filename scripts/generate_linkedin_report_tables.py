#!/usr/bin/env python3
"""Generate LaTeX snippets for the LinkedIn PDF report from benchmark artifacts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path("docs/benchmark_artifacts")
REPORTS = ROOT / "reports"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_artifact_stem"] = path.stem
    return rows


def f(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0") or 0.0)
    except ValueError:
        return 0.0


def tex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def method_key(method: str) -> str:
    text = method.lower()
    if "savine" in text:
        return "savine"
    if "scalar" in text:
        return "scalar"
    if "avx2" in text or "compiled" in text:
        return "avx2"
    return text


def method_label(method: str) -> str:
    key = method_key(method)
    if key == "scalar":
        return "scalar"
    if key == "avx2":
        return "AVX2 batch-4"
    if key == "savine":
        return r"Savine book \texttt{mcParallelSimulAAD}"
    return tex(method)


def book_label(book: str) -> str:
    return {
        "ing_based": "Large synthetic 50k",
        "mixed_production_medium": "Mixed 10k",
        "mixed_production_csa_50k": "CSA 50k",
    }.get(book, book)


def runtime_ms(row: dict[str, str]) -> float:
    for key in ("warm_median_ms", "prepared_median_ms", "cold_total_ms"):
        value = f(row, key)
        if value > 0.0:
            return value
    return 1000.0 * (f(row, "median_run_seconds") or f(row, "run_seconds"))


def timing_basis(row: dict[str, str]) -> str:
    if f(row, "warm_median_ms") > 0.0 or f(row, "prepared_median_ms") > 0.0:
        return "five-run warm median"
    if "same_basis" in row.get("_artifact_stem", ""):
        return "five-run cold median"
    if f(row, "cold_total_ms") > 0.0:
        return "cold one-shot"
    return "single run"


def fmt_ms(value: float) -> str:
    if value >= 1000.0:
        return f"{value:,.0f} ms"
    if value >= 10.0:
        return f"{value:.1f} ms"
    return f"{value:.3g} ms"


def fmt_throughput(row: dict[str, str]) -> str:
    value = f(row, "path_trade_exposure_evals_per_second")
    if value <= 0.0:
        return "--"
    return rf"${value / 1.0e9:.2f}\times10^9$/s"


def fmt_ratio(value: float) -> str:
    return f"{value:.2f}x"


def fmt_sci_tex(value: float, digits: int = 1) -> str:
    if value == 0.0:
        return "$0$"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0**exponent)
    return rf"${mantissa:.{digits}f}{{\times}}10^{{{exponent}}}$"


def load_headline() -> dict[str, list[dict[str, str]]]:
    rows: dict[str, list[dict[str, str]]] = {}
    for path in (ROOT / "headline").glob("*.csv"):
        loaded = read_rows(path)
        if loaded:
            rows[loaded[0]["book_name"]] = loaded
    return rows


def load_ablations() -> dict[str, list[dict[str, str]]]:
    rows: dict[str, list[dict[str, str]]] = {}
    for path in (ROOT / "ablations").glob("*.csv"):
        loaded = read_rows(path)
        if loaded:
            rows[path.stem] = loaded
    return rows


def write_metadata() -> None:
    metadata = json.loads((REPORTS / "run_metadata.json").read_text(encoding="utf-8-sig"))
    run_id = tex(metadata.get("run_id", "unknown"))
    generated = tex(metadata.get("generated_at", "unknown"))
    cpu = tex(metadata.get("processor", "unknown CPU"))
    logical = tex(str(metadata.get("logical_processors", "unknown")))
    threads = tex(str(metadata.get("threads", "unknown")))
    (REPORTS / "linkedin_metadata.tex").write_text(
        "\n".join(
            [
                rf"\newcommand{{\LinkedInRunId}}{{\texttt{{{run_id}}}}}",
                rf"\newcommand{{\LinkedInGeneratedAt}}{{{generated}}}",
                rf"\newcommand{{\LinkedInCpu}}{{{cpu}}}",
                rf"\newcommand{{\LinkedInLogicalProcessors}}{{{logical}}}",
                rf"\newcommand{{\LinkedInBenchmarkThreads}}{{{threads}}}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_metrics(headline: dict[str, list[dict[str, str]]]) -> None:
    rows = [row for group in headline.values() for row in group]
    max_trades = max(int(f(row, "num_trades")) for row in rows)
    max_factors = max(int(f(row, "num_risk_factors")) for row in rows)

    ratios: list[float] = []
    for book in ("ing_based", "mixed_production_medium"):
        group = headline.get(book, [])
        scalar = next((row for row in group if method_key(row["method"]) == "scalar"), None)
        avx2 = next((row for row in group if method_key(row["method"]) == "avx2"), None)
        if scalar and avx2:
            ratios.append(runtime_ms(scalar) / runtime_ms(avx2))
    if ratios:
        ratio_text = f"{min(ratios):.1f}--{max(ratios):.1f}x" if len(ratios) > 1 else f"{ratios[0]:.1f}x"
    else:
        ratio_text = "n/a"

    validation = read_rows(ROOT / "validation" / "small_method_comparison.csv")
    avx2_validation = next(row for row in validation if method_key(row["method"]) == "avx2")
    grad_diff = f(avx2_validation, "gradient_max_abs_diff_vs_reference")
    grad_text = fmt_sci_tex(grad_diff)

    (REPORTS / "linkedin_metrics.tex").write_text(
        "\n".join(
            [
                rf"\metric{{{max_trades // 1000}k}}{{largest synthetic trade count in the main comparison}}\hfill",
                rf"\metric{{{max_factors}}}{{active risk factors in the production-shaped performance runs}}\hfill",
                rf"\metric{{{ratio_text}}}{{scalar/AVX2 runtime ratio in the main local comparisons}}\hfill",
                rf"\metric{{{grad_text}}}{{max AVX2-vs-scalar input-gradient difference on the small validation book}}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_timing_table(headline: dict[str, list[dict[str, str]]]) -> None:
    books = ("ing_based", "mixed_production_medium")
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabularx}{\linewidth}{l l l r r r X}",
        r"\toprule",
        r"Workload & Method & Timing basis & Runtime & Throughput & Scalar/AVX2 & Interpretation \\",
        r"\midrule",
    ]

    production_savine_ignored = False
    for book in books:
        group = headline[book]
        scalar = next(row for row in group if method_key(row["method"]) == "scalar")
        avx2 = next(row for row in group if method_key(row["method"]) == "avx2")
        savine = next((row for row in group if method_key(row["method"]) == "savine"), None)
        if savine is not None:
            production_savine_ignored = True
        scalar_basis = timing_basis(scalar)
        avx2_basis = timing_basis(avx2)
        ratio = runtime_ms(scalar) / runtime_ms(avx2)
        if scalar_basis != avx2_basis:
            raise ValueError(
                f"headline scalar/AVX2 timing basis mismatch for {book}: "
                f"{scalar_basis} vs {avx2_basis}"
            )
        ratio_note = "same-basis scalar/AVX2"

        for row in (avx2, scalar):
            key = method_key(row["method"])
            ratio_text = "1.00x" if key == "avx2" else fmt_ratio(ratio)
            interpretation = ratio_note if key == "scalar" else "optimized structure-aware path"
            lines.append(
                " & ".join(
                    [
                        tex(book_label(book)),
                        method_label(row["method"]),
                        tex(timing_basis(row)),
                        tex(fmt_ms(runtime_ms(row))),
                        fmt_throughput(row),
                        tex(ratio_text),
                        tex(interpretation),
                    ]
                )
                + r" \\"
            )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\captionof{table}{Main method comparisons generated from local benchmark CSV artifacts. Throughput is path-trade-date evaluations per second. Scalar/AVX2 ratios are computed from matched timing bases within each workload.}",
            r"\end{table}",
            "",
        ]
    )
    if production_savine_ignored:
        lines.append(
            r"\textit{Savine rows were found in a heavy headline artifact and intentionally omitted from this table. Savine's book companion framework is used here only as a feasible validation/reference path, not as a heavy production-shaped timing baseline.}"
        )
    else:
        lines.append(
            r"\textit{Savine's book companion framework is intentionally omitted from the heavy production-shaped timing rows and retained as a feasible validation/reference path.}"
        )
    lines.append(
        r"\textit{The Large 50k rows are cold one-shot runs; the Mixed 10k rows are five-run cold medians. Warm/prepared min/max/CV fields are written to local CSV/JSON where the benchmark path emits sample timers.}"
    )
    lines.append("")
    (REPORTS / "linkedin_timing_table.tex").write_text("\n".join(lines), encoding="utf-8")


def write_ablation_table(ablations: dict[str, list[dict[str, str]]]) -> None:
    baseline = next(row for row in ablations["compression_conservative"] if method_key(row["method"]) == "avx2")
    base_runtime = runtime_ms(baseline)

    def single(name: str) -> dict[str, str]:
        return next(row for row in ablations[name] if method_key(row["method"]) == "avx2")

    rows: list[tuple[str, str, str, str, str]] = []
    off = single("compression_off")
    rows.append(
        (
            "Cashflow compression",
            fmt_ms(base_runtime),
            fmt_ms(runtime_ms(off)),
            fmt_ratio(runtime_ms(off) / base_runtime),
            "uncompressed cashflows are materially slower on the mixed book",
        )
    )
    no_normals = single("normal_generation_excluded")
    rows.append(
        (
            "Normal generation",
            fmt_ms(base_runtime),
            fmt_ms(runtime_ms(no_normals)),
            f"{(runtime_ms(no_normals) / base_runtime - 1.0) * 100.0:+.1f}%",
            "observed sensitivity; not an operation-level attribution",
        )
    )
    cost_weighted = single("scheduling_cost_weighted")
    rows.append(
        (
            "Scheduling policy",
            fmt_ms(base_runtime),
            fmt_ms(runtime_ms(cost_weighted)),
            fmt_ratio(runtime_ms(cost_weighted) / base_runtime),
            "cost-weighting is not free on this balanced mixed workload",
        )
    )
    scalar_vs = ablations["scalar_vs_avx2"]
    scalar = next(row for row in scalar_vs if method_key(row["method"]) == "scalar")
    avx2 = next(row for row in scalar_vs if method_key(row["method"]) == "avx2")
    rows.append(
        (
            "Scalar vs AVX2",
            fmt_ms(runtime_ms(avx2)),
            fmt_ms(runtime_ms(scalar)),
            fmt_ratio(runtime_ms(scalar) / runtime_ms(avx2)),
            "same artifact pair; basis labels remain visible in the main table",
        )
    )

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabularx}{\linewidth}{l r r r X}",
        r"\toprule",
        r"Sensitivity & Baseline & Variant & Effect & Interpretation \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(tex(value) for value in row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\captionof{table}{Benchmark sensitivity checks on the mixed 10k production-shaped book. These rows explain performance shape; they are not a full operation-level decomposition.}",
            r"\end{table}",
            "",
        ]
    )
    (REPORTS / "linkedin_ablation_table.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    headline = load_headline()
    ablations = load_ablations()
    write_metadata()
    write_metrics(headline)
    write_timing_table(headline)
    write_ablation_table(ablations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
