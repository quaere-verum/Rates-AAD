#!/usr/bin/env python3
"""Generate a deterministic xVA market-risk markdown report from artifacts."""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Iterable


DEFAULT_OUTPUT = Path("artifacts/reports/xva_market_risk_report.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a markdown xVA market-risk report from CSV/JSON artifacts."
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="CSV/JSON artifact path or glob. Can be supplied more than once.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Markdown output path.",
    )
    return parser.parse_args()


def artifact_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(pattern))
    return sorted({p for p in paths if p.suffix.lower() in {".csv", ".json"}})


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_artifact"] = path.as_posix()
    return rows


def flatten_json_run(run: dict, artifact: Path) -> dict[str, str]:
    row: dict[str, str] = {"_artifact": artifact.as_posix()}

    def set_value(key: str, value) -> None:
        if isinstance(value, (list, dict)):
            row[key] = json.dumps(value, sort_keys=True, separators=(",", ":"))
        else:
            row[key] = str(value)

    for key, value in run.items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                set_value(nested_key, nested_value)
        else:
            set_value(key, value)
    return row


def load_json(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    runs = data.get("runs", [])
    return [flatten_json_run(run, path) for run in runs]


def load_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        if not path.exists():
            continue
        if path.suffix.lower() == ".csv":
            rows.extend(load_csv(path))
        elif path.suffix.lower() == ".json":
            rows.extend(load_json(path))
    rows.sort(
        key=lambda r: (
            r.get("book_name", r.get("book", "")),
            r.get("method", ""),
            r.get("cashflow_compression_policy", r.get("compression_policy", "")),
            r.get("scheduling_policy", ""),
            r.get("_artifact", ""),
        )
    )
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        key = (
            row.get("book_name", row.get("book", "")),
            row.get("method", ""),
            row.get("num_paths", row.get("paths", "")),
            row.get("num_threads", row.get("threads", "")),
            row.get("cashflow_compression_policy", row.get("compression_policy", "")),
            row.get("scheduling_policy", ""),
            row.get("bva", ""),
            row.get("run_seconds", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default) or default)
    except ValueError:
        return default


def s(row: dict[str, str], key: str, default: str = "") -> str:
    return row.get(key, default) or default


def fmt(value: float) -> str:
    if abs(value) >= 1000.0 or (value != 0.0 and abs(value) < 0.001):
        return f"{value:.6g}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def risk_value(row: dict[str, str], status_key: str, value_key: str, fallback_key: str = "") -> str:
    status = s(row, status_key)
    if status.startswith("inactive"):
        return "n/a"
    if fallback_key:
        return fmt(f(row, value_key, f(row, fallback_key)))
    return fmt(f(row, value_key))


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def first_row(rows: list[dict[str, str]]) -> dict[str, str]:
    return rows[0] if rows else {}


def section(title: str) -> str:
    return f"\n## {title}\n"


def build_report(rows: list[dict[str, str]], sources: list[Path]) -> str:
    row = first_row(rows)
    lines: list[str] = [
        "# xVA Market-Risk Report",
        "",
        "Generated deterministically from benchmark CSV/JSON artifacts.",
        "Bermudan exposure uses a frozen LSM-style exercise policy for benchmark diagnostics; it is not a full production Bermudan pricing claim.",
        "",
        f"Artifacts read: {len(sources)}",
        f"Runs included: {len(rows)}",
    ]

    lines.append(section("1. Workload Shape"))
    lines.append(
        markdown_table(
            ["metric", "value"],
            [
                ["book", s(row, "book_name")],
                ["trades", s(row, "num_trades")],
                ["swaps", s(row, "num_swaps", s(row, "swap_count"))],
                ["swaptions", s(row, "num_european_swaptions", s(row, "european_swaption_count"))],
                ["Bermudans", s(row, "num_bermudans", s(row, "bermudan_count"))],
                ["netting sets", s(row, "num_netting_sets", s(row, "netting_set_count"))],
                ["exposure dates", s(row, "num_exposure_dates", s(row, "exposure_count"))],
                ["cashflows", s(row, "cashflow_count")],
                ["risk factors", s(row, "num_risk_factors", s(row, "active_input_count"))],
                [
                    "CSA types",
                    ", ".join(
                        [
                            f"uncollateralized={s(row, 'num_uncollateralized_netting_sets', '0')}",
                            f"VM={s(row, 'num_vm_netting_sets', '0')}",
                            f"VM+IA={s(row, 'num_vm_ia_netting_sets', '0')}",
                        ]
                    ),
                ],
            ],
        )
    )

    lines.append(section("2. Market Setup"))
    lines.append(
        markdown_table(
            ["field", "value"],
            [
                ["rate curve mode", s(row, "rate_curve_mode")],
                ["rate curve bootstrap", s(row, "rate_curve_bootstrap")],
                ["mean reversion", fmt(f(row, "calibrated_mean_reversion"))],
                ["sigma mean", fmt(f(row, "calibrated_sigma_mean"))],
                ["seed", s(row, "seed")],
            ],
        )
    )

    lines.append(section("3. CSA Setup"))
    lines.append(
        markdown_table(
            ["field", "value"],
            [
                ["collateralization", s(row, "collateralization_mode")],
                ["margin convention", s(row, "margin_call_convention")],
                ["MPOR years", fmt(f(row, "margin_period_of_risk_years"))],
                ["margin frequency years", fmt(f(row, "margin_call_frequency_years"))],
                ["thresholds", f"cpty={fmt(f(row, 'counterparty_threshold'))}, own={fmt(f(row, 'own_threshold'))}"],
                ["MTA", f"cpty={fmt(f(row, 'counterparty_mta'))}, own={fmt(f(row, 'own_mta'))}"],
            ],
        )
    )

    lines.append(section("4. Credit Curve Setup"))
    lines.append(
        markdown_table(
            ["field", "value"],
            [
                ["xVA mode", s(row, "xva_mode")],
                ["credit pillar count", s(row, "credit_pillar_count", "0")],
                ["counterparty flat gradient", fmt(f(row, "credit_spread_gradient_counterparty"))],
                ["own flat gradient", fmt(f(row, "credit_spread_gradient_own"))],
            ],
        )
    )

    lines.append(section("5. CVA/DVA/BVA"))
    value_rows = []
    for r in rows[:12]:
        value_rows.append(
            [
                s(r, "book_name"),
                s(r, "method"),
                s(r, "cashflow_compression_policy", s(r, "compression_policy")),
                s(r, "scheduling_policy"),
                fmt(f(r, "cva")),
                fmt(f(r, "dva")),
                fmt(f(r, "bva")),
            ]
        )
    lines.append(markdown_table(["book", "method", "compression", "scheduling", "CVA", "DVA", "BVA"], value_rows))

    lines.append(section("6. EPE/ENE Summary"))
    lines.append(
        markdown_table(
            ["metric", "value"],
            [
                ["EPE profile max abs diff", fmt(f(row, "epe_profile_max_abs_diff"))],
                ["ENE profile max abs diff", fmt(f(row, "ene_profile_max_abs_diff"))],
                ["value abs diff", fmt(f(row, "value_abs_diff"))],
            ],
        )
    )

    lines.append(section("7. Quote-Level Greeks"))
    lines.append(
        markdown_table(
            ["risk bucket", "gradient L1", "gradient Linf", "selected bump error"],
            [
                [
                    "OIS quotes",
                    risk_value(row, "ois_quote_risk_status", "ois_quote_gradient_l1", "par_quote_gradient_l1"),
                    risk_value(row, "ois_quote_risk_status", "ois_quote_gradient_linf", "par_quote_gradient_linf"),
                    "n/a" if s(row, "ois_quote_risk_status").startswith("inactive") else fmt(f(row, "selected_ois_quote_bump_error")),
                ],
                [
                    "projection quotes",
                    "n/a" if s(row, "projection_quote_risk_status").startswith("inactive") else fmt(f(row, "projection_3m_quote_gradient_l1") + f(row, "projection_6m_quote_gradient_l1")),
                    "n/a" if s(row, "projection_quote_risk_status").startswith("inactive") else fmt(max(f(row, "projection_3m_quote_gradient_linf"), f(row, "projection_6m_quote_gradient_linf"))),
                    "n/a" if s(row, "projection_quote_risk_status").startswith("inactive") else fmt(f(row, "selected_projection_quote_bump_error")),
                ],
            ],
        )
    )

    lines.append(section("8. Credit-Spread Greeks"))
    lines.append(
        markdown_table(
            ["risk bucket", "gradient L1", "gradient Linf", "selected bump error"],
            [
                ["counterparty credit spreads", fmt(f(row, "counterparty_credit_spread_gradient_l1")), fmt(f(row, "counterparty_credit_spread_gradient_linf")), fmt(f(row, "selected_counterparty_credit_pillar_bump_error", f(row, "selected_credit_spread_bump_error")))],
                ["own credit spreads", fmt(f(row, "own_credit_spread_gradient_l1")), fmt(f(row, "own_credit_spread_gradient_linf")), fmt(f(row, "selected_own_credit_pillar_bump_error"))],
            ],
        )
    )

    lines.append(section("9. Swaption-Vol Greeks"))
    lines.append(
        markdown_table(
            ["risk bucket", "gradient L1", "gradient Linf", "selected bump error"],
            [["swaption vols", fmt(f(row, "swaption_vol_gradient_l1")), fmt(f(row, "swaption_vol_gradient_linf")), fmt(f(row, "selected_swaption_vol_bump_error"))]],
        )
    )

    lines.append(section("10. Validation Errors"))
    lines.append(
        markdown_table(
            ["field", "value"],
            [
                ["validation mode", s(row, "validation_mode")],
                ["reference method", s(row, "reference_method")],
                ["CVA abs diff", fmt(f(row, "cva_abs_diff_vs_reference"))],
                ["DVA abs diff", fmt(f(row, "dva_abs_diff_vs_reference"))],
                ["BVA abs diff", fmt(f(row, "bva_abs_diff_vs_reference"))],
                ["gradient max abs diff", fmt(f(row, "gradient_max_abs_diff_vs_reference", f(row, "gradient_max_abs_diff")))],
                ["Bermudan reference value abs diff", fmt(f(row, "bermudan_reference_value_abs_diff"))],
            ],
        )
    )

    lines.append(section("11. Runtime Breakdown"))
    lines.append(
        markdown_table(
            ["component", "ms"],
            [
                ["setup", fmt(f(row, "setup_ms"))],
                ["normal generation", fmt(f(row, "normal_generation_ms"))],
                ["path kernel", fmt(f(row, "path_kernel_ms"))],
                ["reverse", fmt(f(row, "reverse_ms"))],
                ["reduction", fmt(f(row, "reduction_ms"))],
                ["chain rule", fmt(f(row, "chain_rule_ms"))],
                ["total", fmt(f(row, "total_ms"))],
            ],
        )
    )

    lines.append(section("12. Cold/Warm Benchmark Summary"))
    perf_rows = []
    for r in rows[:20]:
        perf_rows.append(
            [
                s(r, "method"),
                s(r, "num_paths", s(r, "paths")),
                s(r, "num_threads", s(r, "threads")),
                fmt(f(r, "cold_total_ms")),
                fmt(f(r, "warm_median_ms", f(r, "prepared_median_ms"))),
                fmt(f(r, "warm_p95_ms", f(r, "prepared_p95_ms"))),
                fmt(f(r, "warm_p99_ms", f(r, "prepared_p99_ms"))),
                fmt(f(r, "paths_per_second")),
                fmt(f(r, "path_trades_per_second")),
                fmt(f(r, "path_trade_exposure_evals_per_second")),
            ]
        )
    lines.append(markdown_table(["method", "paths", "threads", "cold total ms", "warm median ms", "warm p95 ms", "warm p99 ms", "paths/sec", "path-trades/sec", "path-trade-exposure-evals/sec"], perf_rows))

    lines.append(section("13. Compression And Scheduling Summary"))
    lines.append(
        markdown_table(
            ["field", "value"],
            [
                ["compression policy", s(row, "cashflow_compression_policy", s(row, "compression_policy"))],
                ["compression ratio", fmt(f(row, "compression_ratio"))],
                ["compression validation", s(row, "compression_validation_mode")],
                ["compression value diff", fmt(f(row, "compression_value_max_abs_diff"))],
                ["compression gradient diff", fmt(f(row, "compression_gradient_max_abs_diff"))],
                ["scheduling policy", s(row, "scheduling_policy")],
                ["thread cost imbalance", fmt(f(row, "thread_cost_imbalance_ratio"))],
                ["workspace policy", s(row, "exposure_workspace_policy")],
                ["workspace bytes", s(row, "workspace_bytes")],
                ["Bermudan exercise model", s(row, "bermudan_exercise_model")],
                ["Bermudan avg exercise probability", fmt(f(row, "bermudan_avg_exercise_probability"))],
                ["Bermudan max near-boundary fraction", fmt(f(row, "bermudan_max_near_boundary_fraction"))],
            ],
        )
    )

    lines.append("\n## Source Artifacts\n")
    for path in sources:
        lines.append(f"- `{path.as_posix()}`")

    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    patterns = args.input or ["artifacts/**/*.csv", "artifacts/**/*.json"]
    sources = artifact_paths(patterns)
    rows = load_rows(sources)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_report(rows, sources), encoding="utf-8")
    print(f"wrote {output} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
