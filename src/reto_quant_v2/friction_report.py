"""Render the two sealed results. No training, pricing inputs or network access."""
from datetime import date
from hashlib import sha256
import json
from math import atanh, sqrt, tanh
from pathlib import Path
from statistics import NormalDist

from .friction_stats import wilson_ci
from .friction_evidence import MIN_TEMPORAL_TEST_DAYS

LIMITATIONS = {
    "EXPLORATORY": "Un solo día de prueba comparte un choque de mercado entre emisoras. El bootstrap histórico por ticker no mide variación entre fechas.",
    "INSUFFICIENT_DATA": "El soporte diario de entrenamiento impide publicar intervalos por clase.",
    "POINT_ONLY_INTERVAL_COVERAGE_OUT_OF_BAND": "La cobertura fuera de banda permite publicar únicamente el punto de esa clase.",
    "OHLC_PROXY_REJECTED": "Los proxies OHLC rechazados carecen de uso para imputar el spread.",
    "DIAGNOSTIC_ONLY_NO_ALPHA_CLAIM": "El panel sin permutar solo aporta un diagnóstico frente a la potencia de la prueba.",
    "NON_IDENTIFIABLE_FROM_SINGLE_EDITION_AND_TOP_ONLY_RANKS": "Una edición con puestos parciales no identifica la mezcla poblacional de rivales.",
}
ARTIFACTS = ("friction-execution-v1-report.json", "block-e-null-ppc-v1-report.json")
MONTHS = "ene feb mar abr may jun jul ago sep oct nov dic".split()


def fraction(hits, total):
    lower, upper = wilson_ci(hits, total)
    return f"{hits}/{total} = {hits/total:.2%}, IC Wilson 95% [{lower:.1%}, {upper:.1%}]"


def render(audit, block_e):
    a = audit["block_a_spread_models"]["granularities"]
    b = audit["block_b_missing_and_floors"]
    variants = audit["block_c_ohlc_proxies"]["variants"]
    d = audit["block_d_fills_vs_raw_close"]
    e = block_e["ml_null_and_mdic"]
    ppc = block_e["rivals_ppc_n1421"]
    if audit["preregistration"]["sha256"] != block_e["preregistration"]["sha256"]:
        raise ValueError("INCOMPATIBLE_PREREGISTRATIONS")
    dates = sorted(map(date.fromisoformat, b["by_date_valid_counts"]))
    start, end = dates[0], dates[-1]
    week = f"{start.day:02d}–{end.day:02d} {MONTHS[end.month - 1]}"
    table = ["| Clase | Nivel | Train / test | Días OOS | Emisoras OOS | Estado V1 | Lectura | MAE modelo / mediana (bps) | Cobertura |",
             "|---|---|---:|---:|---:|---|---|---:|---|"]
    codes = set()
    for level, buckets in sorted(a.items()):
        for bucket, row in sorted(buckets.items()):
            status = row["status"]
            reading = "EXPLORATORY" if status.startswith("PASS") and row["test_days"] < MIN_TEMPORAL_TEST_DAYS else status
            codes.update((status, reading))
            if reading == "EXPLORATORY":
                reading += f" (test_days < {MIN_TEMPORAL_TEST_DAYS})"
            n = row["test_n"]
            coverage = row.get("selected_interval_coverage_80")
            ci = "N/D" if coverage is None else fraction(round(coverage*n), n)
            mae = (f"{row['mae_model_bps']:.2f} / {row['mae_median_bps']:.2f}"
                   if "mae_model_bps" in row else "N/D")
            table.append(f"| {bucket} | {level} | {row['train_n']} / {n} | {row['test_days']} | "
                         f"{row['test_clusters_tickers']} | {status} | {reading} | {mae} | {ci} |")
    tests = [test for groups in variants.values() for methods in groups.values() for test in methods.values()]
    codes.update(test["status"] for test in tests)
    diagnostic = e["diagnostic_unpermuted_real_panel_NO_ALPHA_CLAIM"]["ridge_interactions_huber"]
    codes.update(("DIAGNOSTIC_ONLY_NO_ALPHA_CLAIM", ppc["population_identifiability"]))
    lines = ["# Fricción y ejecución · evidencia archivada", "", "## Limitaciones", "",
             f"Toda la evidencia de fricción describe únicamente la semana de cierre del certamen ({week}) "
             f"con tamaños de orden de cuenta única del concurso. {end.isoformat()} quedó consumido como holdout. "
             "Cualquier ajuste futuro requiere capturar días nuevos.", ""]
    lines.extend(f"- **{code}**. {message}" for code, message in LIMITATIONS.items() if code in codes)
    lines.extend(["", "## A. Cobertura fuera de muestra", "", *table, "",
                  "Wilson describe la proporción de aciertos. La dependencia entre cotizaciones limita su interpretación temporal.",
                  "", "## B. Censura y spreads", "",
                  f"Hay {b['total_raw_rows']} lecturas, de las cuales {b['valid_two_sided_rows']} tienen dos lados.",
                  "", "| Clase | Spread condicional a cotización bilateral, p50 / p75 / p90 (bps) | "
                  "Probabilidad de lado faltante (MISSING_SIDE_NO_FILL) |", "|---|---:|---|"])
    for bucket, row in sorted(b["by_bucket"].items()):
        quantiles = row["spread_quantiles_bps"]
        values = " / ".join(f"{quantiles[key]:.2f}" for key in ("p50","p75","p90"))
        lines.append(f"| {bucket} | {values} | {fraction(row['missing_side_rows'], row['total_raw_rows'])} |")
    strict = variants["strict_hl_vol_filtered"]
    ar = strict["SIC|MXN"]["ABDI_RANALDO"]
    n, rho = ar["matched"], ar["spearman_rho"]
    z = NormalDist().inv_cdf(.975) / sqrt(n-3)
    low, high = tanh(atanh(rho)-z), tanh(atanh(rho)+z)
    day, fills = max(d["by_date"].items(), key=lambda pair: pair[1]["fills"])
    mdic = e["models"]["ridge_interactions_huber"]["mdic_80pct_power_alpha05"]
    lines.extend(["", "Los percentiles bilaterales son referencias conservadoras hacia abajo por censura. "
                  "Las horas más ilíquidas pueden carecer de ambas puntas. El spread incondicional no está identificado.",
                  "", "## C. Estimadores OHLC", "",
                  f"SIC|MXN Abdi–Ranaldo, **NO adoptado**. En el filtro estricto, ρ = {rho:.4f}, "
                  f"n = {n}, p nominal = {ar['spearman_pvalue']:.4f}. El IC de Fisher aproximado "
                  f"[{low:.3f}, {high:.3f}] es amplio. La subestimación mediana fue "
                  f"{ar['residual_median_obs_minus_proxy_bps']:.1f} bps. Es una de "
                  f"{sum(map(len,strict.values()))} combinaciones del filtro estricto ({len(tests)} entre filtros). "
                  "Queda como hipótesis para un re-test pre-registrado con capturas nuevas y ajuste de Holm.",
                  "", "## D. Ejecuciones", "",
                  f"Se conciliaron {d['fills_matched_raw_close']}/{d['fills_total']} fills. "
                  f"{fills['fills']}/{d['fills_total']} corresponden al {day}. La desviación mediana con signo "
                  f"frente al cierre diario fue {d['signed_vs_raw_close_median_bps']:.2f} bps. Describe "
                  "exclusivamente el orden de magnitud. En el SIC mezcla hueco de apertura, movimiento de EE. UU. "
                  "y FX nocturno. El soporte efectivo dominante equivale aproximadamente a un choque de mercado. "
                  "Esta desviación queda excluida de los insumos de costos. "
                  f"La comisión con IVA registrada fue de {d['total_commission_plus_vat_mxn']:,.2f} MXN "
                  f"({d['value_weighted_commission_vat_bps']:.4f} bps sobre el nominal).",
                  "", "## E. Potencia y rivales", "",
                  f"Con la potencia pre-registrada, **con esta muestra no se puede detectar un IC de Spearman menor a ~{mdic:.3f}** "
                  f"(MDIC = {mdic:.4f}). El IC observado sin permutar fue {diagnostic['spearman_mean']:.5f}. "
                  f"El PPC usó N = {ppc['declared_n']:,}.", ""])
    lines += ["| Prueba nula de ridge robusto | Rechazos / permutaciones | Tasa |", "|---|---:|---:|"]
    for name, test in sorted(e["models"]["ridge_interactions_huber"]["false_positive_rates_5pct"].items()):
        lines.append(f"| {name} | {test['rejections']} / {test['valid_draws']} | {test['rate']:.1%} |")
    lines += ["", "Mezclas compatibles con los puestos publicados bajo el PPC según el archivo sellado · "
              + ", ".join(ppc["plausible_distinct_mixtures_at_n1421"]) + ".", ""]
    return "\n".join(lines)


def add_arguments(parser):
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("docs/REPORTE_FRICCION_EJECUCION_V1.md"))


def execute(args):
    if args.out.name in {"PREREGISTRO_FRICCION_EJECUCION_V1.md", "PREREGISTRO_FRICCION_EJECUCION_V1_1.md",
                         "PROTOCOLO_PROFUNDIDAD_EODHD_2018_2026.md"} or args.out.suffix.lower() != ".md":
        raise ValueError("MARKDOWN_OUTPUT_REQUIRED")
    payloads = [json.loads((args.artifacts / name).read_bytes()) for name in ARTIFACTS]
    data = render(*payloads).encode("utf-8")
    args.out.write_bytes(data)
    print(f"REPORT_SHA256={sha256(data).hexdigest()} {args.out.as_posix()}")
    return 0
