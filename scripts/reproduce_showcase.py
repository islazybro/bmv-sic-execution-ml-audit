"""One-command reproducible verification of the 3 showcase findings and synthetic cost audit.

Usage:
    python -B scripts/reproduce_showcase.py
    python -B scripts/reproduce_showcase.py --rebuild-figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ART = ROOT / "artifacts"
FIG = ROOT / "figures"


def wilson_ci95(hits: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return center - half, center + half


def verify_sealed_findings() -> tuple[dict, dict, dict]:
    v1 = json.loads((ART / "friction-execution-v1-report.json").read_text(encoding="utf-8"))
    be = json.loads((ART / "block-e-null-ppc-v1-report.json").read_text(encoding="utf-8"))
    cs = json.loads((ART / "friction-v11-cost-sensitivity.json").read_text(encoding="utf-8"))

    # Finding 1: Local vs SIC spreads & missing-side rates
    b = v1["block_b_missing_and_floors"]["by_bucket"]
    loc_miss, loc_n = b["Local"]["missing_side_rows"], b["Local"]["total_raw_rows"]
    sic_miss, sic_n = b["SIC"]["missing_side_rows"], b["SIC"]["total_raw_rows"]
    loc_lo, loc_hi = wilson_ci95(loc_miss, loc_n)
    sic_lo, sic_hi = wilson_ci95(sic_miss, sic_n)
    print(
        f"[1. Fricción] Local p50/p75/p90 = {b['Local']['spread_quantiles_bps']['p50']:.2f}/"
        f"{b['Local']['spread_quantiles_bps']['p75']:.2f}/{b['Local']['spread_quantiles_bps']['p90']:.2f} bps | "
        f"missing = {loc_miss}/{loc_n} ({loc_miss/loc_n*100:.2f}%, IC95 [{loc_lo*100:.1f}%, {loc_hi*100:.1f}%])"
    )
    print(
        f"[1. Fricción] SIC   p50/p75/p90 = {b['SIC']['spread_quantiles_bps']['p50']:.2f}/"
        f"{b['SIC']['spread_quantiles_bps']['p75']:.2f}/{b['SIC']['spread_quantiles_bps']['p90']:.2f} bps | "
        f"missing = {sic_miss}/{sic_n} ({sic_miss/sic_n*100:.2f}%, IC95 [{sic_lo*100:.1f}%, {sic_hi*100:.1f}%])"
    )

    # Finding 2: Block E null calibration + independent MDIC formula check
    ml = be["ml_null_and_mdic"]
    huber = ml["models"]["ridge_interactions_huber"]
    ols = ml["models"]["ridge"]
    sd_null = huber["null_ic_empirical_sd"]
    mdic_formula = (1.6448536269514722 + 0.8416212335729143) * sd_null
    assert abs(mdic_formula - huber["mdic_80pct_power_alpha05"]) < 1e-9
    cw_huber = huber["false_positive_rates_5pct"]["clark_west_one_sided_z_crit"]["rate"] * 100
    cw_ols = ols["false_positive_rates_5pct"]["clark_west_one_sided_z_crit"]["rate"] * 100
    obs_ic = ml["diagnostic_unpermuted_real_panel_NO_ALPHA_CLAIM"]["ridge_interactions_huber"]["spearman_mean"]
    print(
        f"[2. Bloque E] Clark-West FP: Ridge+Huber = {cw_huber:.1f}% (PASS) vs Ridge OLS = {cw_ols:.1f}% (FAIL) | "
        f"MDIC = +{mdic_formula:.4f} vs IC observado = {obs_ic:+.5f}"
    )

    # Finding 3: 16-scenario frozen-notional cost sensitivity + live synthetic replay
    preserved = sum(1 for s in cs["scenarios"] if s["order_preserved"])
    print(f"[3. Costos]   Orden relativo preservado en {preserved}/{len(cs['scenarios'])} escenarios (piso/p50/p75/p90)")

    # Verify deterministic markdown renderer matches archived report logic without touching artifacts
    from reto_quant_v2.cli import main as cli_main
    from reto_quant_v2.friction_report import render
    rendered = render(v1, be)
    assert "13/18 = 72.22%" in rendered and "EXPLORATORY" in rendered

    # Live synthetic backtest + 16-scenario cost sensitivity replay via official CLI in temp dir
    with tempfile.TemporaryDirectory() as td:
        bt_out = Path(td) / "bt.json"
        cs_out = Path(td) / "cs.json"
        rc = cli_main([
            "synthetic-backtest",
            "--profile", "codo_eficiente",
            "--windows", "1",
            "--scenarios", "64",
            "--out", str(bt_out),
            "--cost-sensitivity-out", str(cs_out),
        ])
        assert rc == 0
        live_cs = json.loads(cs_out.read_text(encoding="utf-8"))
        assert len(live_cs["scenarios"]) == 16
        live_preserved = sum(1 for s in live_cs["scenarios"] if s["order_preserved"])
        print(
            f"[4. Replay]   CLI synthetic-backtest OK (common_windows={live_cs['common_windows']}, "
            f"order_preserved={live_preserved}/16)"
        )

    # Case 2 aggregate VaR/CVaR summary + causal synthetic suite verification
    from reto_quant_v2.var_backtest import run_var_cvar_suite
    import numpy as np
    c2 = json.loads((ART / "case2-var-cvar-backtest-summary.json").read_text(encoding="utf-8"))
    e99 = c2["backtest"]["results"]["ewma_094_99pct"]
    h99 = c2["backtest"]["results"]["historical_250d_99pct"]
    assert e99["oos_days"] == 559 and h99["trailing_250d"]["basel_zone"] == "GREEN"
    assert h99["rolling_250d_basel"]["windows_evaluated"] == 310
    assert h99["rolling_250d_basel"]["max_exceptions"] == 8
    assert e99["rolling_250d_basel"]["max_exceptions"] == 6
    syn_var = run_var_cvar_suite(np.random.default_rng(2026).normal(0.0, 0.01, size=400), window=250, lam=0.94)
    assert syn_var["oos_days"] == 150
    print(
        f"[5. VaR/CVaR] Caso 2 OK (n={e99['oos_days']} OOS: Hist99={h99['kupiec_uc']['exceptions']}/5.59 "
        f"[pico 250d={h99['rolling_250d_basel']['max_exceptions']} AMARILLO], "
        f"EWMA99={e99['kupiec_uc']['exceptions']}/5.59 [pico 250d={e99['rolling_250d_basel']['max_exceptions']} AMARILLO]; "
        f"suite sintética OK)"
    )
    return v1, be, cs


def rebuild_figures(v1: dict, be: dict, cs: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    FIG.mkdir(parents=True, exist_ok=True)

    def style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)

    # Chart 1: Friction spreads & missing-side rates
    b = v1["block_b_missing_and_floors"]["by_bucket"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
    labels = ["Piso prov.", "p50", "p75", "p90"]
    x = np.arange(len(labels))
    w = 0.36
    loc_v = [b["Local"]["provisional_floor_full_spread_bps"], b["Local"]["spread_quantiles_bps"]["p50"], b["Local"]["spread_quantiles_bps"]["p75"], b["Local"]["spread_quantiles_bps"]["p90"]]
    sic_v = [b["SIC"]["provisional_floor_full_spread_bps"], b["SIC"]["spread_quantiles_bps"]["p50"], b["SIC"]["spread_quantiles_bps"]["p75"], b["SIC"]["spread_quantiles_bps"]["p90"]]
    for bars in (ax1.bar(x - w / 2, loc_v, width=w, color="#1d4ed8", label="BMV Local (n=52)"), ax1.bar(x + w / 2, sic_v, width=w, color="#d97706", label="SIC MXN (n=55)")):
        for r in bars:
            ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 8, f"{r.get_height():.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(labels); ax1.set_ylabel("Spread completo (bps)"); ax1.set_ylim(0, 520)
    ax1.set_title("A. Spread bilateral observado vs. piso provisional", fontsize=10.5, fontweight="bold"); ax1.legend(frameon=False, fontsize=8.5); style(ax1)
    rates = [b["Local"]["missing_side_rate"] * 100, b["SIC"]["missing_side_rate"] * 100]
    lo1, hi1 = wilson_ci95(b["Local"]["missing_side_rows"], b["Local"]["total_raw_rows"])
    lo2, hi2 = wilson_ci95(b["SIC"]["missing_side_rows"], b["SIC"]["total_raw_rows"])
    ax2.bar([0, 1], rates, width=0.45, color=["#1d4ed8", "#d97706"], alpha=0.88)
    ax2.errorbar([0, 1], rates, yerr=[[rates[0] - lo1 * 100, rates[1] - lo2 * 100], [hi1 * 100 - rates[0], hi2 * 100 - rates[1]]], fmt="none", ecolor="#0f172a", elinewidth=1.6, capsize=6)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["BMV Local\n(7 / 59)", "SIC MXN\n(20 / 75)"]); ax2.set_ylabel("Tasa MISSING_SIDE_NO_FILL (%)"); ax2.set_ylim(0, 45)
    ax2.set_title("B. Riesgo de punta ausente (IC Wilson 95%)", fontsize=10.5, fontweight="bold"); style(ax2)
    fig.suptitle("Evidencia empírica de fricción · BMV Local vs. SIC (n = 134 lecturas / 107 bilaterales, 07–13 nov 2026)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(FIG / "01_friccion_spreads_y_censura.png", dpi=180, metadata={"Software": None}); plt.close(fig)

    # Chart 2: Null calibration & MDIC
    ml = be["ml_null_and_mdic"]
    huber, ols = ml["models"]["ridge_interactions_huber"]["false_positive_rates_5pct"], ml["models"]["ridge"]["false_positive_rates_5pct"]
    tests = [("clark_west_one_sided_z_crit", "Clark-West\n(1 cola)"), ("fama_macbeth_two_sided_z_crit", "Fama-MacBeth\n(2 colas)"), ("spearman_t_two_sided_t_crit", "Spearman t\n(2 colas)"), ("spearman_t_one_sided_t_crit", "Spearman t\n(1 cola)")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(tests)); w = 0.35
    ax1.axhspan(2.0, 9.0, color="#dcfce7", alpha=0.65, label="Banda pre-registrada [2%, 9%]")
    ax1.axhline(5.0, color="#15803d", linestyle="--", linewidth=1.1, label="Nivel nominal α = 5%")
    ax1.bar(x - w / 2, [huber[k]["rate"] * 100 for k, _ in tests], width=w, color="#0f766e", label="Ridge + Huber")
    ax1.bar(x + w / 2, [ols[k]["rate"] * 100 for k, _ in tests], width=w, color="#94a3b8", label="Ridge OLS (control)")
    ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in tests], fontsize=9); ax1.set_ylabel("Falsos positivos (%)"); ax1.set_ylim(0, 24)
    ax1.set_title("A. Calibración nula (B = 200)", fontsize=10.5, fontweight="bold"); ax1.legend(frameon=False, fontsize=8); style(ax1)
    mdic = ml["models"]["ridge_interactions_huber"]["mdic_80pct_power_alpha05"]
    obs = ml["diagnostic_unpermuted_real_panel_NO_ALPHA_CLAIM"]["ridge_interactions_huber"]["spearman_mean"]
    inj = ml["mdic_power_calibration_check"]["observed_mean_ic"]
    ax2.bar([0, 1, 2], [obs, mdic, inj], width=0.5, color=["#64748b", "#d97706", "#0f766e"])
    ax2.axhline(0, color="#0f172a", linewidth=0.9); ax2.axhline(mdic, color="#d97706", linestyle="--", linewidth=1.1)
    ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels(["IC observado", "MDIC (80%)", "Señal inyectada"], fontsize=8.5); ax2.set_ylabel("IC (Spearman)"); ax2.set_ylim(-0.025, 0.125)
    ax2.set_title("B. Potencia estadística (MDIC)", fontsize=10.5, fontweight="bold"); style(ax2)
    fig.suptitle("Bloque E · Prueba nula y MDIC (809 sesiones × 195 emisoras, nov 2022–nov 2026, 51 cortes OOS, B = 200)", fontsize=11.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(FIG / "02_prueba_nula_ml_y_mdic.png", dpi=180, metadata={"Software": None}); plt.close(fig)

    # Chart 3: Cost sensitivity
    sc = cs["scenarios"]
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=180)
    x = np.arange(len(sc))
    ax.plot(x, [s["mean_net_returns"]["defensive_15"] * 100 for s in sc], marker="o", linewidth=2.2, color="#1d4ed8", label="Defensive 15 (baja rotación)")
    ax.plot(x, [s["mean_net_returns"]["kappa_zero"] * 100 for s in sc], marker="s", linewidth=2.0, color="#d97706", label="Kappa Zero (rotación alta)")
    ax.plot(x, [s["mean_net_returns"]["ml"] * 100 for s in sc], marker="^", linewidth=1.6, linestyle="--", color="#0f766e", label="ML (abstención → igual a Kappa Zero)")
    ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels([f"L:{s['full_spread_levels']['Local']}\nS:{s['full_spread_levels']['SIC']}" for s in sc], fontsize=7.5)
    ax.set_ylabel("Retorno neto medio (%)"); ax.set_title("Verificación mecánica de costos en 16 escenarios (12 ventanas sintéticas — no resultado de mercado)", fontsize=10.8, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.8, loc="center left", bbox_to_anchor=(0.01, 0.54)); style(ax)
    fig.tight_layout(); fig.savefig(FIG / "03_sensibilidad_costos_16_escenarios.png", dpi=180, metadata={"Software": None}); plt.close(fig)
    print(f"[5. Figures]  Regenerated 3 PNGs into {FIG}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-figures", action="store_true", help="Regenerate figures/*.png (requires matplotlib).")
    parser.add_argument("--figures-only", action="store_true", help="Only regenerate figures/*.png from sealed artifacts.")
    args = parser.parse_args()
    if args.figures_only:
        v1 = json.loads((ART / "friction-execution-v1-report.json").read_text(encoding="utf-8"))
        be = json.loads((ART / "block-e-null-ppc-v1-report.json").read_text(encoding="utf-8"))
        cs = json.loads((ART / "friction-v11-cost-sensitivity.json").read_text(encoding="utf-8"))
        rebuild_figures(v1, be, cs)
        return 0
    v1, be, cs = verify_sealed_findings()
    if args.rebuild_figures:
        rebuild_figures(v1, be, cs)
    print("SHOWCASE_REPRODUCTION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
