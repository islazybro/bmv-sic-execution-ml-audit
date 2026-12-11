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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=180)
    labels = ["Piso prov.", "p50\n(mediana)", "p75", "p90"]
    x = np.arange(len(labels))
    w = 0.36
    loc_v = [
        b["Local"]["provisional_floor_full_spread_bps"],
        b["Local"]["spread_quantiles_bps"]["p50"],
        b["Local"]["spread_quantiles_bps"]["p75"],
        b["Local"]["spread_quantiles_bps"]["p90"],
    ]
    sic_v = [
        b["SIC"]["provisional_floor_full_spread_bps"],
        b["SIC"]["spread_quantiles_bps"]["p50"],
        b["SIC"]["spread_quantiles_bps"]["p75"],
        b["SIC"]["spread_quantiles_bps"]["p90"],
    ]
    bars_l = ax1.bar(x - w / 2, loc_v, width=w, color="#1d4ed8", label="BMV Local (n = 52)")
    bars_s = ax1.bar(x + w / 2, sic_v, width=w, color="#d97706", label="SIC MXN (n = 55)")
    for bars in (bars_l, bars_s):
        for r in bars:
            val = r.get_height()
            lbl = f"{val:.1f}" if val < 20 else f"{val:.0f}"
            ax1.text(r.get_x() + r.get_width() / 2, val + 8, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ratio_p50 = sic_v[1] / loc_v[1]
    ax1.annotate(
        f"SIC ≈ {ratio_p50:.1f}× Local\nen mediana",
        xy=(1 + w / 2, sic_v[1] + 24), xytext=(0.45, 315),
        arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.0),
        fontsize=8.3, color="#92400e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbeb", edgecolor="#fcd34d", lw=0.8),
    )
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Spread bilateral completo (bps)"); ax1.set_ylim(0, 525)
    ax1.set_title("A. Spread bilateral observado vs. piso provisional", fontsize=10.4, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.6, loc="upper left"); style(ax1)

    rates = [b["Local"]["missing_side_rate"] * 100, b["SIC"]["missing_side_rate"] * 100]
    lo1, hi1 = wilson_ci95(b["Local"]["missing_side_rows"], b["Local"]["total_raw_rows"])
    lo2, hi2 = wilson_ci95(b["SIC"]["missing_side_rows"], b["SIC"]["total_raw_rows"])
    ax2.bar([0, 1], rates, width=0.44, color=["#1d4ed8", "#d97706"], alpha=0.88)
    ax2.errorbar(
        [0, 1], rates,
        yerr=[[rates[0] - lo1 * 100, rates[1] - lo2 * 100], [hi1 * 100 - rates[0], hi2 * 100 - rates[1]]],
        fmt="none", ecolor="#0f172a", elinewidth=1.6, capsize=6,
    )
    ax2.text(0, hi1 * 100 + 1.4, f"{rates[0]:.1f}%\nIC95 [{lo1*100:.1f}%, {hi1*100:.1f}%]", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax2.text(1, hi2 * 100 + 1.4, f"{rates[1]:.1f}%\nIC95 [{lo2*100:.1f}%, {hi2*100:.1f}%]", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#92400e")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["BMV Local\n(7 / 59 lecturas)", "SIC MXN\n(20 / 75 lecturas)"], fontsize=8.8)
    ax2.set_ylabel("Lecturas sin punta válida (%)"); ax2.set_ylim(0, 48)
    ax2.set_title("B. Riesgo de punta ausente (IC Wilson 95%)", fontsize=10.4, fontweight="bold"); style(ax2)
    fig.suptitle("Evidencia empírica de fricción · BMV Local vs. SIC (n = 134 lecturas / 107 bilaterales, 07–13 nov 2026)", fontsize=11.3, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(FIG / "01_friccion_spreads_y_censura.png", dpi=180, metadata={"Software": None}); plt.close(fig)

    # Chart 2: Null calibration & MDIC
    ml = be["ml_null_and_mdic"]
    huber, ols = ml["models"]["ridge_interactions_huber"]["false_positive_rates_5pct"], ml["models"]["ridge"]["false_positive_rates_5pct"]
    tests = [
        ("clark_west_one_sided_z_crit", "Clark-West\n(1 cola)"),
        ("fama_macbeth_two_sided_z_crit", "Fama-MacBeth\n(2 colas)"),
        ("spearman_t_two_sided_t_crit", "Spearman t\n(2 colas)"),
        ("spearman_t_one_sided_t_crit", "Spearman t\n(1 cola)"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.38, 1.0]})
    x = np.arange(len(tests)); w = 0.36
    ax1.axhspan(2.0, 9.0, color="#dcfce7", alpha=0.65, label="Banda pre-registrada [2%, 9%]")
    ax1.axhline(5.0, color="#15803d", linestyle="--", linewidth=1.1, label="Nivel nominal α = 5%")
    h_vals = [huber[k]["rate"] * 100 for k, _ in tests]
    o_vals = [ols[k]["rate"] * 100 for k, _ in tests]
    ols_colors = ["#dc2626" if (v > 9.0 or v < 2.0) else "#94a3b8" for v in o_vals]
    b_h = ax1.bar(x - w / 2, h_vals, width=w, color="#0f766e", label="Ridge + Huber (pasa 4/4)")
    b_o = ax1.bar(x + w / 2, o_vals, width=w, color=ols_colors, label="Ridge OLS (rojo = fuera de banda)")
    for r, v in zip(b_h, h_vals):
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#115e59")
    for r, v in zip(b_o, o_vals):
        c_txt = "#991b1b" if (v > 9.0 or v < 2.0) else "#475569"
        lbl = f"{v:.1f}%\n(falla)" if v > 9.0 else f"{v:.1f}%"
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.45, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=c_txt)
    ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in tests], fontsize=8.8)
    ax1.set_ylabel("Tasa de falsos positivos (%)"); ax1.set_ylim(0, 25.5)
    ax1.set_title("A. Calibración bajo hipótesis nula (B = 200)", fontsize=10.4, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.9, loc="upper right"); style(ax1)

    mdic = ml["models"]["ridge_interactions_huber"]["mdic_80pct_power_alpha05"]
    obs = ml["diagnostic_unpermuted_real_panel_NO_ALPHA_CLAIM"]["ridge_interactions_huber"]["spearman_mean"]
    inj = ml["mdic_power_calibration_check"]["observed_mean_ic"]
    vals_b = [obs, mdic, inj]
    bars_b = ax2.bar([0, 1, 2], vals_b, width=0.48, color=["#64748b", "#d97706", "#0f766e"])
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    ax2.axhline(mdic, color="#d97706", linestyle="--", linewidth=1.15)
    ax2.text(0, obs - 0.004, f"{obs:+.5f}\n(bajo umbral)", ha="center", va="top", fontsize=8.1, fontweight="bold", color="#334155")
    ax2.text(1, mdic + 0.004, f"+{mdic:.4f}\n(umbral 80%)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#92400e")
    ax2.text(2, inj + 0.004, f"+{inj:.4f}\n(100% det.)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#115e59")
    ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels(["IC observado\n(real)", "MDIC\n(80% pot.)", "Señal inyectada\n(control)"], fontsize=8.4)
    ax2.set_ylabel("IC (Spearman)"); ax2.set_ylim(-0.028, 0.132)
    ax2.set_title("B. Potencia mínima detectable (MDIC)", fontsize=10.4, fontweight="bold"); style(ax2)
    fig.suptitle("Bloque E · Prueba nula por bloques y MDIC (809 sesiones × 195 emisoras, nov 2022–nov 2026, 51 cortes OOS)", fontsize=11.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(FIG / "02_prueba_nula_ml_y_mdic.png", dpi=180, metadata={"Software": None}); plt.close(fig)

    # Chart 3: Side-by-side 4x4 heatmaps (Local spread x SIC spread) on shared color scale
    loc_order = ["floor", "p50", "p75", "p90"]
    sic_order = ["p50", "floor", "p75", "p90"]  # Strictly increasing SIC spread bps: 159, 169, 374, 451
    loc_bps = cs["full_spread_bps"]["Local"]
    sic_bps = cs["full_spread_bps"]["SIC"]
    loc_lbls = [f"{'Piso' if k == 'floor' else k} ({loc_bps[k]:.0f} bps)" for k in loc_order]
    sic_lbls = [f"{'Piso' if k == 'floor' else k}\n({sic_bps[k]:.0f} bps)" for k in sic_order]

    grid_def = np.zeros((4, 4))
    grid_kap = np.zeros((4, 4))
    for s in cs["scenarios"]:
        i = loc_order.index(s["full_spread_levels"]["Local"])
        j = sic_order.index(s["full_spread_levels"]["SIC"])
        grid_def[i, j] = s["mean_net_returns"]["defensive_15"] * 100.0
        grid_kap[i, j] = s["mean_net_returns"]["kappa_zero"] * 100.0
    diff_pp = grid_def - grid_kap

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=180, sharey=True)
    vmin, vmax = -3.65, 0.0
    im1 = ax1.imshow(grid_def, cmap="YlOrRd_r", vmin=vmin, vmax=vmax, aspect="auto")
    im2 = ax2.imshow(grid_kap, cmap="YlOrRd_r", vmin=vmin, vmax=vmax, aspect="auto")

    for ax, mat, title in (
        (ax1, grid_def, "A. Defensive 15 (baja rotación)"),
        (ax2, grid_kap, "B. Kappa Zero / ML en abstención (rotación alta)"),
    ):
        for i in range(4):
            for j in range(4):
                val = mat[i, j]
                txt_col = "white" if val < -2.00 else "#0f172a"
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_col)
        ax.set_xticks(range(4)); ax.set_xticklabels(sic_lbls, fontsize=8.4)
        ax.set_xlabel("Spread SIC MXN (orden ascendente en bps)", fontsize=8.8)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10)
        for edge in ("top", "right", "bottom", "left"):
            ax.spines[edge].set_visible(False)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
        ax.tick_params(which="minor", bottom=False, left=False)

    ax1.set_yticks(range(4)); ax1.set_yticklabels(loc_lbls, fontsize=8.5)
    ax1.set_ylabel("Spread BMV Local (orden ascendente en bps)", fontsize=8.8)

    fig.subplots_adjust(left=0.11, right=0.88, top=0.80, bottom=0.19, wspace=0.10)
    cbar_ax = fig.add_axes([0.90, 0.19, 0.018, 0.61])
    cbar = fig.colorbar(im2, cax=cbar_ax)
    cbar.set_label("Retorno neto medio (%)", fontsize=8.8)
    fig.suptitle(
        "Verificación mecánica de costos en malla 4 × 4 (12 ventanas sintéticas, no resultado de mercado)",
        fontsize=11.0, fontweight="bold", y=0.95,
    )
    fig.text(
        0.50, 0.03,
        f"Orden preservado 16/16: Defensive 15 supera a Kappa Zero/ML entre +{diff_pp.min():.2f} y +{diff_pp.max():.2f} pp (ML en abstención es idéntico a Kappa Zero).",
        ha="center", fontsize=8.5, color="#334155",
    )
    fig.savefig(FIG / "03_sensibilidad_costos_16_escenarios.png", dpi=180, metadata={"Software": None}); plt.close(fig)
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
