#!/usr/bin/env python3
"""
Figuras de la politica de ajuste ciega P1 frente a la de produccion, a partir
del summary_all.csv del piloto (una fila por evento, escrita por
blind_fit_policy_one_event.py --summary-csv). No ajusta nada.

P1 = S1 + S3, con S3 salteado si T despues de S1 supera --skip-above (20).
Si el piloto corrio S3 siempre, la regla se emula aca: final = S1 si
S1_T > skip_above, si no S3 (las columnas S* son acumulativas).

Figuras (PNG y PDF en --out-dir):
  fig1_null_survival   : P(T > c) en eventos H0: P1, produccion y chi2_2
  fig2_chi2_gain       : chi2(P1) - chi2(produccion) por hipotesis, H0 y H1
  fig3_T_comparison    : T(P1) contra T(produccion) en eventos H1
  fig4_cost            : TRF y tiempo por evento, con y sin S3

Uso: python plot_policy_pilot.py --csv summary_all.csv --out-dir figs [--c-ref 13.16]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2dist


def final_columns(d, skip_above):
    """chi2_h0, chi2_h1, T, n_trf y tiempo TRF de P1 por evento."""
    skip = d["S1_T"] > skip_above
    out = pd.DataFrame(index=d.index)
    for k in ("chi2_h0", "chi2_h1", "T", "n_trf", "time_s"):
        out[k] = np.where(skip, d[f"S1_{k}"], d[f"S3_{k}"])
    out["s3_skipped"] = skip
    return out


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out_dir / name}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-above", type=float, default=20.0)
    ap.add_argument("--c-ref", type=float, default=13.16,
                    help="umbral de referencia (c_1e-3 de produccion; indicativo)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.csv).drop_duplicates("row", keep="last").reset_index(drop=True)
    f = final_columns(d, args.skip_above)
    h0 = d.generating_model == "H0"
    h1 = d.generating_model == "H1"
    print(f"[csv] {len(d)} eventos: {int(h0.sum())} H0, {int(h1.sum())} H1")

    # ---------- 1. supervivencia del nulo ----------
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    c = np.linspace(0, 16, 400)
    ax.plot(c, chi2dist.sf(c, 2), "k--", lw=1.2, label=r"$\chi^2_2$ (Wilks)")
    for lab, T, col in (("Production", d.loc[h0, "prod_T"], "C1"), ("Blind P1", f.loc[h0, "T"], "C0")):
        T = np.sort(T.to_numpy())
        sf = 1.0 - np.arange(1, len(T) + 1) / len(T)
        ax.step(T, np.clip(sf, 1.0 / len(T) / 2, 1), where="post", color=col, lw=1.4, label=lab)
    ax.set_yscale("log")
    ax.set_xlim(0, 16)
    ax.set_ylim(1.0 / h0.sum() / 2, 1.05)
    ax.set_xlabel(r"$c$")
    ax.set_ylabel(r"$P_{H_0}(T>c)$")
    ax.set_title(f"Null distribution, {int(h0.sum())} H0 events")
    ax.legend(frameon=False)
    save(fig, out_dir, "fig1_null_survival")
    q = [0.5, 0.9, 0.95, 0.99]
    print("[null] cuantiles 50/90/95/99  P1:", np.round(np.quantile(f.loc[h0, "T"], q), 2).tolist(),
          "| prod:", np.round(np.quantile(d.loc[h0, "prod_T"], q), 2).tolist(),
          "| chi2_2:", np.round(chi2dist.ppf(q, 2), 2).tolist())

    # ---------- 2. ganancia de minimizacion ----------
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    bins = np.concatenate([-np.logspace(3, -2, 26), [0], np.logspace(-2, 3, 26)])
    for ax, (lab, m) in zip(axes, (("H0-generated", h0), ("H1-generated", h1))):
        for hyp, col in (("h0", "C3"), ("h1", "C0")):
            dd = (f.loc[m, f"chi2_{hyp}"] - d.loc[m, f"prod_chi2_{hyp}"]).clip(-999, 999)
            ax.hist(dd, bins=bins, histtype="step", lw=1.4, color=col,
                    label=fr"$\chi^2_{{H_{hyp[1]}}}$: P1 better in {int((dd < -0.01).sum())}, "
                          fr"worse in {int((dd > 0.01).sum())}")
        ax.set_xscale("symlog", linthresh=1e-2)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel(r"$\chi^2_{\rm P1}-\chi^2_{\rm production}$")
        ax.set_title(f"{lab} ({int(m.sum())})")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("events")
    save(fig, out_dir, "fig2_chi2_gain")

    # ---------- 3. T(P1) vs T(produccion) en H1 ----------
    fig, ax = plt.subplots(figsize=(5.0, 4.8))
    tp, tb = d.loc[h1, "prod_T"], f.loc[h1, "T"]
    det_p, det_b = tp > args.c_ref, tb > args.c_ref
    groups = ((det_p & det_b, "both detect", "0.6"), (~det_p & ~det_b, "neither", "0.8"),
              (det_p & ~det_b, "production only", "C3"), (~det_p & det_b, "P1 only", "C0"))
    for m, lab, col in groups:
        ax.scatter(tp[m], tb[m], s=8, color=col, label=f"{lab} ({int(m.sum())})", zorder=3 if col[0] == "C" else 2)
    lim = [-10, max(tp.max(), tb.max()) * 1.5]
    ax.plot(lim, lim, "k-", lw=0.7)
    ax.axvline(args.c_ref, color="k", ls=":", lw=0.8)
    ax.axhline(args.c_ref, color="k", ls=":", lw=0.8)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"$T$ production (truth-started)")
    ax.set_ylabel(r"$T$ blind policy P1")
    ax.set_title(f"H1-generated events, $c={args.c_ref}$ (indicative)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, out_dir, "fig3_T_comparison")
    print(f"[H1] detecciones a c={args.c_ref}: P1 {int(det_b.sum())}, produccion {int(det_p.sum())}")

    # ---------- 4. costo ----------
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for lab, m, col in (("H0", h0, "C1"), ("H1", h1, "C0")):
        axes[0].hist(f.loc[m, "n_trf"], bins=np.arange(0, 121, 4), histtype="step", lw=1.4, color=col,
                     label=f"{lab}: S3 skipped in {int(f.loc[m, 's3_skipped'].sum())}/{int(m.sum())}")
        tot = f.loc[m, "time_s"] + d.loc[m, "grid_s"]
        axes[1].hist(tot, bins=np.logspace(0, 3, 40), histtype="step", lw=1.4, color=col,
                     label=f"{lab}: median {np.median(tot):.0f} s")
    axes[0].set_xlabel("TRF fits per event")
    axes[1].set_xlabel("TRF + grid time per event [s]")
    axes[1].set_xscale("log")
    for ax in axes:
        ax.set_ylabel("events")
        ax.legend(frameon=False, fontsize=8)
    save(fig, out_dir, "fig4_cost")


if __name__ == "__main__":
    main()
