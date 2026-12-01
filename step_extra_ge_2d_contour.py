#!/usr/bin/env python3
"""
第4章：GEのデータ期間延長（〜2020年10月 vs 〜2021年10月）に伴う
1. 2変数対数尤度関数 ln L(σ_{ν_i}^2, σ_{ε_i}^2) の等高線マップと探索軌跡 (fig_ge_2d_contour)
2. 直近期間（2016〜2021年）のフィルター化推定値 b_i(t|t) の拡大推移図 (fig_ge_recent_beta)
を出力するスクリプト。記号はすべて講義スライド準拠。
"""

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf5")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

from kalman_capm_analysis import (
    DATA_DIR,
    OUT_DIR,
    configure_japanese_font,
    fit_global_mle,
    prepare_excess_returns,
    run_kalman_filter,
)


def compute_surface_and_path(
    zi: np.ndarray,
    zm: np.ndarray,
    b0: float,
    B0: float,
    l10_nu_grid: np.ndarray,
    l10_eps_grid: np.ndarray,
):
    Z = np.empty((len(l10_eps_grid), len(l10_nu_grid)), dtype=float)
    for r, l10_e in enumerate(l10_eps_grid):
        h = 10.0 ** float(l10_e)
        for c, l10_n in enumerate(l10_nu_grid):
            q = 10.0 ** float(l10_n)
            Z[r, c] = run_kalman_filter(zi, zm, b0, B0, q, h).loglik

    path = [(math.log(1e-4), math.log(1e-5))]

    def neg_ll(params):
        return -run_kalman_filter(
            zi, zm, b0, B0, math.exp(float(params[0])), math.exp(float(params[1]))
        ).loglik

    def cb(xk):
        path.append((float(xk[0]), float(xk[1])))

    optimize.minimize(
        neg_ll,
        x0=np.array([math.log(1e-4), math.log(1e-5)]),
        method="L-BFGS-B",
        callback=cb,
        options={"ftol": 1e7 * np.finfo(float).eps, "gtol": 1e-5},
    )
    path_l10 = np.array([(p[0] / math.log(10.0), p[1] / math.log(10.0)) for p in path])
    return Z, path_l10


def main() -> None:
    configure_japanese_font()
    rf_csv = DATA_DIR / "US_FF_rate.csv"
    df_full = prepare_excess_returns(DATA_DIR / "GE_mret.csv", DATA_DIR / "SPX_mret.csv", rf_csv)
    df_2020 = df_full[df_full["date"] <= "2020-10-31"].reset_index(drop=True)

    b0, B0 = 1.1, 5e-3
    zi_20, zm_20 = df_2020["z_i"].to_numpy(), df_2020["z_m"].to_numpy()
    zi_21, zm_21 = df_full["z_i"].to_numpy(), df_full["z_m"].to_numpy()

    mle_20 = fit_global_mle(zi_20, zm_20, b0, B0)
    mle_21 = fit_global_mle(zi_21, zm_21, b0, B0)

    # 1. 2変数対数尤度関数の等高線マップと探索軌跡
    l10_nu = np.linspace(-8.0, -1.8, 95)
    l10_eps = np.linspace(-2.75, -2.35, 75)

    Z20, path20 = compute_surface_and_path(zi_20, zm_20, b0, B0, l10_nu, l10_eps)
    Z21, path21 = compute_surface_and_path(zi_21, zm_21, b0, B0, l10_nu, l10_eps)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
    levels_fill = np.array([-15.0, -10.0, -6.0, -4.0, -2.5, -1.5, -0.8, -0.4, -0.2, -0.08, -0.02, 0.0])

    for ax, Z, mle, path_l10, title, is_2021 in [
        (ax1, Z20, mle_20, path20, "① 講義スライド期間：〜2020/10 ($N=705$)\n【単一の山頂へ右折して収束】", False),
        (ax2, Z21, mle_21, path21, "② 配布CSV全期間：〜2021/10 ($N=716$)\n【尾根が2峰に分かれ左の局所解へ収束】", True),
    ]:
        dZ = np.clip(Z - mle["loglik"], levels_fill[0], 0.0)
        cf = ax.contourf(l10_nu, l10_eps, dZ, levels=levels_fill, cmap="YlGnBu", extend="min")
        cs = ax.contour(
            l10_nu, l10_eps, dZ,
            levels=[-6.0, -3.0, -1.0, -0.3, -0.08, -0.02],
            colors="#223344", linewidths=0.75, alpha=0.75,
        )
        ax.clabel(cs, fmt="%.2f", fontsize=7.2)

        ax.plot(
            path_l10[:, 0], path_l10[:, 1], color="#aa2244", lw=1.7, marker="o", ms=3.5,
            label="開始点 $(10^{-4}, 10^{-5})$ からの探索軌跡"
        )
        ax.scatter(
            [math.log10(mle["q"])], [math.log10(mle["h"])],
            color="#d62728", edgecolors="white", s=85, zorder=7,
            label=f"大域解 ($\\hat{{\\sigma}}_{{\\nu_i}}^2={mle['q']:.2e}$)"
        )
        if is_2021:
            ax.scatter(
                [math.log10(mle["ref_start_q"])], [math.log10(mle["ref_start_h"])],
                color="#111111", edgecolors="white", marker="s", s=75, zorder=7,
                label=f"局所解 ($\\hat{{\\sigma}}_{{\\nu_i}}^2={mle['ref_start_q']:.1e}$)"
            )

        ax.set_xlim(-8.0, -1.8)
        ax.set_ylim(-2.75, -2.35)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("$\\log_{10}(\\sigma_{\\nu_i}^2)$  [状態方程式の残差分散]")
        ax.set_ylabel("$\\log_{10}(\\sigma_{\\epsilon_i}^2)$  [観測方程式の残差分散]")
        ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    cbar = fig.colorbar(cf, ax=[ax1, ax2], shrink=0.88, pad=0.02)
    cbar.set_label("最高点からの対数尤度差 $\\Delta\\ln\\mathcal{L}(\\sigma_{\\nu_i}^2, \\sigma_{\\epsilon_i}^2)$")

    fig.savefig(OUT_DIR / "fig_ge_2d_contour.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_ge_2d_contour.png", bbox_inches="tight")
    plt.close(fig)

    # 2. 直近期間（2016〜2021年）の b_i(t|t) 拡大図（単独横長できれいに配置）
    kf_20 = run_kalman_filter(zi_20, zm_20, b0, B0, mle_20["q"], mle_20["h"])
    kf_21_global = run_kalman_filter(zi_21, zm_21, b0, B0, mle_21["q"], mle_21["h"])
    kf_21_local = run_kalman_filter(zi_21, zm_21, b0, B0, mle_21["ref_start_q"], mle_21["ref_start_h"])

    fig2, ax = plt.subplots(figsize=(8.8, 3.3), constrained_layout=True)
    mask_21 = df_full["date"] >= "2016-01-01"
    mask_20 = df_2020["date"] >= "2016-01-01"

    ax.axvspan(
        pd.to_datetime("2020-10-31"), pd.to_datetime("2021-10-31"),
        color="#fde68a", alpha=0.38, label="追加された11ヶ月（2020/11〜2021/10）"
    )
    ax.plot(
        df_2020.loc[mask_20, "date"], kf_20.b_filt[mask_20],
        color="#666666", ls="--", lw=1.7, label="〜2020/10迄で推定した $b_i(t|t)$"
    )
    ax.plot(
        df_full.loc[mask_21, "date"], kf_21_global.b_filt[mask_21],
        color="#1f5a96", ls="-", lw=2.0, label="〜2021/10迄の大域解 $b_i(t|t)$"
    )
    ax.plot(
        df_full.loc[mask_21, "date"], kf_21_local.b_filt[mask_21],
        color="#222222", ls=":", lw=1.6, label="〜2021/10迄の局所解 $b_i(t|t)$"
    )

    idx_oct20 = df_full.index[df_full["date"] == pd.to_datetime("2020-10-30")][0]
    idx_nov20 = df_full.index[df_full["date"] == pd.to_datetime("2020-11-30")][0]
    ax.annotate(
        "2020/10: 市場 -2.8% に対し GE +19.1%\n（逆行高により予測 β が 0.75 へ急低下）",
        xy=(df_full["date"].iloc[idx_oct20], kf_21_global.b_filt[idx_oct20]),
        xytext=(pd.to_datetime("2017-11-01"), 0.53),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc")
    )
    ax.annotate(
        "2020/11: ワクチン発表で GE +37.2% 急騰\n（直前の β 引き下げが裏目に出て特大の予測誤差）",
        xy=(df_full["date"].iloc[idx_nov20], kf_21_global.b_filt[idx_nov20]),
        xytext=(pd.to_datetime("2016-02-15"), 1.56),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#e0a0a0")
    )

    ax.set_ylim(0.42, 1.88)
    ax.set_title("GE：直近期間（2016〜2021年）におけるフィルター化推定値 $b_i(t|t)$ の推移", fontweight="bold")
    ax.set_xlabel("年")
    ax.set_ylabel("$b_i(t|t)$")
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig2.savefig(OUT_DIR / "fig_ge_recent_beta.pdf", bbox_inches="tight")
    fig2.savefig(OUT_DIR / "fig_ge_recent_beta.png", bbox_inches="tight")
    plt.close(fig2)
    print("Saved fig_ge_2d_contour.{pdf,png} and fig_ge_recent_beta.{pdf,png}")


if __name__ == "__main__":
    main()
