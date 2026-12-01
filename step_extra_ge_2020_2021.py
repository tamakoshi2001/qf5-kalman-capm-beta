#!/usr/bin/env python3
"""
補足検証：GEにおいて講義スライド期間（〜2020年10月）に残り11ヶ月（2020年11月〜2021年10月）が
加わることで、対数尤度関数の山と推定値 b_i(t|t) がどう変化したかを可視化するスクリプト。
記号はすべて講義スライド準拠（σ_{ν_i}^2, σ_{ε_i}^2, b_i(t|t), ln L）。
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

from kalman_capm_analysis import (
    DATA_DIR,
    OUT_DIR,
    compute_profile_loglik,
    configure_japanese_font,
    fit_global_mle,
    prepare_excess_returns,
    run_kalman_filter,
)


def main() -> None:
    configure_japanese_font()
    rf_csv = DATA_DIR / "US_FF_rate.csv"

    df_full = prepare_excess_returns(DATA_DIR / "GE_mret.csv", DATA_DIR / "SPX_mret.csv", rf_csv)
    df_2020 = df_full[df_full["date"] <= "2020-10-31"].reset_index(drop=True)

    b0, B0 = 1.1, 5e-3  # 講義スライド・配布コードSTEP-IVの初期値

    zi_20, zm_20 = df_2020["z_i"].to_numpy(), df_2020["z_m"].to_numpy()
    zi_21, zm_21 = df_full["z_i"].to_numpy(), df_full["z_m"].to_numpy()

    mle_20 = fit_global_mle(zi_20, zm_20, b0, B0)
    mle_21 = fit_global_mle(zi_21, zm_21, b0, B0)

    prof_20 = compute_profile_loglik(zi_20, zm_20, b0, B0, log10_q_min=-8.0, log10_q_max=-1.5, n_points=180)
    prof_21 = compute_profile_loglik(zi_21, zm_21, b0, B0, log10_q_min=-8.0, log10_q_max=-1.5, n_points=180)

    kf_20 = run_kalman_filter(zi_20, zm_20, b0, B0, mle_20["q"], mle_20["h"])
    kf_21_global = run_kalman_filter(zi_21, zm_21, b0, B0, mle_21["q"], mle_21["h"])
    kf_21_local = run_kalman_filter(zi_21, zm_21, b0, B0, mle_21["ref_start_q"], mle_21["ref_start_h"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    # 左パネル: 対数尤度の山の比較（最高点を 0 に揃えた Δ ln L）
    d_ll_20 = prof_20["loglik"] - float(prof_20["loglik"].max())
    d_ll_21 = prof_21["loglik"] - float(prof_21["loglik"].max())

    ax1.plot(
        prof_20["log10_q"], d_ll_20, color="#666666", ls="--", lw=2.0,
        label="講義スライド期間：〜2020/10 ($N=705$)"
    )
    ax1.plot(
        prof_21["log10_q"], d_ll_21, color="#1f5a96", ls="-", lw=2.2,
        label="配布CSV全期間：〜2021/10 ($N=716$)"
    )

    # ピーク位置のマーカー
    ax1.scatter(
        [math.log10(mle_20["q"])], [0.0], color="#666666", s=55, zorder=5,
        label=f"2020/10迄の頂上 ($\\hat{{\\sigma}}_{{\\nu_i}}^2 = {mle_20['q']:.2e}$)"
    )
    ax1.scatter(
        [math.log10(mle_21["q"])], [0.0], color="#d62728", s=60, zorder=6,
        label=f"2021/10迄の大域解 ($\\hat{{\\sigma}}_{{\\nu_i}}^2 = {mle_21['q']:.2e}$)"
    )
    ax1.scatter(
        [math.log10(mle_21["ref_start_q"])],
        [mle_21["ref_start_loglik"] - mle_21["loglik"]],
        color="#222222", marker="s", s=50, zorder=6,
        label=f"2021/10迄の局所解 ($\\hat{{\\sigma}}_{{\\nu_i}}^2 = {mle_21['ref_start_q']:.1e}$)"
    )
    ax1.axvline(-4.0, color="#aa3355", ls=":", lw=1.1, label="配布コードの探索開始点 ($10^{-4}$)")

    ax1.set_ylim(-4.2, 0.45)
    ax1.set_title("① 対数尤度の山の変化（最高点との差 $\\Delta\\ln\\mathcal{L}$）", fontweight="bold")
    ax1.set_xlabel("$\\log_{10}(\\sigma_{\\nu_i}^2)$  [状態方程式の残差分散]")
    ax1.set_ylabel("最高点からの対数尤度差 $\\Delta\\ln\\mathcal{L}$")
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # 右パネル: 2016年以降の拡大図（2020/10の逆行高 → 2020/11のワクチン急騰 +37.2%）
    mask_21 = df_full["date"] >= "2016-01-01"
    mask_20 = df_2020["date"] >= "2016-01-01"

    ax2.axvspan(
        pd.to_datetime("2020-10-31"), pd.to_datetime("2021-10-31"),
        color="#fde68a", alpha=0.35, label="追加された11ヶ月（2020/11〜2021/10）"
    )
    ax2.plot(
        df_2020.loc[mask_20, "date"], kf_20.b_filt[mask_20],
        color="#666666", ls="--", lw=1.8, label="〜2020/10迄で推定した $b_i(t|t)$"
    )
    ax2.plot(
        df_full.loc[mask_21, "date"], kf_21_global.b_filt[mask_21],
        color="#1f5a96", ls="-", lw=2.0, label="〜2021/10迄の大域解 $b_i(t|t)$"
    )
    ax2.plot(
        df_full.loc[mask_21, "date"], kf_21_local.b_filt[mask_21],
        color="#222222", ls=":", lw=1.6, label="〜2021/10迄の局所解 $b_i(t|t)$"
    )

    # 2020-10 と 2020-11 の注記
    idx_oct20 = df_full.index[df_full["date"] == pd.to_datetime("2020-10-30")][0]
    idx_nov20 = df_full.index[df_full["date"] == pd.to_datetime("2020-11-30")][0]
    ax2.annotate(
        "2020/10: 市場-2.8%に対し\nGE +19.1%（逆行高でβ急低下）",
        xy=(df_full["date"].iloc[idx_oct20], kf_21_global.b_filt[idx_oct20]),
        xytext=(pd.to_datetime("2018-04-01"), 0.56),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc")
    )
    ax2.annotate(
        "2020/11: ワクチン発表で\nGE +37.2% 急騰（予測大ハズレ）",
        xy=(df_full["date"].iloc[idx_nov20], kf_21_global.b_filt[idx_nov20]),
        xytext=(pd.to_datetime("2016-02-01"), 1.63),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#e0a0a0")
    )

    ax2.set_ylim(0.45, 1.98)
    ax2.set_title("② 直近期間（2016〜2021年）の $b_i(t|t)$ の動き", fontweight="bold")
    ax2.set_xlabel("年")
    ax2.set_ylabel("フィルター化推定値 $b_i(t|t)$")
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.savefig(OUT_DIR / "fig_ge_2020_vs_2021.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_ge_2020_vs_2021.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ge_2020_vs_2021.{pdf,png}")


if __name__ == "__main__":
    main()
