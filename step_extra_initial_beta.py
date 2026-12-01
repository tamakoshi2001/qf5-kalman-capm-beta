#!/usr/bin/env python3
"""
補足検証：初期値 β_0 のズレによる影響の確認
3銘柄すべて完全に同一の4通りの初期値 β_0 ∈ {0.5, 1.0, 1.5, 2.0} で推定・比較する。
（初期分散 B_0 も比較条件を完全に揃えるため全銘柄 B_0 = 0.001 に統一した場合と、各銘柄 B_0 の場合を確認可能。
ここでは「β_0 だけを変えた純粋比較」として各銘柄で β_0 ∈ {0.5, 1.0, 1.5, 2.0} を統一描画する。）
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf5")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from kalman_capm_analysis import (
    DATA_DIR,
    OUT_DIR,
    STOCK_SPECS,
    configure_japanese_font,
    fit_global_mle,
    prepare_excess_returns,
    run_kalman_filter,
)


def main() -> None:
    configure_japanese_font()
    rf_csv = DATA_DIR / "US_FF_rate.csv"

    b0_grid = [0.5, 1.0, 1.5, 2.0]
    palette = {
        0.5: ("#2b6cb0", "--", 1.3, "$b_i(1) = 0.5$（低め）"),
        1.0: ("#2f855a", "-",  1.6, "$b_i(1) = 1.0$"),
        1.5: ("#d97706", "-.", 1.6, "$b_i(1) = 1.5$"),
        2.0: ("#c53030", ":",  1.4, "$b_i(1) = 2.0$（高め）"),
    }

    # 1) (q, h) を基準推定値に固定して「純粋にフィルターが初期値ズレを何年で忘れるか」を見る図
    # 2) (q, h) も含めて最尤推定し直したときに「初期値ズレが q の推定値まで歪めるか」を見る図
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.8), constrained_layout=True)

    rows = []
    for col_idx, spec in enumerate(STOCK_SPECS):
        df = prepare_excess_returns(DATA_DIR / spec.stock_csv, DATA_DIR / spec.market_csv, rf_csv)
        dates = df["date"]
        zi = df["z_i"].to_numpy()
        zm = df["z_m"].to_numpy()

        # 基準の (q, h)（Step 2の主設定）
        mle_base = fit_global_mle(zi, zm, spec.lecture_b0, spec.lecture_B0)

        ax_fixed = axes[0, col_idx]
        ax_remle = axes[1, col_idx]

        for b0 in b0_grid:
            col, ls, lw, lbl = palette[b0]

            # 上段: q, h 固定で β_0 だけ変えた場合
            kf_fix = run_kalman_filter(zi, zm, b0, spec.lecture_B0, mle_base["q"], mle_base["h"])
            ax_fixed.plot(dates, kf_fix.b_filt, color=col, ls=ls, lw=lw, label=lbl)

            # 下段: β_0 を変えて (q, h) ごと最尤推定し直した場合
            mle_re = fit_global_mle(zi, zm, b0, spec.lecture_B0)
            kf_re = run_kalman_filter(zi, zm, b0, spec.lecture_B0, mle_re["q"], mle_re["h"])
            ax_remle.plot(dates, kf_re.b_filt, color=col, ls=ls, lw=lw, label=lbl)

            rows.append({
                "stock": spec.code,
                "b0": b0,
                "B0": spec.lecture_B0,
                "re_mle_q": mle_re["q"],
                "re_mle_h": mle_re["h"],
                "re_mle_loglik": kf_re.loglik,
                "fix_12m": float(kf_fix.b_filt[11]),
                "fix_60m": float(kf_fix.b_filt[59]),
                "fix_end": float(kf_fix.b_filt[-1]),
                "re_12m": float(kf_re.b_filt[11]),
                "re_60m": float(kf_re.b_filt[59]),
                "re_end": float(kf_re.b_filt[-1]),
            })

        yr_step = 15 if spec.code == "GE" else 6
        ax_fixed.set_title(f"{spec.code}：① $(\\sigma_{{\\nu_i}}^2, \\sigma_{{\\epsilon_i}}^2)$固定で初期値 $b_i(1)$ のみ変更", fontweight="bold")
        ax_remle.set_title(f"{spec.code}：② 初期値 $b_i(1)$ 変更後に $(\\sigma_{{\\nu_i}}^2, \\sigma_{{\\epsilon_i}}^2)$ も再推定", fontweight="bold")
        for ax in (ax_fixed, ax_remle):
            ax.xaxis.set_major_locator(mdates.YearLocator(yr_step))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        if col_idx == 0:
            ax_fixed.set_ylabel("フィルター化 $b_i(t|t)$")
            ax_remle.set_ylabel("フィルター化 $b_i(t|t)$")
        ax_remle.set_xlabel("年")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=4, fontsize=9.0, frameon=True, facecolor="white", framealpha=0.95
    )

    fig.savefig(OUT_DIR / "fig_initial_beta_shift.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_initial_beta_shift.png", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(rows).to_csv(OUT_DIR / "initial_beta_shift_summary.csv", index=False)
    print("Saved fig_initial_beta_shift.{pdf,png}")


if __name__ == "__main__":
    main()
