#!/usr/bin/env python3
"""
Step 1: 配布コード (KF_UT_2026.R) のベーシックな推定をそのままPythonで再現するスクリプト
- GE / SPX（配布コードのデフォルト設定: STEP-III B_0=1e-3, STEP-IV β_0=1.1, B_0=5e-3）
- 参考として GS / SPX (β_0=1.5, B_0=1e-3), AMZN / IXIC (β_0=1.0, B_0=1e-3) も同形式で出力
出力する4つの基本グラフ（配布コードの fig1〜fig4 に対応）:
  1. CAPM-Beta(t) の推移
  2. Variance of CAPM-Beta(t) [B_t] の推移
  3. Observed - Forecasted [予測誤差 v_t] の推移
  4. Variance of Forecasted Error [V_t] の推移
"""

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf5")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BASIC_DIR = BASE_DIR / "output_basic"
BASIC_DIR.mkdir(parents=True, exist_ok=True)

available = {f.name for f in fm.fontManager.ttflist}
font_name = next((c for c in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"] if c in available), "sans-serif")
plt.rcParams.update({
    "font.family": font_name,
    "axes.unicode_minus": False,
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def kf_step(z_i: float, z_m: float, beta_prev: float, B_prev: float, q: float, h: float):
    """配布コード STEP-I: KF_for_CAPM_beta_i と同一の1時点更新"""
    beta_forecast = beta_prev
    B_forecast = B_prev + q
    v_i = z_i - beta_forecast * z_m
    V_i = z_m * B_forecast * z_m + h
    K = B_forecast * z_m / V_i
    beta_filtered = beta_forecast + K * v_i
    B_filtered = (1.0 - K * z_m) * B_forecast
    return beta_filtered, B_filtered, v_i, V_i, K


def prepare_data(stock_file: str, market_file: str) -> pd.DataFrame:
    """配布コード STEP-II: PrepareData と同一の前処理"""
    rf = pd.read_csv(DATA_DIR / "US_FF_rate.csv")
    rm = pd.read_csv(DATA_DIR / market_file)
    ri = pd.read_csv(DATA_DIR / stock_file)

    rf_df = pd.DataFrame({"date": pd.to_datetime(rf.iloc[:, 0]), "rf": rf.iloc[:, 1].astype(float)})
    rm_df = pd.DataFrame({"date": pd.to_datetime(rm.iloc[:, 0]), "ret_m": rm.iloc[:, 1].astype(float)})
    ri_df = pd.DataFrame({"date": pd.to_datetime(ri.iloc[:, 0]), "ret_i": ri.iloc[:, 1].astype(float)})

    df = ri_df.merge(rf_df, on="date").merge(rm_df, on="date").sort_values("date").reset_index(drop=True)
    rf_m = (1.0 + df["rf"]) ** (1.0 / 12.0) - 1.0
    df["z_i"] = df["ret_i"] - rf_m
    df["z_m"] = df["ret_m"] - rf_m
    return df


def run_filter_loop(z_i: np.ndarray, z_m: np.ndarray, b0: float, B0: float, q: float, h: float):
    n = len(z_i)
    beta_arr = np.zeros(n + 1)
    B_arr = np.zeros(n + 1)
    v_arr = np.zeros(n)
    V_arr = np.zeros(n)

    beta_arr[0] = b0
    B_arr[0] = B0

    for i in range(n):
        bf, Bf, vi, Vi, _ = kf_step(z_i[i], z_m[i], beta_arr[i], B_arr[i], q, h)
        beta_arr[i + 1] = bf
        B_arr[i + 1] = Bf
        v_arr[i] = vi
        V_arr[i] = Vi

    loglik = -0.5 * n * math.log(2.0 * math.pi) - 0.5 * float(np.sum(np.log(V_arr) + (v_arr ** 2) / V_arr))
    return beta_arr, B_arr, v_arr, V_arr, loglik


def run_basic_case(name: str, title_jp: str, stock_csv: str, mkt_csv: str, b0_mle: float, B0_mle: float, b0_plot: float, B0_plot: float):
    df = prepare_data(stock_csv, mkt_csv)
    z_i = df["z_i"].to_numpy()
    z_m = df["z_m"].to_numpy()
    dates = df["date"]
    n = len(df)

    # STEP-III: optim(c(log(1e-4), log(1e-5)), ..., method="L-BFGS-B")
    # ※Rの optim(L-BFGS-B) デフォルト収束判定 factr=1e7 と同等の設定
    def neg_ll(params):
        q = math.exp(float(params[0]))
        h = math.exp(float(params[1]))
        _, _, _, _, ll = run_filter_loop(z_i, z_m, b0_mle, B0_mle, q, h)
        return -ll

    opt = optimize.minimize(
        neg_ll,
        x0=np.array([math.log(1e-4), math.log(1e-5)]),
        method="L-BFGS-B",
        options={"ftol": 1e7 * np.finfo(float).eps, "gtol": 1e-5},
    )
    q_hat = math.exp(float(opt.x[0]))
    h_hat = math.exp(float(opt.x[1]))

    # STEP-IV: 推定された q_hat, h_hat でフィルタリングと4図描画
    beta_arr, B_arr, v_arr, V_arr, ll_plot = run_filter_loop(z_i, z_m, b0_plot, B0_plot, q_hat, h_hat)
    jb_stat, jb_p = stats.jarque_bera(v_arr)

    print(f"=== {name} ===")
    print(f"N = {n} ({dates.iloc[0].strftime('%Y-%m')} .. {dates.iloc[-1].strftime('%Y-%m')})")
    print(f"q (sigma_nu^2) = {q_hat:.6e}, h (sigma_eps^2) = {h_hat:.6e}, logLik(MLE) = {-opt.fun:.4f}")
    print(f"Jarque-Bera on v_i: X-squared = {jb_stat:.2f}, p-value = {jb_p:.3e}")

    # 配布コードの fig1〜fig4 を2×2の1枚にまとめて見やすく出力（個別にも出力）
    # 配布コードと同じ添字 Beta_i[1:N], B_i[1:N] (= beta_arr[:n], B_arr[:n])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    fig.suptitle(
        f"配布コード準拠のベーシック推定：{title_jp}\n"
        f"($\\hat{{\\sigma}}_\\nu^2 = {q_hat:.2e}$, $\\hat{{\\sigma}}_\\varepsilon^2 = {h_hat:.2e}$, "
        f"Jarque-Bera $\\chi^2 = {jb_stat:.1f}$, $p = {jb_p:.1e}$)",
        fontsize=11.5, fontweight="bold"
    )

    # fig1: CAPM-Beta(t)
    ax1 = axes[0, 0]
    ax1.plot(dates, beta_arr[:n], color="#1f5a96", lw=1.4)
    ax1.set_title("fig1: CAPM-Beta(t) の推移", fontweight="bold")
    ax1.set_xlabel("YEAR")
    ax1.set_ylabel("CAPM-Beta(t)")

    # fig2: Variance of CAPM-Beta(t)
    ax2 = axes[0, 1]
    ax2.plot(dates, B_arr[:n], color="#2b7a4b", lw=1.4)
    ax2.set_title("fig2: βの予測誤差分散 B(t) の推移", fontweight="bold")
    ax2.set_xlabel("YEAR")
    ax2.set_ylabel("Variance of CAPM-Beta(t)")

    # fig3: v_i (Observed - Forecasted)
    ax3 = axes[1, 0]
    ax3.plot(dates, v_arr, color="#444444", lw=0.9)
    ax3.axhline(0.0, color="#d62728", ls="--", lw=0.8)
    ax3.set_title("fig3: 1期先予測誤差 v(t) = Observed - Forecasted", fontweight="bold")
    ax3.set_xlabel("YEAR")
    ax3.set_ylabel("Observed - Forecasted")

    # fig4: V_i (Variance of Forecasted Error)
    ax4 = axes[1, 1]
    ax4.plot(dates, V_arr, color="#b85014", lw=1.2)
    ax4.set_title("fig4: 予測誤差の分散 V(t) の推移", fontweight="bold")
    ax4.set_xlabel("YEAR")
    ax4.set_ylabel("Variance of Forecasted Error")

    yr_step = 10 if name == "GE" else 5
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(mdates.YearLocator(yr_step))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    out_png = BASIC_DIR / f"basic_4plots_{name}.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # 1. 配布コードそのままのデフォルト設定 (GE: STEP-III B0=1e-3, STEP-IV B0=5e-3)
    run_basic_case("GE", "GE vs S&P 500（配布コード初期設定そのまま）", "GE_mret.csv", "SPX_mret.csv", 1.1, 1e-3, 1.1, 5e-3)
    # 2. 配布コードのコメントにある GS 設定 (Beta_i[1]=1.5, B_i[1]=1e-3)
    run_basic_case("GS", "GS vs S&P 500（配布コード記載の初期値 β0=1.5）", "GS_mret.csv", "SPX_mret.csv", 1.5, 1e-3, 1.5, 1e-3)
    # 3. 配布コードのコメントにある AMZN 設定 (Beta_i[1]=1.0, B_i[1]=1e-3)
    run_basic_case("AMZN", "AMZN vs NASDAQ（配布コード記載の初期値 β0=1.0）", "AMZN_mret.csv", "IXIC_mret.csv", 1.0, 1e-3, 1.0, 1e-3)
