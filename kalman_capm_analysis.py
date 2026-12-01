#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第5回課題
カルマンフィルターによる時変CAPM βの推定・尤度形状検証・前提条件診断スクリプト

配布Rコード (KF_UT_2026.R) と同一の状態空間モデル・月次超過リターン定義をPythonで再実装し、
1. 3銘柄（GE/SPX, GS/SPX, AMZN/IXIC）の大域的最尤推定（Global MLE）と状態推定
2. プロファイル対数尤度による単峰性・双峰性および局所解の検証
3. 初期状態（事前分布 β_0, B_0）に対する感度分析と Pile-up 問題の検証
4. 標準化予測誤差 e_t = v_t / sqrt(V_t) に対する前提条件検定（正規性・無相関性・等分散性）
を実行し、CSV・JSON要約および組版用ベクター図（PDF）・確認用画像（PNG）を出力する。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# サンドボックス内でも高速にフォントキャッシュを利用できるよう /tmp を指定
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf5")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats


# ==============================================================================
# 0. パス・フォント・描画スタイルの設定
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "output_py"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def configure_japanese_font() -> str:
    """macOS環境で利用可能な日本語フォントを自動選択してMatplotlibに設定する。"""
    candidates = [
        "Hiragino Sans",
        "Hiragino Maru Gothic Pro",
        "Hiragino Mincho ProN",
        "YuGothic",
        "Yu Gothic",
        "AppleGothic",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "sans-serif")
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "pdf.fonttype": 42,  # TrueType埋め込み（LuaLaTeX貼り付け時に文字化けしない）
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })
    return chosen


# ==============================================================================
# 1. データ読み込み・月次超過リターン作成（KF_UT_2026.R STEP-II 準拠）
# ==============================================================================
@dataclass
class StockSpec:
    code: str
    label_jp: str
    stock_csv: str
    market_code: str
    market_csv: str
    lecture_b0: float
    lecture_B0: float


STOCK_SPECS: List[StockSpec] = [
    StockSpec("GE", "GE（ゼネラル・エレクトリック）／S&P 500", "GE_mret.csv", "SPX", "SPX_mret.csv", 1.1, 5e-3),
    StockSpec("GS", "GS（ゴールドマン・サックス）／S&P 500", "GS_mret.csv", "SPX", "SPX_mret.csv", 1.5, 1e-3),
    StockSpec("AMZN", "AMZN（アマゾン）／NASDAQ総合", "AMZN_mret.csv", "IXIC", "IXIC_mret.csv", 1.0, 1e-3),
]


def prepare_excess_returns(
    stock_csv: Path,
    market_csv: Path,
    rf_csv: Path,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    配布Rコードと同様に年率FF金利を (1 + r_f)^(1/12) - 1 で月次化し、
    個別株・市場指数の月次超過リターン z_i, z_m を日付で内部結合して返す。
    """
    rf = pd.read_csv(rf_csv)
    ri = pd.read_csv(stock_csv)
    rm = pd.read_csv(market_csv)

    rf_df = pd.DataFrame({"date": pd.to_datetime(rf.iloc[:, 0]), "rf_ann": rf.iloc[:, 1].astype(float)})
    ri_df = pd.DataFrame({"date": pd.to_datetime(ri.iloc[:, 0]), "ret_i": ri.iloc[:, 1].astype(float)})
    rm_df = pd.DataFrame({"date": pd.to_datetime(rm.iloc[:, 0]), "ret_m": rm.iloc[:, 1].astype(float)})

    df = ri_df.merge(rm_df, on="date").merge(rf_df, on="date").sort_values("date").reset_index(drop=True)
    if end_date is not None:
        df = df[df["date"] <= pd.to_datetime(end_date)].reset_index(drop=True)

    df["rf_monthly"] = (1.0 + df["rf_ann"]) ** (1.0 / 12.0) - 1.0
    df["z_i"] = df["ret_i"] - df["rf_monthly"]
    df["z_m"] = df["ret_m"] - df["rf_monthly"]
    return df


# ==============================================================================
# 2. カルマンフィルターと対数尤度・最尤推定（KF_UT_2026.R STEP-I, III 準拠＋改良）
# ==============================================================================
@dataclass
class FilterResult:
    b_pred: np.ndarray       # 1期先予測 b_{t|t-1}
    B_pred: np.ndarray       # 1期先予測分散 B_{t|t-1}
    b_filt: np.ndarray       # フィルター化推定 b_{t|t}
    B_filt: np.ndarray       # フィルター化分散 B_{t|t}
    v: np.ndarray            # 1期先予測誤差 v_t = z_{i,t} - b_{t|t-1} z_{m,t}
    V: np.ndarray            # 予測誤差分散 V_t = z_{m,t}^2 B_{t|t-1} + h
    K: np.ndarray            # カルマンゲイン K_t = B_{t|t-1} z_{m,t} / V_t
    std_innov: np.ndarray    # 標準化予測誤差 e_t = v_t / sqrt(V_t)
    loglik: float            # 対数尤度
    q: float                 # 状態誤差分散 sigma_nu^2
    h: float                 # 観測誤差分散 sigma_epsilon^2


def run_kalman_filter(
    z_i: np.ndarray,
    z_m: np.ndarray,
    b0: float,
    B0: float,
    q: float,
    h: float,
) -> FilterResult:
    """ランダムウォーク時変CAPM βのカルマンフィルターを実行する。"""
    n = len(z_i)
    b_pred = np.empty(n, dtype=float)
    B_pred = np.empty(n, dtype=float)
    b_filt = np.empty(n, dtype=float)
    B_filt = np.empty(n, dtype=float)
    v = np.empty(n, dtype=float)
    V = np.empty(n, dtype=float)
    K = np.empty(n, dtype=float)

    b_prev = b0
    B_prev = B0

    for t in range(n):
        zm_t = z_m[t]
        # 1期先予測ステップ
        b_f = b_prev
        B_f = B_prev + q

        # 予測誤差と予測誤差分散
        v_t = z_i[t] - b_f * zm_t
        V_t = (zm_t * zm_t) * B_f + h
        if V_t <= 0.0 or not math.isfinite(V_t):
            return FilterResult(
                b_pred, B_pred, b_filt, B_filt, v, V, K,
                np.full(n, np.nan), -np.inf, q, h
            )

        # カルマンゲインとフィルター更新ステップ
        K_t = (B_f * zm_t) / V_t
        b_upd = b_f + K_t * v_t
        B_upd = (1.0 - K_t * zm_t) * B_f

        b_pred[t] = b_f
        B_pred[t] = B_f
        b_filt[t] = b_upd
        B_filt[t] = B_upd
        v[t] = v_t
        V[t] = V_t
        K[t] = K_t

        b_prev = b_upd
        B_prev = B_upd

    loglik = -0.5 * n * math.log(2.0 * math.pi) - 0.5 * float(np.sum(np.log(V) + (v * v) / V))
    std_innov = v / np.sqrt(V)
    return FilterResult(b_pred, B_pred, b_filt, B_filt, v, V, K, std_innov, loglik, q, h)


def fit_global_mle(
    z_i: np.ndarray,
    z_m: np.ndarray,
    b0: float,
    B0: float,
) -> Dict[str, object]:
    """
    対数空間 (log q, log h) 上で広域グリッドサーチ＋マルチスタート準ニュートン法・シンプレックス法を併用し、
    局所解の取りこぼしを防いで大域的最尤推定値（Global MLE）を求める。
    あわせて配布Rコードの単一初期値 (log(1e-4), log(1e-5)) からの収束解と一定β (q=0) 解も記録する。
    """
    bounds = [(-40.0, 2.0), (-15.0, 1.0)]  # log(q), log(h)

    def neg_ll(params: np.ndarray) -> float:
        lq, lh = float(params[0]), float(params[1])
        if lq < -45.0 or lq > 5.0 or lh < -20.0 or lh > 5.0:
            return 1e12
        res = run_kalman_filter(z_i, z_m, b0, B0, math.exp(lq), math.exp(lh))
        return -res.loglik if math.isfinite(res.loglik) else 1e12

    # 1) 粗い2次元グリッドで有望な初期点を抽出
    lq_grid = np.linspace(-30.0, -1.0, 30)
    lh_grid = np.linspace(-8.5, -2.5, 13)
    grid_candidates: List[Tuple[float, float, float]] = []
    for lq in lq_grid:
        for lh in lh_grid:
            val = neg_ll(np.array([lq, lh]))
            grid_candidates.append((val, float(lq), float(lh)))
    grid_candidates.sort(key=lambda x: x[0])

    # 上位12点＋代表的な初期点から精密最適化
    starts = [(lq, lh) for _, lq, lh in grid_candidates[:12]] + [
        (math.log(1e-4), math.log(1e-5)),
        (math.log(1e-2), math.log(1e-3)),
        (math.log(1e-6), math.log(3e-3)),
        (-35.0, math.log(np.var(z_i))),
    ]

    optima: List[Tuple[float, float, float]] = []
    for st in starts:
        r1 = optimize.minimize(
            neg_ll, x0=np.array(st), method="L-BFGS-B", bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000}
        )
        r2 = optimize.minimize(
            neg_ll, x0=r1.x, method="Nelder-Mead",
            options={"xatol": 1e-11, "fatol": 1e-12, "maxiter": 2000}
        )
        lx = np.clip(r2.x, [b[0] for b in bounds], [b[1] for b in bounds])
        ll_val = -neg_ll(lx)
        optima.append((ll_val, float(lx[0]), float(lx[1])))

    optima.sort(key=lambda x: x[0], reverse=True)
    best_ll, best_lq, best_lh = optima[0]

    # 配布Rコードと同一の初期値・標準設定に近いL-BFGS-B単発実行
    r_ref = optimize.minimize(
        neg_ll,
        x0=np.array([math.log(1e-4), math.log(1e-5)]),
        method="L-BFGS-B",
        options={"ftol": 1e7 * np.finfo(float).eps, "gtol": 1e-5},
    )
    ref_ll = -neg_ll(r_ref.x)

    # q = 0（状態ノイズなし、初期分布のみ）の対数尤度
    res_q0_opt = optimize.minimize_scalar(
        lambda lh: -run_kalman_filter(z_i, z_m, b0, B0, 0.0, math.exp(lh)).loglik,
        bounds=(-15.0, 1.0),
        method="bounded",
    )
    ll_q0 = -float(res_q0_opt.fun)
    h_q0 = math.exp(float(res_q0_opt.x))

    return {
        "q": math.exp(best_lq),
        "h": math.exp(best_lh),
        "loglik": best_ll,
        "lq": best_lq,
        "lh": best_lh,
        "ref_start_q": math.exp(float(r_ref.x[0])),
        "ref_start_h": math.exp(float(r_ref.x[1])),
        "ref_start_loglik": ref_ll,
        "q0_h": h_q0,
        "q0_loglik": ll_q0,
    }


def compute_profile_loglik(
    z_i: np.ndarray,
    z_m: np.ndarray,
    b0: float,
    B0: float,
    log10_q_min: float = -8.0,
    log10_q_max: float = -0.5,
    n_points: int = 160,
) -> pd.DataFrame:
    """各 q に対して h を最大化したプロファイル対数尤度 l_prof(q) を計算する。"""
    log10_qs = np.linspace(log10_q_min, log10_q_max, n_points)
    rows = []
    for l10q in log10_qs:
        q = 10.0 ** float(l10q)
        opt = optimize.minimize_scalar(
            lambda lh: -run_kalman_filter(z_i, z_m, b0, B0, q, math.exp(lh)).loglik,
            bounds=(-14.0, 0.5),
            method="bounded",
        )
        rows.append({
            "log10_q": float(l10q),
            "q": q,
            "h_hat": math.exp(float(opt.x)),
            "loglik": -float(opt.fun),
        })
    prof_df = pd.DataFrame(rows)
    # 局所極大点（内点）の検出
    vals = prof_df["loglik"].to_numpy()
    is_peak = np.zeros(len(vals), dtype=bool)
    for i in range(1, len(vals) - 1):
        if vals[i] > vals[i - 1] and vals[i] > vals[i + 1]:
            is_peak[i] = True
    prof_df["is_local_peak"] = is_peak
    return prof_df


# ==============================================================================
# 3. 残差診断検定（Jarque-Bera, Ljung-Box, 歪度・尖度・裾超過率）
# ==============================================================================
def ljung_box_test(x: np.ndarray, lags: int = 12) -> Tuple[float, float]:
    """Ljung-Box Q統計量とp値（自由度 = lags）を計算する。"""
    x_centered = x - np.mean(x)
    n = len(x_centered)
    denom = float(np.sum(x_centered ** 2))
    q_stat = 0.0
    for k in range(1, lags + 1):
        rk = float(np.sum(x_centered[k:] * x_centered[:-k])) / denom
        q_stat += (rk * rk) / (n - k)
    q_stat *= n * (n + 2)
    p_val = float(stats.chi2.sf(q_stat, df=lags))
    return q_stat, p_val


def acf_values(x: np.ndarray, max_lag: int = 15) -> np.ndarray:
    """標本自己相関係数（lag 1 .. max_lag）を返す。"""
    xc = x - np.mean(x)
    denom = float(np.sum(xc * xc))
    return np.array([float(np.sum(xc[k:] * xc[:-k])) / denom for k in range(1, max_lag + 1)])


def diagnose_residuals(kf: FilterResult) -> Dict[str, float]:
    """未標準化予測誤差 v_t と標準化予測誤差 e_t の双方に対する診断統計量を返す。"""
    e = kf.std_innov
    v = kf.v
    n = len(e)

    # 配布Rコード (tseries::jarque.bera.test) と同じ定義のJB統計量
    jb_v_stat, jb_v_p = stats.jarque_bera(v)
    jb_e_stat, jb_e_p = stats.jarque_bera(e)

    lb_e_stat, lb_e_p = ljung_box_test(e, lags=12)
    lb_e2_stat, lb_e2_p = ljung_box_test(e ** 2, lags=12)

    skew_e = float(stats.skew(e, bias=True))
    kurt_ex_e = float(stats.kurtosis(e, fisher=True, bias=True))  # 超過尖度（正規分布=0）

    exceed_2sd = float(np.mean(np.abs(e) > 1.96)) * 100.0   # 理論値 5.00%
    exceed_3sd = float(np.mean(np.abs(e) > 3.00)) * 100.0   # 理論値 0.27%

    return {
        "n": n,
        "e_mean": float(np.mean(e)),
        "e_sd": float(np.std(e, ddof=1)),
        "e_skew": skew_e,
        "e_excess_kurtosis": kurt_ex_e,
        "jb_v_stat": float(jb_v_stat),
        "jb_v_p": float(jb_v_p),
        "jb_e_stat": float(jb_e_stat),
        "jb_e_p": float(jb_e_p),
        "lb12_e_stat": lb_e_stat,
        "lb12_e_p": lb_e_p,
        "lb12_e2_stat": lb_e2_stat,
        "lb12_e2_p": lb_e2_p,
        "pct_abs_e_gt_1_96": exceed_2sd,
        "pct_abs_e_gt_3_00": exceed_3sd,
    }


# ==============================================================================
# 4. メイン解析パイプラインと図表出力
# ==============================================================================
def save_fig_both(fig: plt.Figure, stem: str) -> None:
    """LuaLaTeX用ベクターPDFとMarkdownプレビュー用PNGの両方で保存する。"""
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    chosen_font = configure_japanese_font()
    print(f"[INFO] Selected Japanese font: {chosen_font}")

    rf_csv = DATA_DIR / "US_FF_rate.csv"

    summary_rows = []
    diag_rows = []
    prior_comp_rows = []
    series_store: Dict[str, Dict[str, object]] = {}

    for spec in STOCK_SPECS:
        df = prepare_excess_returns(DATA_DIR / spec.stock_csv, DATA_DIR / spec.market_csv, rf_csv)
        z_i = df["z_i"].to_numpy()
        z_m = df["z_m"].to_numpy()
        n = len(df)

        # 全期間一定β OLS（切片なしCAPM超過リターン回帰 & 切片あり参考値）
        ols_beta_no_alpha = float(np.sum(z_i * z_m) / np.sum(z_m * z_m))
        ols_resid = z_i - ols_beta_no_alpha * z_m
        ols_sigma2 = float(np.mean(ols_resid ** 2))
        ols_loglik = -0.5 * n * math.log(2.0 * math.pi * ols_sigma2) - 0.5 * n

        # 1) 主設定：配布コード推奨の銘柄別初期値 + Global MLE
        mle_main = fit_global_mle(z_i, z_m, spec.lecture_b0, spec.lecture_B0)
        kf_main = run_kalman_filter(z_i, z_m, spec.lecture_b0, spec.lecture_B0, mle_main["q"], mle_main["h"])
        diag_main = diagnose_residuals(kf_main)

        # 2) 比較設定A：全銘柄共通の狭い初期値 (b0=1.1, B0=1e-3) + Global MLE
        mle_common = fit_global_mle(z_i, z_m, 1.1, 1e-3)
        kf_common = run_kalman_filter(z_i, z_m, 1.1, 1e-3, mle_common["q"], mle_common["h"])

        # 3) 比較設定B：散漫事前分布に近い緩い初期分散 (b0=1.0, B0=1.0) + Global MLE
        mle_diffuse = fit_global_mle(z_i, z_m, 1.0, 1.0)
        kf_diffuse = run_kalman_filter(z_i, z_m, 1.0, 1.0, mle_diffuse["q"], mle_diffuse["h"])

        # 4) 比較設定C：配布コードの単一初期値 (log(1e-4), log(1e-5)) からのL-BFGS-B解（主初期値下）
        kf_ref_start = run_kalman_filter(
            z_i, z_m, spec.lecture_b0, spec.lecture_B0, mle_main["ref_start_q"], mle_main["ref_start_h"]
        )

        # プロファイル対数尤度（主初期値）
        prof_main = compute_profile_loglik(z_i, z_m, spec.lecture_b0, spec.lecture_B0)

        # 追加プロファイル（GEは講義スライドと同じ2020-10末切断、GSとAMZNは共通初期値 b0=1.1）
        extra_prof = None
        if spec.code == "GE":
            df_2020 = prepare_excess_returns(
                DATA_DIR / spec.stock_csv, DATA_DIR / spec.market_csv, rf_csv, end_date="2020-10-31"
            )
            extra_prof = compute_profile_loglik(
                df_2020["z_i"].to_numpy(), df_2020["z_m"].to_numpy(), spec.lecture_b0, spec.lecture_B0
            )
        elif spec.code in ("GS", "AMZN"):
            extra_prof = compute_profile_loglik(z_i, z_m, 1.1, 1e-3)

        # 時系列CSVの保存
        out_ts = pd.DataFrame({
            "date": df["date"].dt.strftime("%Y-%m-%d"),
            "z_i": z_i,
            "z_m": z_m,
            "beta_pred": kf_main.b_pred,
            "beta_filt": kf_main.b_filt,
            "B_filt": kf_main.B_filt,
            "beta_ci_low": kf_main.b_filt - 1.96 * np.sqrt(kf_main.B_filt),
            "beta_ci_high": kf_main.b_filt + 1.96 * np.sqrt(kf_main.B_filt),
            "v": kf_main.v,
            "V": kf_main.V,
            "std_innov": kf_main.std_innov,
            "kalman_gain": kf_main.K,
            "beta_filt_common_prior": kf_common.b_filt,
            "beta_filt_diffuse_prior": kf_diffuse.b_filt,
            "beta_filt_single_start": kf_ref_start.b_filt,
        })
        out_ts.to_csv(OUT_DIR / f"series_{spec.code}_{spec.market_code}.csv", index=False)
        prof_main.to_csv(OUT_DIR / f"profile_ll_{spec.code}.csv", index=False)

        idx_min = int(np.argmin(kf_main.b_filt))
        idx_max = int(np.argmax(kf_main.b_filt))

        # AIC / BIC (パラメータ数 k=2: q, h; 一定β OLSは k=2: beta, sigma^2)
        aic_kf = -2.0 * kf_main.loglik + 2.0 * 2
        bic_kf = -2.0 * kf_main.loglik + math.log(n) * 2
        aic_ols = -2.0 * ols_loglik + 2.0 * 2
        bic_ols = -2.0 * ols_loglik + math.log(n) * 2

        summary_rows.append({
            "stock": spec.code,
            "market": spec.market_code,
            "n": n,
            "start_date": df["date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
            "b0": spec.lecture_b0,
            "B0": spec.lecture_B0,
            "ols_beta": ols_beta_no_alpha,
            "ols_sigma2": ols_sigma2,
            "ols_loglik": ols_loglik,
            "q_mle": mle_main["q"],
            "h_mle": mle_main["h"],
            "signal_to_noise_q_over_h": mle_main["q"] / mle_main["h"],
            "kf_loglik": kf_main.loglik,
            "q0_loglik": mle_main["q0_loglik"],
            "lr_stat_vs_q0": max(0.0, 2.0 * (kf_main.loglik - mle_main["q0_loglik"])),
            "aic_kf": aic_kf,
            "aic_ols": aic_ols,
            "bic_kf": bic_kf,
            "bic_ols": bic_ols,
            "beta_first": float(kf_main.b_filt[0]),
            "beta_last": float(kf_main.b_filt[-1]),
            "beta_mean": float(np.mean(kf_main.b_filt)),
            "beta_sd": float(np.std(kf_main.b_filt, ddof=1)),
            "beta_min": float(kf_main.b_filt[idx_min]),
            "beta_min_date": df["date"].iloc[idx_min].strftime("%Y-%m"),
            "beta_max": float(kf_main.b_filt[idx_max]),
            "beta_max_date": df["date"].iloc[idx_max].strftime("%Y-%m"),
            "B_filt_mean": float(np.mean(kf_main.B_filt)),
            "B_filt_last": float(kf_main.B_filt[-1]),
            "single_start_q": mle_main["ref_start_q"],
            "single_start_h": mle_main["ref_start_h"],
            "single_start_loglik": mle_main["ref_start_loglik"],
        })

        diag_rows.append({"stock": spec.code, "market": spec.market_code, **diag_main})

        for cfg_name, b0_c, B0_c, mle_c, kf_c in [
            ("lecture_recommended", spec.lecture_b0, spec.lecture_B0, mle_main, kf_main),
            ("common_tight_1.1", 1.1, 1e-3, mle_common, kf_common),
            ("diffuse_B0_1.0", 1.0, 1.0, mle_diffuse, kf_diffuse),
            ("single_start_local", spec.lecture_b0, spec.lecture_B0,
             {"q": mle_main["ref_start_q"], "h": mle_main["ref_start_h"]}, kf_ref_start),
        ]:
            prior_comp_rows.append({
                "stock": spec.code,
                "setting": cfg_name,
                "b0": b0_c,
                "B0": B0_c,
                "q": mle_c["q"],
                "h": mle_c["h"],
                "loglik": kf_c.loglik,
                "beta_first": float(kf_c.b_filt[0]),
                "beta_12m": float(kf_c.b_filt[min(11, n - 1)]),
                "beta_60m": float(kf_c.b_filt[min(59, n - 1)]),
                "beta_last": float(kf_c.b_filt[-1]),
                "beta_min": float(np.min(kf_c.b_filt)),
                "beta_max": float(np.max(kf_c.b_filt)),
            })

        series_store[spec.code] = {
            "spec": spec,
            "df": df,
            "ols_beta": ols_beta_no_alpha,
            "mle_main": mle_main,
            "kf_main": kf_main,
            "mle_common": mle_common,
            "kf_common": kf_common,
            "mle_diffuse": mle_diffuse,
            "kf_diffuse": kf_diffuse,
            "kf_ref_start": kf_ref_start,
            "prof_main": prof_main,
            "extra_prof": extra_prof,
            "diag": diag_main,
        }

    summary_df = pd.DataFrame(summary_rows)
    diag_df = pd.DataFrame(diag_rows)
    prior_comp_df = pd.DataFrame(prior_comp_rows)

    summary_df.to_csv(OUT_DIR / "summary_main_mle.csv", index=False)
    diag_df.to_csv(OUT_DIR / "diagnostics_summary.csv", index=False)
    prior_comp_df.to_csv(OUT_DIR / "prior_and_optimizer_comparison.csv", index=False)

    # ==========================================================================
    # 図1: 3銘柄のフィルター化 CAPM β 推移（95%信頼区間・OLS比較・主要イベント）
    # ==========================================================================
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 9.6), constrained_layout=True)
    events = [
        ("1987-10-01", "ブラックマンデー"),
        ("2000-03-01", "ITバブル頂点"),
        ("2008-09-15", "リーマンショック"),
        ("2020-03-01", "コロナショック"),
    ]
    colors = {"GE": "#1f5a96", "GS": "#2b7a4b", "AMZN": "#b85014"}

    for ax, code in zip(axes, ["GE", "GS", "AMZN"]):
        item = series_store[code]
        spec = item["spec"]
        df = item["df"]
        kf: FilterResult = item["kf_main"]
        dates = df["date"]
        c = colors[code]

        ci_low = kf.b_filt - 1.96 * np.sqrt(kf.B_filt)
        ci_high = kf.b_filt + 1.96 * np.sqrt(kf.B_filt)

        ax.fill_between(dates, ci_low, ci_high, color=c, alpha=0.16, label="95%信頼区間 ($b_i(t|t) \\pm 1.96\\sqrt{B_i(t|t)}$)")
        ax.plot(dates, kf.b_filt, color=c, lw=1.7, label=f"フィルター化推定値 $b_i(t|t)$（初期値 $b_i(1)={spec.lecture_b0}$）")
        ax.axhline(item["ols_beta"], color="#444444", ls="--", lw=1.1, label=f"全期間一定 OLS $\\hat{{\\beta}}_i = {item['ols_beta']:.2f}$")

        # 凡例とイベント注記が重ならないよう上下に余白を確保し、イベント名は下端に配置
        y_lo, y_hi = ax.get_ylim()
        span = y_hi - y_lo
        ax.set_ylim(y_lo - 0.10 * span, y_hi + 0.24 * span)
        y_lo2, y_hi2 = ax.get_ylim()

        d_min, d_max = dates.iloc[0], dates.iloc[-1]
        for ev_date_str, ev_label in events:
            ev_dt = pd.to_datetime(ev_date_str)
            if d_min <= ev_dt <= d_max:
                ax.axvline(ev_dt, color="#888888", ls="-.", lw=0.75, alpha=0.6)
                ax.text(
                    ev_dt, y_lo2 + 0.025 * (y_hi2 - y_lo2), f" {ev_label}",
                    fontsize=7.8, color="#444444", va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75),
                )

        ax.set_title(
            f"{spec.label_jp}（$N={len(df)}$, $\\hat{{\\sigma}}_{{\\nu_i}}^2={kf.q:.2e}$, $\\hat{{\\sigma}}_{{\\epsilon_i}}^2={kf.h:.2e}$, $\\ln\\mathcal{{L}}={kf.loglik:.2f}$）",
            fontweight="bold",
        )
        ax.set_ylabel("$b_i(t|t)$")
        ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.85)
        ax.xaxis.set_major_locator(mdates.YearLocator(10 if code == "GE" else 4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes[-1].set_xlabel("年（月次データ）")
    save_fig_both(fig, "fig1_beta_trajectories")

    # ==========================================================================
    # 図2: フィルター化分散 B_i(t|t) とカルマンゲイン K_i(t) の推移
    # ==========================================================================
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 8.2), constrained_layout=True)
    for row_idx, code in enumerate(["GE", "GS", "AMZN"]):
        item = series_store[code]
        spec = item["spec"]
        dates = item["df"]["date"]
        kf: FilterResult = item["kf_main"]
        c = colors[code]

        ax_b = axes[row_idx, 0]
        ax_k = axes[row_idx, 1]

        ax_b.plot(dates, kf.B_filt, color=c, lw=1.4)
        ax_b.set_title(f"{code}: フィルター化分散 $B_i(t|t)$ の推移", fontweight="bold")
        ax_b.set_ylabel("$B_i(t|t)$")

        ax_k.plot(dates, kf.K, color=c, lw=1.0, alpha=0.9)
        ax_k.axhline(0.0, color="#666666", lw=0.7)
        ax_k.set_title(f"{code}: カルマンゲイン $K_i(t)$ の推移", fontweight="bold")
        ax_k.set_ylabel("$K_i(t)$")

        yr_step = 10 if code == "GE" else 5
        for a in (ax_b, ax_k):
            a.xaxis.set_major_locator(mdates.YearLocator(yr_step))
            a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes[-1, 0].set_xlabel("年")
    axes[-1, 1].set_xlabel("年")
    save_fig_both(fig, "fig2_variance_and_gain")

    # ==========================================================================
    # 図3: プロファイル対数尤度 l_prof(log10 q) —— 単峰性・双峰性と初期値依存の可視化
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), constrained_layout=True)
    for ax, code in zip(axes, ["GE", "GS", "AMZN"]):
        item = series_store[code]
        prof = item["prof_main"]
        mle = item["mle_main"]
        c = colors[code]

        # 最大尤度からの差 Δ ln L = ln L(q) - max ln L でプロットすると比較が極めて明瞭
        max_ll = float(prof["loglik"].max())
        ax.plot(prof["log10_q"], prof["loglik"] - max_ll, color=c, lw=2.0, label="主設定 $\\Delta\\ln\\mathcal{L}(q)$")

        # 大域解と単一初期値解のマーカー
        q_plot = max(mle["q"], 1e-8)
        ll_at_q = float(run_kalman_filter(
            item["df"]["z_i"].to_numpy(), item["df"]["z_m"].to_numpy(),
            item["spec"].lecture_b0, item["spec"].lecture_B0, q_plot, mle["h"]
        ).loglik)
        ax.scatter([math.log10(q_plot)], [ll_at_q - max_ll], color="#d62728", s=48, zorder=5,
                   label=f"大域MLE ($q={mle['q']:.1e}$)")

        if code == "GE":
            ref_q = mle["ref_start_q"]
            ref_ll = mle["ref_start_loglik"]
            ax.scatter([math.log10(ref_q)], [ref_ll - max_ll], color="#222222", marker="s", s=42, zorder=5,
                       label=f"単一初期値解 ($q={ref_q:.1e}$)")

        if code == "GE" and item["extra_prof"] is not None:
            ep = item["extra_prof"]
            ax.plot(ep["log10_q"], ep["loglik"] - float(ep["loglik"].max()),
                    color="#888888", ls="--", lw=1.3, label="参考: 2020/10迄（講義スライド期間）")
        elif code in ("GS", "AMZN") and item["extra_prof"] is not None:
            ep = item["extra_prof"]
            ax.plot(ep["log10_q"], ep["loglik"] - float(ep["loglik"].max()),
                    color="#aa3355", ls="--", lw=1.35, label="参考: 共通初期値 ($\\beta_0=1.1$) 時")

        ax.axhline(-1.92, color="#999999", ls=":", lw=0.9, label="95%尤度比棄却限界 ($-1.92$)")
        ax.set_ylim(-6.0, 0.4)
        ax.set_title(f"{code}: プロファイル対数尤度", fontweight="bold")
        ax.set_xlabel("$\\log_{10}(q)$  [状態誤差分散 $q = \\sigma_\\nu^2$]")
        if code == "GE":
            ax.set_ylabel("最大対数尤度からの差 $\\Delta \\ln\\mathcal{L}(q)$")
        ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)

    save_fig_both(fig, "fig3_profile_loglik")

    # ==========================================================================
    # 図4: 初期値設定（主設定 vs 共通初期値 vs 散漫事前分布 B0=1.0）の比較
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)
    for ax, code in zip(axes, ["GE", "GS", "AMZN"]):
        item = series_store[code]
        dates = item["df"]["date"]
        spec = item["spec"]

        ax.plot(dates, item["kf_diffuse"].b_filt, color="#e08214", lw=1.2, alpha=0.85,
                label="散漫事前分布 ($\\beta_0=1.0, B_0=1.0$)")
        ax.plot(dates, item["kf_common"].b_filt, color="#aa3355", ls="--", lw=1.3,
                label="共通初期値 ($\\beta_0=1.1, B_0=10^{-3}$)")
        ax.plot(dates, item["kf_main"].b_filt, color=colors[code], lw=1.7,
                label=f"銘柄別推奨初期値 ($\\beta_0={spec.lecture_b0}, B_0={spec.lecture_B0:g}$)")

        ax.set_title(f"{code}: 初期状態 $(\\beta_0, B_0)$ と再推定経路の比較", fontweight="bold")
        ax.set_xlabel("年")
        if code == "GE":
            ax.set_ylabel("フィルター化 $\\hat{\\beta}_{t|t}$")
        ax.xaxis.set_major_locator(mdates.YearLocator(15 if code == "GE" else 6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)

    save_fig_both(fig, "fig4_prior_sensitivity")

    # ==========================================================================
    # 図5: 前提条件診断（標準化予測誤差 e_t の時系列・正規Q-Q・二乗誤差 e_t^2 のACF）
    # ==========================================================================
    fig, axes = plt.subplots(3, 3, figsize=(11.2, 8.8), constrained_layout=True)
    max_lag = 12
    lags = np.arange(1, max_lag + 1)

    for row_idx, code in enumerate(["GE", "GS", "AMZN"]):
        item = series_store[code]
        dates = item["df"]["date"]
        kf: FilterResult = item["kf_main"]
        diag = item["diag"]
        e = kf.std_innov
        n = len(e)
        c = colors[code]

        # 左列: 標準化イノベーション時系列
        ax_ts = axes[row_idx, 0]
        ax_ts.plot(dates, e, color=c, lw=0.85)
        ax_ts.axhline(0.0, color="#333333", lw=0.7)
        ax_ts.axhline(1.96, color="#888888", ls="--", lw=0.8)
        ax_ts.axhline(-1.96, color="#888888", ls="--", lw=0.8)
        ax_ts.axhline(3.0, color="#d62728", ls=":", lw=0.8)
        ax_ts.axhline(-3.0, color="#d62728", ls=":", lw=0.8)
        ax_ts.set_title(f"{code}: 標準化予測誤差 $e_t = v_i(t) / \\sqrt{{V_i(t)}}$", fontweight="bold")
        ax_ts.set_ylabel("$e_t$")
        ax_ts.xaxis.set_major_locator(mdates.YearLocator(15 if code == "GE" else 6))
        ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # 中列: 正規 Q-Q プロット
        ax_qq = axes[row_idx, 1]
        (osm, osr), (slope, intercept, _) = stats.probplot(e, dist="norm")
        ax_qq.scatter(osm, osr, color=c, s=11, alpha=0.75)
        q_line = np.array([osm[0], osm[-1]])
        ax_qq.plot(q_line, slope * q_line + intercept, color="#d62728", lw=1.3)
        ax_qq.set_title(
            f"{code}: 正規Q-Q（歪度={diag['e_skew']:.2f}, 超過尖度={diag['e_excess_kurtosis']:.2f}）",
            fontweight="bold",
        )
        ax_qq.set_xlabel("理論分位点 $\\mathcal{N}(0,1)$")
        ax_qq.set_ylabel("標本分位点 $e_t$")

        # 右列: 二乗標準化誤差 e_t^2 の自己相関（ボラティリティ・クラスタリング）
        ax_acf = axes[row_idx, 2]
        acf_e = acf_values(e, max_lag=max_lag)
        acf_e2 = acf_values(e ** 2, max_lag=max_lag)
        conf = 1.96 / math.sqrt(n)
        width = 0.36
        ax_acf.bar(lags - width / 2, acf_e, width=width, color="#88aacc", label="$e_t$（水準）")
        ax_acf.bar(lags + width / 2, acf_e2, width=width, color=c, label="$e_t^2$（二乗・ARCH効果）")
        ax_acf.axhline(conf, color="#d62728", ls="--", lw=0.85)
        ax_acf.axhline(-conf, color="#d62728", ls="--", lw=0.85)
        ax_acf.axhline(0.0, color="#333333", lw=0.7)
        ax_acf.set_xticks(lags)
        ax_acf.set_title(
            f"{code}: 自己相関（LB $p(e^2)={diag['lb12_e2_p']:.1e}$）",
            fontweight="bold",
        )
        ax_acf.set_xlabel("ラグ（月）")
        ax_acf.set_ylabel("ACF")
        if row_idx == 0:
            ax_acf.legend(loc="upper right", fontsize=7.8)

    save_fig_both(fig, "fig5_diagnostics")

    # JSONサマリー保存と標準出力表示
    report_payload = {
        "font_used": chosen_font,
        "summary_main_mle": summary_rows,
        "diagnostics": diag_rows,
        "prior_and_optimizer_comparison": prior_comp_rows,
    }
    with open(OUT_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    print("\n=== MAIN MLE SUMMARY ===")
    print(summary_df[[
        "stock", "n", "ols_beta", "q_mle", "h_mle", "kf_loglik", "q0_loglik",
        "beta_min", "beta_max", "beta_last"
    ]].to_string(index=False))

    print("\n=== DIAGNOSTICS SUMMARY ===")
    print(diag_df[[
        "stock", "e_skew", "e_excess_kurtosis", "jb_e_stat", "jb_e_p",
        "lb12_e_p", "lb12_e2_p", "pct_abs_e_gt_1_96", "pct_abs_e_gt_3_00"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
