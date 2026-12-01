#!/usr/bin/env python3
"""
発展検証：残差分散の時間変化（確率的ボラティリティ）を組み込んだ粒子フィルタ（Particle Filter）
講義第5回で言及された「残差分散が時間変動する場合はパーティクルフィルターが必要になる」を実際に検証する。

【状態空間モデル】
  観測方程式:
    y_i(t) = β_i(t) y_m(t) + ε_i(t),    ε_i(t) ~ N(0, σ_{ε_i}^2(t)),   σ_{ε_i}^2(t) = exp(h_i(t))
  状態方程式（2状態: 時変β と 対数残差分散 h_i(t) = ln σ_{ε_i}^2(t)）:
    β_i(t) = β_i(t-1) + ν_i(t),                        ν_i(t) ~ N(0, σ_{ν_i}^2)
    h_i(t) = μ_i + φ_i (h_i(t-1) - μ_i) + η_i(t),     η_i(t) ~ N(0, σ_{η_i}^2)

【前提条件の診断（Kim, Shephard & Chib 1998 の予測分布変換残差）】
  1期先予測粒子 {(β_t^(m), h_t^(m))} による予測累積分布確率
    u_t = (1/M) Σ_m Φ( (y_i(t) - β_t^(m) y_m(t)) / exp(h_t^(m)/2) )
  を標準正規分位点へ変換した一般化標準化予測誤差 e_t^{PF} = Φ^{-1}(u_t) に対し、
  Step 4 と同じ Jarque-Bera 検定および Ljung-Box 検定（e_t, e_t^2）を適用して比較する。
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf5")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from kalman_capm_analysis import (
    DATA_DIR,
    OUT_DIR,
    STOCK_SPECS,
    acf_values,
    configure_japanese_font,
    diagnose_residuals,
    fit_global_mle,
    ljung_box_test,
    prepare_excess_returns,
    run_kalman_filter,
)


@dataclass
class PFResult:
    beta_mean: np.ndarray
    beta_q025: np.ndarray
    beta_q975: np.ndarray
    sigma_eps_mean: np.ndarray
    sigma_eps_q025: np.ndarray
    sigma_eps_q975: np.ndarray
    pit_u: np.ndarray
    std_innov_pf: np.ndarray   # Φ^{-1}(u_t): カルマンフィルタの e_t に対応する一般化標準化予測誤差
    loglik: float
    params: Dict[str, float]


def systematic_resample(weights: np.ndarray, u0: float) -> np.ndarray:
    """系統リサンプリング（モンテカルロ分散を抑える標準的手法）。"""
    m = len(weights)
    positions = (u0 + np.arange(m, dtype=float)) / m
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def run_particle_filter(
    y_i: np.ndarray,
    y_m: np.ndarray,
    b0: float,
    B0: float,
    sigma_nu2: float,
    mu_h: float,
    phi_h: float,
    sigma_eta2: float,
    n_particles: int = 10000,
    seed: int = 202605,
    compute_quantiles: bool = True,
) -> PFResult:
    """
    2次元状態 (β_t, h_t) のブートストラップ粒子フィルタ（Sequential Importance Resampling）。
    共通乱数 (seed固定) を用いることで尤度評価の再現性を確保する。
    """
    rng = np.random.default_rng(seed)
    n = len(y_i)
    m = n_particles

    sigma_nu = math.sqrt(max(sigma_nu2, 0.0))
    sigma_eta = math.sqrt(max(sigma_eta2, 1e-12))
    stationary_var_h = sigma_eta2 / max(1.0 - phi_h * phi_h, 1e-3)

    # 初期粒子の生成 (t=0)
    beta_p = rng.normal(loc=b0, scale=math.sqrt(B0), size=m)
    h_p = rng.normal(loc=mu_h, scale=math.sqrt(stationary_var_h), size=m)

    beta_mean = np.empty(n, dtype=float)
    beta_q025 = np.empty(n, dtype=float)
    beta_q975 = np.empty(n, dtype=float)
    sig_mean = np.empty(n, dtype=float)
    sig_q025 = np.empty(n, dtype=float)
    sig_q975 = np.empty(n, dtype=float)
    pit_u = np.empty(n, dtype=float)

    loglik = 0.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    log_2pi = math.log(2.0 * math.pi)

    # 共通乱数を事前生成
    eps_nu = rng.standard_normal((n, m))
    eps_eta = rng.standard_normal((n, m))
    u_resamp = rng.random(n)

    for t in range(n):
        # 1. 1期先予測ステップ（状態方程式に従って粒子を遷移）
        if t == 0:
            # t=1 の事前分布は初期粒子をそのまま利用（KFと初期条件を揃える）
            beta_pred = beta_p + sigma_nu * eps_nu[t]
            h_pred = mu_h + phi_h * (h_p - mu_h) + sigma_eta * eps_eta[t]
        else:
            beta_pred = beta_p + sigma_nu * eps_nu[t]
            h_pred = mu_h + phi_h * (h_p - mu_h) + sigma_eta * eps_eta[t]

        h_pred = np.clip(h_pred, -18.0, 4.0)
        sig_pred = np.exp(0.5 * h_pred)

        # 2. 1期先予測分布に基づく PIT (Probability Integral Transform) 残差の計算
        resid_pred = y_i[t] - beta_pred * y_m[t]
        z_scores = resid_pred / sig_pred
        if compute_quantiles:
            # Φ(z) = 0.5 * (1 + erf(z / sqrt(2)))
            cdf_vals = 0.5 * (1.0 + special.erf(z_scores * inv_sqrt2))
            u_t = float(np.mean(cdf_vals))
            pit_u[t] = min(max(u_t, 1e-12), 1.0 - 1e-12)
        else:
            pit_u[t] = 0.5

        # 3. 観測尤度重みの計算と周辺対数尤度の加算
        log_w = -0.5 * (log_2pi + h_pred + z_scores * z_scores)
        max_lw = float(np.max(log_w))
        w_unnorm = np.exp(log_w - max_lw)
        mean_w = float(np.mean(w_unnorm))
        if mean_w <= 0.0 or not math.isfinite(mean_w):
            return PFResult(
                beta_mean, beta_q025, beta_q975, sig_mean, sig_q025, sig_q975,
                pit_u, np.full(n, np.nan), -1e12, {}
            )
        loglik += max_lw + math.log(mean_w)
        weights = w_unnorm / np.sum(w_unnorm)

        # 4. フィルター化統計量の記録
        beta_mean[t] = float(np.sum(weights * beta_pred))
        sig_mean[t] = float(np.sum(weights * sig_pred))

        # 5. 系統リサンプリングによる粒子の更新
        idx = systematic_resample(weights, float(u_resamp[t]))
        beta_p = beta_pred[idx]
        h_p = h_pred[idx]

        if compute_quantiles:
            beta_q025[t], beta_q975[t] = np.quantile(beta_p, [0.025, 0.975])
            sig_p = sig_pred[idx]
            sig_q025[t], sig_q975[t] = np.quantile(sig_p, [0.025, 0.975])

    std_innov_pf = special.ndtri(pit_u) if compute_quantiles else np.zeros(n)
    params = {
        "sigma_nu2": sigma_nu2,
        "mu_h": mu_h,
        "phi_h": phi_h,
        "sigma_eta2": sigma_eta2,
    }
    return PFResult(
        beta_mean, beta_q025, beta_q975,
        sig_mean, sig_q025, sig_q975,
        pit_u, std_innov_pf, loglik, params
    )


def estimate_sv_pf_parameters(
    y_i: np.ndarray,
    y_m: np.ndarray,
    b0: float,
    B0: float,
    kf_q: float,
    kf_h: float,
    kf_resid: np.ndarray,
) -> Dict[str, float]:
    """
    カルマンフィルタ残差の対数二乗系列 ln(v_t^2) のモーメント・自己相関から初期値を構成し、
    共通乱数（CRN）を用いた粒子フィルタ対数尤度の Powell / Nelder-Mead 最大化でパラメータを決定する。
    """
    # QML風の初期推定値: ln(e^2) ≈ h_t + ln(χ^2_1), E[ln χ^2_1] = -1.2704, Var = π^2/2 = 4.9348
    log_r2 = np.log(kf_resid ** 2 + 1e-8)
    mu_init = float(np.mean(log_r2) + 1.2704)
    xc = log_r2 - np.mean(log_r2)
    r1 = float(np.sum(xc[1:] * xc[:-1]) / np.sum(xc ** 2))
    phi_init = float(np.clip(max(r1 * 2.2, 0.80), 0.50, 0.985))
    var_h_init = max(float(np.var(log_r2)) - 4.9348, 0.08)
    sig_eta2_init = max(var_h_init * (1.0 - phi_init ** 2), 0.02)

    lq_init = math.log(max(kf_q, 1e-6))

    def unpack(theta: np.ndarray) -> Tuple[float, float, float, float]:
        lq = float(np.clip(theta[0], -25.0, -1.5))
        mu_h = float(np.clip(theta[1], -10.0, -1.5))
        # logit変換で 0.0 < phi < 0.995 を保証
        phi_h = 0.995 / (1.0 + math.exp(-float(np.clip(theta[2], -6.0, 6.0))))
        l_eta2 = float(np.clip(theta[3], -8.0, 0.5))
        return math.exp(lq), mu_h, phi_h, math.exp(l_eta2)

    logit_phi_init = math.log(phi_init / (0.995 - phi_init))
    x0 = np.array([lq_init, mu_init, logit_phi_init, math.log(sig_eta2_init)])

    # 粒子フィルタ尤度（探索時は M=3000・共通乱数固定で滑らかに評価）
    def neg_pf_ll(theta: np.ndarray) -> float:
        # 境界ペナルティ
        if (
            theta[0] < -25.0 or theta[0] > -1.5
            or theta[1] < -10.0 or theta[1] > -1.5
            or theta[2] < -5.0 or theta[2] > 5.5
            or theta[3] < -8.0 or theta[3] > 0.5
        ):
            return 1e12
        s_nu2, mu_h, phi_h, s_eta2 = unpack(theta)
        res = run_particle_filter(
            y_i, y_m, b0, B0, s_nu2, mu_h, phi_h, s_eta2,
            n_particles=3000, seed=202605, compute_quantiles=False
        )
        return -res.loglik

    # 複数スタート候補（時変βあり／ほぼ一定βの両方から探索）
    candidates = [
        x0,
        np.array([math.log(1e-4), math.log(kf_h), math.log(0.90 / 0.095), math.log(0.08)]),
        np.array([math.log(1e-7), math.log(kf_h), math.log(0.92 / 0.075), math.log(0.10)]),
        np.array([math.log(2e-3), math.log(kf_h), math.log(0.94 / 0.055), math.log(0.06)]),
    ]
    scored = [(neg_pf_ll(c), c) for c in candidates]
    scored.sort(key=lambda z: z[0])

    best_val = scored[0][0]
    best_theta = scored[0][1]

    for _, st in scored[:2]:
        opt = optimize.minimize(
            neg_pf_ll, x0=st, method="Nelder-Mead",
            options={"maxiter": 140, "xatol": 1e-3, "fatol": 1e-2}
        )
        if opt.fun < best_val:
            best_val = float(opt.fun)
            best_theta = opt.x

    s_nu2, mu_h, phi_h, s_eta2 = unpack(best_theta)
    return {
        "sigma_nu2": s_nu2,
        "mu_h": mu_h,
        "phi_h": phi_h,
        "sigma_eta2": s_eta2,
    }


def diagnose_std_series(e: np.ndarray) -> Dict[str, float]:
    jb_stat, jb_p = stats.jarque_bera(e)
    lb_e_stat, lb_e_p = ljung_box_test(e, lags=12)
    lb_e2_stat, lb_e2_p = ljung_box_test(e ** 2, lags=12)
    return {
        "skew": float(stats.skew(e, bias=True)),
        "excess_kurtosis": float(stats.kurtosis(e, fisher=True, bias=True)),
        "jb_stat": float(jb_stat),
        "jb_p": float(jb_p),
        "lb12_e_p": float(lb_e_p),
        "lb12_e2_p": float(lb_e2_p),
        "pct_gt_3sd": float(np.mean(np.abs(e) > 3.0)) * 100.0,
    }


def main() -> None:
    configure_japanese_font()
    rf_csv = DATA_DIR / "US_FF_rate.csv"
    colors = {"GE": "#1f5a96", "GS": "#2b7a4b", "AMZN": "#b85014"}

    store = {}
    comp_rows: List[Dict[str, object]] = []

    for spec in STOCK_SPECS:
        df = prepare_excess_returns(DATA_DIR / spec.stock_csv, DATA_DIR / spec.market_csv, rf_csv)
        yi = df["z_i"].to_numpy()
        ym = df["z_m"].to_numpy()

        # カルマンフィルタ（主設定）
        mle_kf = fit_global_mle(yi, ym, spec.lecture_b0, spec.lecture_B0)
        kf = run_kalman_filter(yi, ym, spec.lecture_b0, spec.lecture_B0, mle_kf["q"], mle_kf["h"])
        diag_kf = diagnose_std_series(kf.std_innov)

        # 粒子フィルタ（確率的ボラティリティ付き）のパラメータ推定と高精細フィルタリング (M=15000)
        print(f"[INFO] Estimating SV Particle Filter for {spec.code} ...")
        pf_params = estimate_sv_pf_parameters(
            yi, ym, spec.lecture_b0, spec.lecture_B0, mle_kf["q"], mle_kf["h"], kf.v
        )
        pf = run_particle_filter(
            yi, ym, spec.lecture_b0, spec.lecture_B0,
            pf_params["sigma_nu2"], pf_params["mu_h"], pf_params["phi_h"], pf_params["sigma_eta2"],
            n_particles=15000, seed=20260599, compute_quantiles=True
        )
        diag_pf = diagnose_std_series(pf.std_innov_pf)

        print(
            f"  {spec.code}: KF logLik={kf.loglik:.2f} -> PF logLik={pf.loglik:.2f} "
            f"(Δ={pf.loglik - kf.loglik:+.2f}), "
            f"JB: {diag_kf['jb_stat']:.1f} (p={diag_kf['jb_p']:.2e}) -> "
            f"{diag_pf['jb_stat']:.2f} (p={diag_pf['jb_p']:.3g}), "
            f"LB(e^2) p: {diag_kf['lb12_e2_p']:.2e} -> {diag_pf['lb12_e2_p']:.3g}"
        )

        comp_rows.append({
            "stock": spec.code,
            "kf_sigma_nu2": mle_kf["q"],
            "kf_sigma_eps": math.sqrt(mle_kf["h"]),
            "kf_loglik": kf.loglik,
            "pf_sigma_nu2": pf_params["sigma_nu2"],
            "pf_mu_h": pf_params["mu_h"],
            "pf_phi_h": pf_params["phi_h"],
            "pf_sigma_eta2": pf_params["sigma_eta2"],
            "pf_loglik": pf.loglik,
            "kf_kurtosis": diag_kf["excess_kurtosis"],
            "pf_kurtosis": diag_pf["excess_kurtosis"],
            "kf_jb_stat": diag_kf["jb_stat"],
            "kf_jb_p": diag_kf["jb_p"],
            "pf_jb_stat": diag_pf["jb_stat"],
            "pf_jb_p": diag_pf["jb_p"],
            "kf_lb_e2_p": diag_kf["lb12_e2_p"],
            "pf_lb_e2_p": diag_pf["lb12_e2_p"],
            "kf_pct_gt_3sd": diag_kf["pct_gt_3sd"],
            "pf_pct_gt_3sd": diag_pf["pct_gt_3sd"],
        })

        store[spec.code] = {
            "spec": spec,
            "df": df,
            "kf": kf,
            "pf": pf,
            "diag_kf": diag_kf,
            "diag_pf": diag_pf,
        }

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "pf_vs_kf_comparison.csv", index=False)

    # ==========================================================================
    # 図A: 粒子フィルタで同時推定した「時変 β_i(t)」と「時変残差標準偏差 σ_{ε_i}(t)」
    # ==========================================================================
    fig, axes = plt.subplots(3, 2, figsize=(10.8, 8.6), constrained_layout=True)
    for r, code in enumerate(["GE", "GS", "AMZN"]):
        item = store[code]
        dates = item["df"]["date"]
        kf = item["kf"]
        pf: PFResult = item["pf"]
        c = colors[code]

        # 左列: 時変 β_i(t)
        ax_b = axes[r, 0]
        ax_b.fill_between(dates, pf.beta_q025, pf.beta_q975, color=c, alpha=0.16, label="粒子フィルタ 95%信用区間")
        ax_b.plot(dates, pf.beta_mean, color=c, lw=1.6, label="粒子フィルタ推定 $b_i(t|t)$")
        ax_b.plot(dates, kf.b_filt, color="#555555", ls="--", lw=1.1, label="カルマンフィルタ推定（参考）")
        ax_b.set_title(f"{code}：時変 $\\beta_i(t)$ の推移", fontweight="bold")
        ax_b.set_ylabel("$b_i(t|t)$")
        leg_loc_b = "upper left" if code == "GE" else ("lower left" if code == "GS" else "upper right")
        ax_b.legend(loc=leg_loc_b, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)

        # 右列: 時変残差標準偏差 σ_{ε_i}(t) [月次 % 表示]
        ax_s = axes[r, 1]
        ax_s.fill_between(dates, pf.sigma_eps_q025 * 100, pf.sigma_eps_q975 * 100, color=c, alpha=0.16, label="95%信用区間")
        ax_s.plot(dates, pf.sigma_eps_mean * 100, color=c, lw=1.5, label="粒子フィルタ 時変 $\\hat{\\sigma}_{\\epsilon_i}(t)$")
        ax_s.axhline(math.sqrt(kf.h) * 100, color="#444444", ls="--", lw=1.1,
                     label=f"カルマンフィルタ 一定 $\\hat{{\\sigma}}_{{\\epsilon_i}} = {math.sqrt(kf.h)*100:.1f}\\%$")
        ax_s.set_title(f"{code}：残差ボラティリティ $\\sigma_{{\\epsilon_i}}(t)$ の推移（月率 %）", fontweight="bold")
        ax_s.set_ylabel("$\\sigma_{\\epsilon_i}(t)$ [%]")
        ax_s.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)

        yr_step = 10 if code == "GE" else 5
        for ax in (ax_b, ax_s):
            ax.xaxis.set_major_locator(mdates.YearLocator(yr_step))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes[-1, 0].set_xlabel("年")
    axes[-1, 1].set_xlabel("年")
    fig.savefig(OUT_DIR / "fig_pf_states.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_pf_states.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # 図B: 前提条件の改善確認（カルマンフィルタ vs 粒子フィルタの 正規Q-Q & 二乗誤差ACF）
    # ==========================================================================
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 8.6), constrained_layout=True)
    lags = np.arange(1, 13)

    for r, code in enumerate(["GE", "GS", "AMZN"]):
        item = store[code]
        kf = item["kf"]
        pf: PFResult = item["pf"]
        dk = item["diag_kf"]
        dp = item["diag_pf"]
        c = colors[code]
        n = len(kf.std_innov)

        # 左列: 正規 Q-Q プロットのビフォー・アフター重ね合わせ
        ax_qq = axes[r, 0]
        (osm_k, osr_k), _ = stats.probplot(kf.std_innov, dist="norm")
        (osm_p, osr_p), _ = stats.probplot(pf.std_innov_pf, dist="norm")
        ax_qq.scatter(osm_k, osr_k, color="#999999", s=12, alpha=0.65,
                      label=f"カルマンフィルタ（JB={dk['jb_stat']:.1f}, $p={dk['jb_p']:.1e}$）")
        ax_qq.scatter(osm_p, osr_p, color=c, s=14, alpha=0.85,
                      label=f"粒子フィルタ（JB={dp['jb_stat']:.2f}, $p={dp['jb_p']:.2g}$）")
        q_grid = np.array([-3.2, 3.2])
        ax_qq.plot(q_grid, q_grid, color="#d62728", lw=1.3, label="標準正規分布 $\\mathcal{N}(0,1)$ 理論直線")
        ax_qq.set_title(f"{code}：正規Q-Qプロット比較（外れ値の解消確認）", fontweight="bold")
        ax_qq.set_xlabel("理論分位点 $\\mathcal{N}(0,1)$")
        ax_qq.set_ylabel("標本分位点")
        ax_qq.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

        # 右列: 二乗標準化誤差 e_t^2 の自己相関（ボラティリティの塊の解消確認）
        ax_acf = axes[r, 1]
        acf_k2 = acf_values(kf.std_innov ** 2, max_lag=12)
        acf_p2 = acf_values(pf.std_innov_pf ** 2, max_lag=12)
        conf = 1.96 / math.sqrt(n)
        w = 0.36
        ax_acf.bar(lags - w / 2, acf_k2, width=w, color="#aaaaaa",
                   label=f"カルマンフィルタ $e_t^2$（LB $p={dk['lb12_e2_p']:.1e}$）")
        ax_acf.bar(lags + w / 2, acf_p2, width=w, color=c,
                   label=f"粒子フィルタ $e_t^2$（LB $p={dp['lb12_e2_p']:.2g}$）")
        ax_acf.axhline(conf, color="#d62728", ls="--", lw=0.85)
        ax_acf.axhline(-conf, color="#d62728", ls="--", lw=0.85)
        ax_acf.axhline(0.0, color="#333333", lw=0.7)
        ax_acf.set_xticks(lags)
        ax_acf.set_title(f"{code}：二乗誤差 $e_t^2$ の自己相関比較（ボラティリティの塊）", fontweight="bold")
        ax_acf.set_xlabel("ラグ（月）")
        ax_acf.set_ylabel("ACF ($e_t^2$)")
        ax_acf.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.savefig(OUT_DIR / "fig_pf_diagnostics_compare.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_pf_diagnostics_compare.png", bbox_inches="tight")
    plt.close(fig)

    with open(OUT_DIR / "pf_vs_kf_summary.json", "w", encoding="utf-8") as f:
        json.dump(comp_rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
