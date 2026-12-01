# Time-Varying CAPM Beta Estimation via State-Space Models (Kalman Filter & Particle Filter)

東京大学「数量ファイナンス特論Ⅰ（証券投資：理論と実践）」第5回課題の実装コード一式です。  
米国株式3銘柄（**GE / S&P 500**, **GS / S&P 500**, **AMZN / NASDAQ**）の月次超過リターンを対象に、状態空間モデルによる時変CAPM-$\beta_i(t)$ の推定・感度分析・残差診断、および確率的ボラティリティを組み込んだ粒子フィルタ（Particle Filter）による拡張検証を行います。

## ディレクトリ構成

- `kalman_capm_analysis.py` — 基本モデル（ランダムウォーク時変CAPM-$\beta$）のカルマンフィルター・大域的最尤推定（Global MLE）・プロファイル対数尤度・標準化予測誤差の診断検定（図1・図2・図5および要約CSVを出力）
- `step1_basic_kf.py` — 講義配布Rコード（`KF_UT_2026.R`）の単一初期値手順を忠実に再現するベースライン確認スクリプト
- `step_extra_initial_beta.py` — 初期期待値 $b_i(1) \in \{0.5, 1.0, 1.5, 2.0\}$ のズレがフィルタリングおよび最尤推定に与える影響の検証スクリプト（図3を出力）
- `step_extra_ge_2d_contour.py` — GEにおけるデータ期間延長（〜2020/10 vs 〜2021/10）に伴う2変数対数尤度関数の等高線・探索軌跡および直近推定経路の検証スクリプト
- `step_extra_ge_2020_2021.py` — （参考）プロファイル対数尤度断面の比較スクリプト
- `step_particle_filter_sv.py` — 観測残差分散 $\sigma_{\epsilon_i}^2(t) = \exp(h_i(t))$ の時間変化（確率的ボラティリティ）を導入したブートストラップ粒子フィルタの推定・残差診断比較スクリプト（図6・図7を出力）
- `data/` — 月次リターンおよび米国FF金利データ（CSV）
- `output_py/` — 各スクリプトが生成する図表（PDF / PNG）および推定結果・検定統計量CSV

## セットアップと再現手順

Python 3.10+ 環境で以下のコマンドにより全図表・数値結果を再現できます。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. カルマンフィルター主推定・分散/ゲイン推移・前提条件診断（図1, 図2, 図5）
python kalman_capm_analysis.py

# 2. 初期値 b_i(1) の感度検証（図3）
python step_extra_initial_beta.py

# 3. GEのデータ期間延長に伴う対数尤度変化の検証（図4）
python step_extra_ge_2020_2021.py

# 4. 確率的ボラティリティ付き粒子フィルタによる発展検証（図6, 図7）
python step_particle_filter_sv.py
```
