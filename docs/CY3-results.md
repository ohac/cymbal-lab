# CY3 — Nonlinear Modal Dynamics and Strike Interaction: 実験結果・検証報告

- **作成日**: 2026-12-26
- **実装バージョン**: `cymbal-lab 0.3.0-cy3`
- **実行環境**: Linux x86_64 (`Python 3.14.10`, `NumPy / SciPy`, `threadpoolctl` 検査済み)
- **負荷制限ポリシー**: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `nice -n 15`, 単一プロセス逐次実行（`os_threads=1`, `libgomp num_threads=1`, ピーク RSS `376.65 MB`）
- **設定ファイル**: [cy3_shell_nonlinear_combined.json](../presets/cy3_shell_nonlinear_combined.json)
- **再現スクリプト**: [run_cy3.py](../experiments/run_cy3.py)
- **実験メタデータ**: [cy3_report.json](../outputs/metadata/cy3_report.json)
- **CY2 試聴記録**: [CY2-listening-notes.md](CY2-listening-notes.md)（CY1/CY2 全 WAV の SHA-256 ハッシュは不変のまま保持）

---

## 1. CY2 ユーザー試聴結果からの課題設定

[CY2-listening-notes.md](CY2-listening-notes.md) に記録した通り、CY2 の変肉厚 Bell+Bow 曲面 Shell（`C04`）＋減衰・空間放射改善（`B05` / `D01` / `D02` / `D06`）は CY1 から前進した一方で、以下の明確な課題が残った：

1. **余韻終盤の繰り返し感**: `D01 Shell Jazz Swing` と `D06 Humanized Jazz Swing` の双方で「最後のところが少し繰り返しっぽく聞こえる」と評価され、打撃位置・速度のランダム揺らぎ（Humanization）だけでは解決しなかった。
2. **実物シンバルらしい音色変化・Wash の不足**: 線形モーダル合成では打撃強度によるモード間エネルギー移動や振幅依存周波数変化（ピッチグライド／ウォッシュ成長）が生じない。
3. **固定力パルスによる一方向打撃の限界**: 既に振動しているシンバルへの連続打撃で、シンバル面の変位・速度に応じた接触解除・バウンス・再打撃アタック変化が表現できない。
4. **完全軸対称性の限界**: 軸対称 Shell では周方向波数 $n$ 間の線形結合がなく、実物のハンマリング・肉厚不均一による固有モードのハイブリッド化が欠如している。

CY3 ではこれら 3 要素（**保存系非線形モード結合**・**双方向 Hertz スティック接触**・**仮想ハンマリング非対称摂動**）を独立に ON/OFF 比較できる構成で実装・検証した。

---

## 2. 非線形モード結合モデルと結合係数の導出

### 2.1 基礎方程式と共通ポテンシャルエネルギー

CY2 の変肉厚 Bell+Bow 曲面 Shell（`C04`, 全 512 モード）の固有モード基底 $\{\phi_k(r,\theta)\}$ を再利用し、低・中域の主要 $N_{\text{nl}}$ モード（検証では $16, 32, 64$ モード、本番比較では $N_{\text{nl}} = 64$）を非線形結合サブシステム、残りの $512 - N_{\text{nl}}$ モードを従来の線形 ZOH 共振器としてハイブリッド統合した（[nonlinear_modal.py](../src/cymbal_lab/nonlinear_modal.py)）。

モード座標 $\mathbf{q} \in \mathbb{R}^{N_{\text{nl}}}$ の運動方程式：

$$
\ddot{q}_k + 2\sigma_k \dot{q}_k + \omega_k^2 q_k + \frac{\partial V_{\text{nl}}(\mathbf{q})}{\partial q_k} = F_k(t)
$$

ここで非線形ポテンシャルエネルギー $V_{\text{nl}}(\mathbf{q})$ は、von Kármán 平板＋Sanders–Koiter 曲面 Shell の幾何学的非線形面内ひずみ（$\varepsilon_r^{\text{nl}} = \frac{1}{2} w_{,r}^2$、曲率結合による線形膜ひずみ $\varepsilon^{\text{curv}} \propto \kappa w$）を正規直交膜ひずみ基底 $\{\psi_m(r,\theta)\}$ へ射影して構成した共通ポテンシャルから導出している：

$$
V_{\text{nl}}(\mathbf{q}) = \frac{1}{2} \sum_{m=1}^{R} \gamma_{\text{nl}} \left( s_m^{\text{lin}}(\mathbf{q}) + s_m^{\text{quad}}(\mathbf{q}) \right)^2 - V_{\text{lin,curv}}(\mathbf{q})
= \underbrace{V_3(\mathbf{q})}_{\text{曲面 Shell 特有の 2 次力}} + \underbrace{V_4(\mathbf{q})}_{\text{von Kármán 3 次力}}
$$

- **物理的導出と近似の明確化**:
  - **物理的根拠のある部分**: 質量正規化された CY2 Sanders–Koiter Shell の固有形状 $(u_r, u_z, u_\theta)$、半径方向勾配 $w_{,r}$・周方向勾配 $w_{,\theta}/r$、子午線曲率 $\kappa_s$・周方向曲率 $\kappa_\theta$、ヤング率 $E$・ポアソン比 $\nu$・変肉厚 $h(r)$ を直接積分して各ひずみモードの線形係数 $\mathbf{l}_m$（曲面効果）および対称 2 次行列 $\mathbf{Q}_m$（von Kármán 効果）を構築。
  - **周方向波数選択則**: 周方向積分 $\int_0^{2\pi} \text{trig}(n_p \theta)\text{trig}(n_q \theta)\text{trig}(n_m \theta)\,d\theta$ を解析的に評価し、$n_m = |n_p \pm n_q|$ を満たす組のみ計算（$N_{\text{nl}}=64$ で非ゼロ角度結合数 `5,987`）。
  - **SVD ランク圧縮**: ひずみモード空間を SVD で上位 $R = 20$ 基底に圧縮（$N_{\text{nl}}=64$ でエネルギー捕捉率 `89.47%`）。これにより 1 ステップの非線形力評価は $O(R \cdot N_{\text{nl}}^2)$ に抑えられ、密な 4 階テンソル $O(N_{\text{nl}}^4)$ を回避している。
  - **変位ベース近似と緩和係数 $\gamma_{\text{nl}}$**: 完全な Airy 応力関数の静的縮約（Thomas–Touzé 型）を行わず変位ベースひずみ射影を用いているため、面内緩和を欠く分の剛性過大評価を緩和する経験的係数 `relaxation_factor`（$\gamma_{\text{nl}} = 0.70$）を導入している。これは物理近似に伴う調整パラメータとして明示的に分離している。
  - **保存系の整合性**: 非線形力 $\mathbf{f}_{\text{nl}}(\mathbf{q}) = \nabla_{\mathbf{q}} V_{\text{nl}}(\mathbf{q})$ は常に同一ポテンシャル $V_{\text{nl}}$ の解析勾配であるため、対称性・エネルギー保存則が厳密に満たされる（有限差分勾配との相対誤差 $< 10^{-7}$ を単体テストで検証済み）。
  - **原子的ディスクキャッシュ**: 構築された結合テンソルは設定ハッシュ付きで `outputs/cache/nonlinear/` へ原子的保存（一時ファイル書き出し→`os.replace`）される。

### 2.2 エネルギー保存型 SAV 数値積分と周波数プリワーピング

無条件安定かつ離散エネルギー保存を満たす **Scalar Auxiliary Variable（SAV）法**（Shen, Xu & Yang 2018; Bilbao, Ducceschi & Zama 2023）を採用した：

$$
r(t) = \sqrt{2\bigl(V_{\text{nl}}(\mathbf{q}) + C_0\bigr)}, \qquad \mathbf{g}(\mathbf{q}) = \frac{\nabla V_{\text{nl}}(\mathbf{q})}{\sqrt{2(V_{\text{nl}}(\mathbf{q}) + C_0)}}
$$

台形則（Crank–Nicolson）離散化と Sherman–Morrison ランク 1 更新を組み合わせることで、各時間ステップで非線形反復や密行列分解を必要とせず $O(N_{\text{nl}})$ の閉形式更新で厳密な離散エネルギー収支を保証する。

さらに、台形則に伴う高域線形固有周波数のバイリニア歪み（ワーピング）を除去するため、各モードの離散剛性に厳密な **周波数プリワーピング** を導入した：

$$
\omega_{\text{pre},k}^2 = \frac{2\bigl(1 - \cos(\omega_k \Delta t)\bigr)}{\Delta t^2 \cos(\omega_k \Delta t)}
$$

これにより、オーバーサンプリング比較（`1x / 2x / 4x`）での対 `4x` スペクトル相対誤差がプリワーピング導入前の `0.81` から **`0.0251`（2x = 96 kHz）** まで改善し、かつ $10^{-14}$ レベルのエネルギー保存精度を維持できた。内部 96 kHz（`oversample=2`）で積分した後、アンチエイリアシング FIR（`scipy.signal.resample_poly`）で 48 kHz 出力へダウンサンプルしている。

---

## 3. エネルギー収支・数値安定性・スケーリング検証

![CY3 Energy Conservation and Scaling](../outputs/plots/cy3/cy3_energy_conservation_and_scaling.png)

### 3.1 エネルギー保存と減衰・外力収支

| 検証条件 | $N_{\text{nl}}$ | 内部 $f_s$ | 相対エネルギー収支誤差 $\frac{|(E-E_0)-(W_{\text{ext}}-D_{\text{damp}})|}{E_{\text{peak}}}$ | ピーク $V_{\text{nl}} / E_{\text{tot}}$ | 最小 SAV 引数 $2(V_{\text{nl}}+C_0)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 無減衰・無外力 自由非線形振動 | 32 | 96 kHz | **`7.67e-14`** | `1.78%` | $> 0$（正値維持） |
| 減衰あり・強打（外力仕事＋散逸収支） | 32 | 96 kHz | **`3.82e-14`** | `0.44%` | `4.9999` |
| 減衰あり・強打（外力仕事＋散逸収支） | 64 | 96 kHz | **`2.97e-14`** | `8.04%` | `4.9945` |
| Combined パターン（7.03 s, 12 打撃） | 64 | 96 kHz | **`1.25e-13`** | `0.56%` | $> 0$ |

- クリップ・強制正規化を一切用いずに、全 18 WAV（単発・長時間連続打撃）で `NaN / Inf / Clipping = 0` を達成。
- 非線形係数ゼロ（$\gamma_{\text{nl}}=0$）時の線形 Baseline との一致、弱打時の線形極限収束、および決定論的再レンダリング一致は [test_cy3.py](../tests/test_cy3.py) で自動検証済み。

### 3.2 結合モード数スケーリング（1.5 s @ 96 kHz, 1 スレッド）

| $N_{\text{nl}}$ | SVD Rank $R$ | SVD 捕捉率 | 非ゼロ角度結合 | 結合構築時間 | 1.5 s 描画時間 | RTF | ピーク $V_{\text{nl}}/E$ | RSS (MB) | OS スレッド |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | 16 | 87.76% | 447 | 0.011 s | 3.800 s | 2.53x | 0.28% | 151.8 | 1 |
| **32** | 20 | 88.19% | 1,547 | 0.035 s | 4.240 s | 2.83x | 0.43% | 164.4 | 1 |
| **64** | 20 | 89.47% | 5,987 | 0.149 s | 5.494 s | 3.66x | 8.04% | 166.6 | 1 |

### 3.3 オーバーサンプリング収束とエイリアシング確認（$N_{\text{nl}}=32$, 0.5 s）

| 倍率 | 内部 $f_s$ | 描画時間 (0.5 s) | 相対エネルギー誤差 | 18 kHz 超エネルギー比率 | 対 4x スペクトル相対 L2 差 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1x** | 48 kHz | 0.685 s | `1.68e-14` | `0.0248%` | `0.0639` |
| **2x（採用）** | 96 kHz | 1.393 s | `3.55e-14` | `0.0240%` | **`0.0251`** |
| **4x（参照）** | 192 kHz | 2.740 s | `6.07e-14` | `0.0236%` | `0.0000` |

`2x (96 kHz)` で `4x` とスペクトル相対差 `2.5%` まで収束し、18 kHz 以上の帯域エネルギー比率も `0.024%` で安定しているため、エイリアシングは無視できる水準に抑えられている。

---

## 4. 打撃強度に対する線形 vs 非線形比較（Group A）

![CY3 Linear vs Nonlinear Velocities](../outputs/plots/cy3/cy3_linear_vs_nonlinear_velocities.png)

変肉厚 Shell（`C04`, Bow 4.0 s, 同一の一方向力パルス）に対する速度別比較：

| 打撃強度 | モデル | Peak (dBFS) | RMS (dBFS) | Wash Centroid (Hz) | Hi-Wash/Lo 比 | ピーク $V_{\text{nl}}/E$ | 余韻変調 RMS | 余韻自己相関 $r_{\max}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Soft (`v=0.28`)** | Linear (`A01`) | -27.3 | -56.9 | 3293 | 1.43 | 0.00% | 20.4% | 0.458 |
| **Soft (`v=0.28`)** | Nonlinear (`A02`) | -27.1 | -56.9 | 3324 | 1.43 | **0.36%** | 20.2% | 0.494 |
| **Medium (`v=0.62`)** | Linear (`A03`) | -15.7 | -46.4 | 3481 | 1.74 | 0.00% | 20.2% | 0.461 |
| **Medium (`v=0.62`)** | Nonlinear (`A04`) | -15.7 | -45.3 | 3554 | 1.87 | **3.23%** | 16.4% | 0.554 |
| **Hard (`v=0.95`)** | Linear (`A05`) | -9.4 | -40.2 | 3706 | 2.12 | 0.00% | 19.9% | 0.465 |
| **Hard (`v=0.95`)** | Nonlinear (`A06`) | -9.6 | **-38.1** | **3779** | **2.24** | **8.04%** | **12.3%** | **0.397** |

- **弱打での線形極限収束**: `v=0.28` では `peak_Vnl = 0.36%`、スペクトル・RMS とも線形モデルとほぼ一致。
- **強打での非線形エネルギー移動**: `v=0.95` では `peak_Vnl = 8.04%` に達し、RMS が `+2.1 dB` 増加（高域・中域へのエネルギー再分配と Wash 成長）、`Hi-Wash/Lo` 比が `2.12 -> 2.24` へ上昇。さらに強打の余韻では包絡変調 RMS が `19.9% -> 12.3%`、自己相関ピークが `0.465 -> 0.397` へ低減した。

---

## 5. 双方向スティック接触モデル（Hertz + ヒステリシス）の結果

![CY3 Bidirectional Restrike Physics](../outputs/plots/cy3/cy3_bidirectional_restrike_physics.png)

CY1/CY2 の一方向力パルスを保持したまま、[bidirectional_strike.py](../src/cymbal_lab/bidirectional_strike.py) として独立した双方向 Hertz + Lankarani–Nikravesh ヒステリシス減衰接触を実装した：

$$
F_c(\delta, \dot{\delta}) = \begin{cases}
K_c \delta^{3/2} \max\!\left(0,\; 1 + \frac{3(1-e^2)}{4}\frac{\dot{\delta}}{v_0}\right), & \delta = z_{\text{stick}} - w_{\text{cymbal}}(r_s,\theta_s) > 0 \\
0, & \delta \le 0
\end{cases}
$$

- **片側接触（圧縮のみ）の保証**: 全打撃で `min_force_n = 0.0 N` を厳密に満たし、非物理的な引張力は発生しない。
- **4x サブステップ（192 kHz）** でスティック変位・速度とシンバル打撃点 $(r_s, \theta_s)$ の瞬時変位 $w = \sum_k \phi_k(r_s,\theta_s) q_k$・速度 $\dot{w}$ を双方向連成。
- **振動中再打撃の物理応答（`C06_cy3_bidir_only_lingering_restrikes` 全 9 打撃）**:
  - 既存の振動により衝突瞬間のシンバル面変位は `-0.19 mm` 〜 `+0.82 mm`、面速度は `-0.40 m/s` 〜 `+0.83 m/s` と大きく変動し、実効衝突相対速度・ピーク接触力（`194 N` 〜 `604 N`）・接触時間（`0.19 ms` 〜 `1.24 ms`）・バウンス回数（計 `23` 回）が動的に変化した。
  - 特に剛性の高い **Bell（打撃 #8）** では `0.21 ms` の単一鋭利バウンス（ピーク `604 N`）、柔軟な **Bow（打撃 #1–#6）** では `0.73–1.24 ms` にわたる `2〜5` 回の微細マルチバウンスが自然に創発した。
- **重要な定量観察（今後の校正課題）**:
  - Bow 強打（`B03`）での双方向 Hertz 接触の総力積は `0.0839 N·s` となり、CY2 の一方向力パルス（約 `0.150 N·s`）より約 44% 小さく、接触の立ち上がりが鋭いため固定ゲイン版では Peak が `-19.6 dBFS`（`B01` 比で約 `-10 dB`）、Attack Centroid が `8916 Hz`（よりブライト）に変化した。
  - その結果、Combined モデル（`B05` / `C01`）では双方向接触由来の低い力積により SAV の非線形エネルギー比 `peak_Vnl` が `0.31%–0.62%` に留まった（一方向力パルス使用時の `B02: 8.04%`、`C05: 5.12%` より弱い）。固定ゲイン版と `-1 dBFS` 正規化版を分けて生成しているため、音色比較は `normalized/` 版を併用し、実測スティック質量・接触剛性の校正は CY4 の主要課題とする。

---

## 6. 仮想ハンマリング非対称摂動の検討結果

[asymmetry.py](../src/cymbal_lab/asymmetry.py) では、軸対称 Shell 基底上の物理的摂動として 28 個の仮想ハンマリング打痕（空間局所的な肉厚摂動 $\delta h(r,\theta)$ と残留応力／剛性摂動 $\delta \kappa(r,\theta)$）を定義し、上位 256 モードを周波数近接ブロック（ブロック幅 48 モード）ごとに質量行列・剛性行列の物理摂動 $\delta \mathbf{M}, \delta \mathbf{K}$ として組み立て、一般化固有値問題

$$
(\mathbf{K}_0 + \delta\mathbf{K})\mathbf{C} = \tilde{\omega}^2 (\mathbf{M}_0 + \delta\mathbf{M})\mathbf{C}
$$

を解いた（実測ハンマリング形状ではなく仮想摂動であることを明記）。

- **CY1/CY2 の経験的 Frequency Split との違い**: 経験的 Split は単に縮退ペア $(n,\cos)/(n,\sin)$ の固有周波数をわずかにずらすだけで、モード形状 $\phi_k$ も異なる $n$ 間の結合も変わらない。一方、CY3 の物理摂動では異なる周方向波数 $n_1 \neq n_2$ 間で固有ベクトルが実際に混合（ハイブリッド化）し、2D モード形状と打撃点励起重み・空間放射重みの双方が一貫して再計算される。
- **定量診断（計算時間 `0.016 s`）**:
  - 平均クロス-$n$ 混合率: **`12.44%`**（最大 **`63.64%`**、10% 超の混合を示すモード数 **`88 / 256`**）
  - 平均相対周波数シフト: **`0.43%`**（最大 **`1.09%`**）
- **余韻ループ感への顕著な効果（`B04_asymmetry_only`）**:
  - Bow 強打の後半余韻における自己相関ピーク $r_{\max}$ が、線形 Baseline（`B01: 0.465`）から **`0.234`** へほぼ半減し、**CY3 の 3 要素の中で単体として最大の余韻ループ感低減効果**を示した。

---

## 7. 独立アブレーションおよび CY2 との余韻・Wash 比較（Group B & C）

![CY3 Independent Ablations and Tail](../outputs/plots/cy3/cy3_independent_ablations_tail.png)

### 7.1 Group B: Bow 強打（`v=0.95`, 4.0 s）独立因子比較

| ID | 構成 | Peak (dBFS) | RMS (dBFS) | Attack / Wash Centroid (Hz) | Spectral Flux | Hi-Wash/Lo 比 | 余韻変調 RMS | 余韻自己相関 $r_{\max}$ (lag) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B01** | Linear Baseline (`C04` 変肉厚 Shell) | -9.4 | -40.2 | 5466 / 3706 | 0.310 | 2.12 | 19.9% | 0.465 (140 ms) |
| **B02** | Nonlinear Coupling Only (`N_nl=64`) | -9.6 | -38.1 | 5443 / 3779 | 0.232 | 2.24 | **12.3%** | 0.397 (295 ms) |
| **B03** | Bidirectional Hertz Only | -19.6 | -50.8 | 8916 / 4910 | 0.329 | **2.73** | 15.7% | 0.399 (140 ms) |
| **B04** | Virtual Hammering Asymmetry Only | -12.5 | -38.7 | 5093 / 3521 | 0.307 | 1.77 | 16.4% | **0.234** (45 ms) |
| **B05** | Combined CY3 (NL + Bidir + Asym) | -21.2 | -51.6 | 8046 / 4598 | **0.339** | 2.18 | 16.3% | 0.334 (450 ms) |

### 7.2 Group C: 連続演奏パターンと CY2 `D01` との終盤余韻比較

![CY3 Overview Combined Jazz Swing](../outputs/plots/cy3/cy3_overview_combined_jazz_swing.png)
![CY3 Overview Combined Lingering Restrikes](../outputs/plots/cy3/cy3_overview_combined_lingering_restrikes.png)

| WAV | モデル・パターン | 描画時間 | Peak (dBFS) | Spectral Flux | ピーク $V_{\text{nl}}/E$ | 終盤余韻 $r_{\max}$ (lag) | 終盤変調 RMS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CY2 D01** | CY2 Linear Shell — Jazz Swing | 0.08 s | -11.3 | 0.278 | 0.00% | 0.445 (140 ms) | 17.8% |
| **CY3 C01** | Combined CY3 — Jazz Swing (12打/39バウンス) | 24.78 s | -22.2 | **0.338** | 0.56% | 0.484 (45 ms) | 23.3% |
| **CY3 C05** | NL Only — Jazz Swing (一方向力パルス) | 24.68 s | -11.6 | 0.278 | **5.12%** | 0.550 (95 ms) | 27.7% |
| **CY3 C02** | Combined CY3 — Accented Ride (12打/34バウンス) | 26.04 s | -17.8 | 0.308 | 0.62% | **0.077** (80 ms) | 37.9% |
| **CY3 C03** | Combined CY3 — Soft/Hard Mixed (8打/16バウンス) | 22.46 s | -19.6 | 0.268 | 0.46% | 0.363 (120 ms) | 19.1% |
| **CY3 C04** | Combined CY3 — Lingering Re-Strikes (9打/23バウンス) | 21.17 s | -22.2 | 0.237 | 0.51% | **0.128** (140 ms) | 22.9% |
| **CY3 C06** | Bidir Only — Lingering Re-Strikes (9打/23バウンス) | 0.07 s | -19.7 | 0.212 | 0.00% | 0.345 (185 ms) | 12.1% |

- **重要な知見（弱振幅余韻の物理的限界の確認）**:
  - `C02 Accented Ride`（`r_max = 0.077`）や `C04 Lingering Re-Strikes`（`r_max = 0.128`）では終盤余韻の周期性が劇的に解消された一方、`C01 Jazz Swing` では依然 `r_max = 0.484`（周期 `45 ms` ≒ 22 Hz ビート）が残存している。
  - これは、**振幅が減衰した終盤余韻では非線形項（$O(q^2), O(q^3)$）が急激に小さくなり線形挙動へ戻る**ためであり、弱振幅の余韻のループ感は「非線形結合だけでは解決せず、長寿命に残る少数の近接モード対の減衰・非対称分布の設計」が依然として鍵であることを裏付けている。

---

## 8. 計算時間・メモリ使用量・テスト検証

- **スレッド制限遵守**: 全ステージを通じて `os_threads = 1`, `libgomp num_threads = 1` を `threadpoolctl` と `/proc/self/status` で確認。
- **メモリ使用量**: 単一スケーリング時 `151.8–166.6 MB`、全ステージ通算ピーク RSS **`376.65 MB`**。
- **計算時間（単一スレッド, `nice -n 15`）**:
  - 結合テンソル構築（`N_nl=64`, キャッシュミス時）: `0.149 s`（キャッシュヒット時は数 ms）
  - 仮想ハンマリング非対称摂動（256 モード）: `0.016 s`
  - 非線形 SAV レンダリング（`N_nl=64`, `96 kHz` 内部）: 4.0 s 音声で `14.5–14.8 s`（RTF 約 `3.6x`）、7.0 s パターンで `24.7–26.0 s`。
  - 双方向 Hertz 接触のみ（線形 512 モード, 6.0 s）: `0.066 s`（極めて軽量）。

---

## 9. 残る問題と CY4（実録音比較・パラメータ同定）への提案

### 9.1 現時点のモデルの限界・残る問題
1. **双方向 Hertz 接触の力積・レベル校正不足**: 現在の `stick_mass=11 g, K_c=2.8e8` では Bow 打撃の力積が一方向パルスより小さく（約 `-10 dB`）、Combined モデルでの非線形結合励起（`peak_Vnl = 0.56%`）が NL Only（`5.12%`）より弱くなってしまった。
2. **Jazz Swing 終盤余韻の残存ビート（`r=0.484`）**: 弱振幅域では非線形性が消えるため、長寿命低中域モードの空間不均一減衰や実録音ベースのモード別 $T_{60}$ 分布の同定が必要。
3. **変位ベース非線形結合の近似**: 完全な Airy 応力縮約の代わりに経験的緩和係数 $\gamma_{\text{nl}} = 0.70$ を用いている。また、非線形結合対象は下位 64 モードに限定されている。
4. **仮想形状・仮想ハンマリング**: 肉厚プロファイル・Bell 形状・28 打痕ハンマリングはいずれも仮想パラメータであり、実測ジャズライド個体の再現ではない。
5. **純 Python ループの SAV 計算速度**: 1 スレッドで約 `3.6x` RTF（CY6 の Rust 移植で 20〜50 倍の高速化が見込める）。

### 9.2 CY4（実録音比較・パラメータ同定）への具体的提案
1. **推奨する実録音収録条件（ユーザーまたは外部 CC0/検証済み素材）**:
   - **フォーマット**: `48 kHz / 24-bit / Mono`（近接 1 本またはオーバーヘッド 1 本、無加工・無リバーブ・無コンプ）。可能ならステレオ 2 ch の L/R 分離版も保持。
   - **収録ショット（同一固定ゲイン・同一マイキング距離で記録）**:
     - `Bell`: 弱・中・強（各 6〜8 秒の自然減衰を含む）
     - `Bow`: 弱・中・強（同上）
     - `Edge`: 弱・中・強（同上）
     - 連続演奏: ジャズ Swing Ride パターン（最後に 4 秒以上の自然余韻）
2. **CY4 で実施すべき定量比較項目（既存の `experiments/analyze_wav.py` を拡張）**:
   - オクターブ／1/3 オクターブ帯域ごとの $T_{60}$ 減衰曲線（低域 200 Hz〜高域 16 kHz の残存バランス）
   - Attack（0–30 ms）vs Early Wash（30–300 ms）vs Late Tail（1.5–3.5 s）のスペクトル包絡と Centroid 推移
   - 弱打→強打でのスペクトル変化量（高域 Wash 増分・RMS 対 Peak のクレストファクタ変化）による $\gamma_{\text{nl}}$ と Hertz 接触剛性 $K_c$・スティック有効質量 $m_s$ の校正
   - Bell / Bow / Edge 間の相対レベル差とスペクトル比（Bell 局在ピーク周波数帯の一致度）
   - 終盤余韻の包絡自己相関 $r_{\max}$ と狭帯域ピーク残存数の実録音ベースライン計測（実物のライド余韻が実際にどの程度の自己相関・ビートを持つかを定量把握する）
