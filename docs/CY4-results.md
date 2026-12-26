# CY4 — Reference Recording Analysis and Physical Model Calibration: 実験結果・検証報告

- **作成日**: 2026-12-26
- **実装バージョン**: `cymbal-lab 0.4.0-cy4`
- **実行環境**: Linux x86_64 (`Python 3.14.10`, `NumPy / SciPy`, `threadpoolctl` 検査済み)
- **負荷制限ポリシー**: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `nice -n 15`, 単一プロセス逐次実行（`os_threads=1`, `libgomp num_threads=1`）
- **CY3 試聴記録（追加試聴含む）**: [CY3-listening-notes.md](CY3-listening-notes.md)
- **実録音解析レポート**: [cy4_reference_analysis.json](../outputs/metadata/cy4_reference_analysis.json)
- **較正ログ・原因分解**: [cy4_calibration_report.json](../outputs/metadata/cy4_calibration_report.json)
- **SAV 数値監査レポート**: [cy4_sav_audit.json](../outputs/metadata/cy4_sav_audit.json)
- **CY4 全 WAV 実験レポート**: [cy4_report.json](../outputs/metadata/cy4_report.json)

---

## 1. 実録音の入手元・ライセンス・録音条件（分析・較正専用）

ユーザー提供のローカル音源アーカイブ（`/home/ohashi/link.restic/afzwk-suoha/dtm_2012-2017/sounds/`）から、ライセンスがアーカイブ内で明示確認できたアコースティック・ライドシンバル実録音 3 種（計 20 音）を選定し、**ファイルをリポジトリへ複製・再配布せずアーカイブから直接読み込んで分析・較正のみに使用**した（最終合成音源の発音には一切使用しない）。

| ソース | 入手元 URL | 作者 | 確認済みライセンス | 楽器情報 | 録音条件・チャンネル | 利用・再配布上の制約 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DRSKit 2.0.1** (`DRSKit2_0_1.zip`) | `http://www.drumgizmo.org` | Lars Muldjord, Bent Bisballe Nyeng (DrumGizmo Team) & Jes Eiler (DRSDrums) | **CC BY-NC 3.0 Unported** (`README.TXT` 直接確認) | Paiste Formula 602 (thin crash を Ride として使用) | 44.1 kHz / 32-bit float / 13 ch 同時収録（**Ch 7: OHR Røde NT5**, **Ch 8: Close Beyerdynamic MCE 86 II**、最大 15.85 s） | 非商用研究・分析のみ。生音声の再配布なし。**同一セッション・無正規化のためゾーン間音量比較が可能**。 |
| **AVL-BlackPearl-5-1.0** (`.h2drumkit`) | `https://www.bandshed.net/avldrumkits/` | Glen MacArthur (AVLinux / AVL Drumkits) | **GPL** (`drumkit.xml` 直接確認) | **Sabian AAX 20" Ride** (Bow / Bell / Shank 各 5 Velocity) | 44.1 kHz / 16-bit / Mono（最大 7.80 s） | 分析専用。再配布なし。打撃別正規化の可能性があるため絶対音量比較は慎重扱い。 |
| **AVL-RedZep-5-1.0** (`.h2drumkit`) | `https://www.bandshed.net/avldrumkits/` | Glen MacArthur (AVLinux / AVL Drumkits) | **GPL** (`drumkit.xml` 直接確認) | **Zildjian A 24" Ride** (Bow / Bell / Shank 各 5 Velocity) | 44.1 kHz / 16-bit / Mono（最大 10.98 s） | 分析専用。再配布なし。Hold-out 検証ターゲットとして使用。 |

全 20 サンプルの個別ファイル名および SHA-256 ハッシュは [cy4_reference_analysis.json](../outputs/metadata/cy4_reference_analysis.json) に記録済み。

---

## 2. 実録音分析結果と CY3 Baseline との定量比較

拡張した [reference_analysis.py](../src/cymbal_lab/reference_analysis.py) および [analyze_wav.py](../experiments/analyze_wav.py) により、1/3 オクターブ帯域別エネルギー比率・T20/T30/推定 T60、Attack 時間、Spectral Centroid/Flux、狭帯域ピーク・ビート間隔、ESPRIT 減衰正弦波推定を実施した。

![Real References vs CY3 Bow](../outputs/plots/cy4/cy4_ref_vs_cy3_bow_third_octave.png)
![Real References vs CY3 Bell](../outputs/plots/cy4/cy4_ref_vs_cy3_bell_third_octave.png)

| 対象 | Dur (s) | Attack (ms) | Centroid (Hz) | Wash Cent (Hz) | Flux | Tail $r_{\max}$ | Tail Mod (%) | $T_{60}$ Lo (s) | $T_{60}$ Mid (s) | $T_{60}$ HiMid (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DRSKit F602 OHR Bow Med** | 5.64 | 0.77 | 3543 | 3389 | 0.435 | 0.436 | 12.5 | 0.87 | 11.21 | 2.92 |
| **DRSKit F602 OHR Bow Hard** | 8.44 | 0.68 | 3233 | 3530 | 0.434 | 0.415 | 11.2 | 3.04 | 10.25 | 5.78 |
| **AVL Sabian AAX 20" Bow Med** | 2.00 | 0.70 | 3237 | 2905 | 0.367 | 0.734 | 17.4 | 3.22 | 4.85 | 3.11 |
| **AVL Zildjian A 24" Bow Med** | 7.22 | 0.05 | 3388 | 2538 | 0.396 | 0.311 | 12.4 | 1.40 | 9.07 | 2.69 |
| **DRSKit F602 OHR Bell Tip** | 12.40 | 0.14 | 5922 | 2950 | 0.297 | 0.482 | 8.0 | 7.98 | 7.95 | 2.40 |
| **AVL Sabian AAX 20" Bell** | 1.97 | 0.86 | 3366 | 2745 | 0.246 | 0.620 | 20.5 | 1.93 | 3.70 | 1.97 |
| **CY3 Combined Bow Hard (`B05`)** | 4.00 | 0.25 | **5146** | **4598** | 0.335 | 0.175 | 6.5 | 3.68 | **3.70** | **2.07** |
| **CY3 Combined Bell Med (`B06`)** | 4.00 | — | 4156 | 3807 | 0.211 | 0.477 | 7.1 | 0.20 | 3.60 | 2.17 |

### 実録音から判明した CY3 との 4 大ギャップ
1. **300–1600 Hz 帯の 20–25 dB 不足**: 3 種の実録音すべてに `315–800 Hz` の豊かな低中域ボディ（`-5 〜 -13 dB`）があるのに対し、CY3 は遠方界 Fraunhofer Rayleigh 積分＋双極子係数により同帯域が `-27 〜 -38 dB` まで落ち込んでいた。
2. **Bell の過度な強調**: 同一セッション無正規化収録の DRSKit OHR では **`Bell - Bow RMS = +0.73 dB`**（AVL Sabian AAX 20" でも `+0.83 dB`、AVL Zildjian 24" でも `+2.39 dB`）であるのに対し、CY3 は同一速度比較で **`+8.55 dB`** と大幅に過大で、Edge は逆に `-1.98 dB` と反転していた。
3. **1/3 オクターブ $T_{60}$ 傾斜**: 実録音は中域（`400 Hz – 2.5 kHz`）が `5–10 s` と長く、高域（`12.5–16 kHz`）が `0.4–1.0 s` へ急峻に減衰する。CY3 は中域が短すぎ、超高域が長すぎた。
4. **実物の自然なうなり（Beating）**: 実録ライドも `TailR = 0.28–0.48`（DRSKit / Zildjian 24"）、`Mod% = 11–18%` の自然なうなりを持つ（推定限界注記: 収録時間・ノイズフロア・部屋の残響・マイク特性の影響を含むため、ESPRIT 推定極をすべて単一の独立構造モードとは断定しない）。

---

## 3. Bell / Bow / Edge バランス原因分解と物理較正

[cy4_calibration.py](../src/cymbal_lab/cy4_calibration.py) および [calibrate_cy4.py](../experiments/calibrate_cy4.py) で、CY3 の Bell 過大問題を物理要因ごとに段階的に切り分けた（同一速度 `v=0.62`, `Standard` エンジン、`bell_level_trim_db = 0.0 dB`）：

| 段階 | 適用した物理要因 | Bell − Bow RMS | Bell − Bow Peak | Edge − Bow RMS | Bow Centroid | Bell Centroid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0. CY3 Baseline** | 遠方界無バッフル放射 + 11g / 2.8e8 Hertz | **`+8.55 dB`** | `+2.88 dB` | **`-1.98 dB`** | 4770 Hz | 4400 Hz |
| **1. + 3D Fresnel 近接・オフアクシス放射** | `d=0.90 m, el=58°, bypass=1.4` | **`+3.29 dB`** (-5.26 dB) | `+2.82 dB` | **`+3.37 dB`** | 4017 Hz | 3399 Hz |
| **2. + CY4 減衰・Bell カラー減衰** | 1/3-oct $T_{60}$ フィット + Bell/中心支持減衰 | `+3.26 dB` | `+5.02 dB` | `+3.10 dB` | 4112 Hz | 3532 Hz |
| **3. + 木製スティック Hertz 較正** | `m=23 g, K_H=6.0e7 N/m^(3/2)` | **`+1.68 dB`** (-1.58 dB) | `+2.25 dB` | **`+4.02 dB`** | **3070 Hz** | 2198 Hz |
| **4. + Bell ショルダー位置 (`r=0.20`)** | 頂点外し打撃 + 接触コンプライアンス | **`+1.96 dB`** | **`+1.24 dB`** | **`+4.02 dB`** | **3070 Hz** | 2206 Hz |
| **最終 Natural Ride (Full, `bell_h=1.08`)** | Bell ピング明瞭化（`bell_trim = 0 dB`） | **`+4.80 dB`** | `+3.89 dB` | **`+3.87 dB`** | **2935 Hz** | **2379 Hz** |
| **実録基準 (DRSKit OHR / AAX 20")** | 同一セッション収録 | `+0.73 / +0.83 dB` | `-4.95 / -0.61 dB` | `+6.63 / +5.92 dB` | 3237–3543 Hz | 3366–5922 Hz |

- **最大の物理原因**: (1) 遠方界軸対称放射モデルによる $n \ge 2$ Bow モードの過減衰と $n=0$ Bell モードの過放射（3D 有限距離 Fresnel + オフアクシス角 `58°` で一挙に `-5.26 dB` 改善）、(2) 過小なスティック有効質量（`11 g`）＋過大な鋼鉄並み接触剛性（`2.8e8`）による柔軟 Bow での力積不足（木製スティック相当 `23 g / 6.0e7` でさらに `-1.58 dB` 改善しつつ Bow 力積を `0.084 -> 0.194 N·s` へ回復）。

![CY4 Calibrated vs References Bow](../outputs/plots/cy4/cy4_calibrated_vs_references_bow.png)
![CY4 Calibrated vs References Bell Edge](../outputs/plots/cy4/cy4_calibrated_vs_references_bell_edge.png)

---

## 4. 段階的パラメータ同定と Hold-Out 検証

- **Stage A-1（減衰, Nelder-Mead, 296 evals, `2.69 s`）**: 60% AVL Sabian AAX 20" + 40% DRSKit OHR の 1/3 オクターブ $T_{60}$ に対し `log-T60 MSE = 0.0484` へ収束（`base=0.630, mid_slope=0.191, hf_slope=1.149, hf_exp=3.20, low_stand=0.926`）。
- **Stage A-2（3D Fresnel 放射, 18 試行, `19.0 s`）**: `mic_distance=0.90 m, elevation=58°, bypass=1.4` で Train RMSE `10.22 dB`（Light）→ Stage B の Hertz 較正後に **`5.28 dB`** まで改善。未学習の **Hold-Out 検証（AVL Zildjian A 24" & DRSKit Close）** でも `11.44 dB`（Light）と過学習なく同等の傾向を確認。
- **Stage B（双方向 Hertz + 非線形, 9 + 3 試行, `7.2 s` + NL 検証）**: `stick_mass=23 g, K_H=6.0e7, v_max=5.8 m/s, vel_exp=1.18` で Bow Hard 力積 **`0.1939 N·s`**（CY3 の 2.3 倍）、Bow Med/Hard Centroid **`2935 / 3148 Hz`**（実録音 `2840–3543 Hz` に一致）、連続パターンでの SAV 非線形エネルギー比 `peak_Vnl = 1.7–2.3%`（物理上限 `relaxation_factor = 0.85 <= 1.0` を厳守、弱打 `0.22%`）。

---

## 5. CY3 数値実装の追加確認（Section 11 監査結果）

![CY4 SAV Numerical Audit](../outputs/plots/cy4/cy4_sav_numerical_audit.png)

1. **プリワーピング式の再導出と妥当性**:
   - CY3 の 3 レベル台形剛性 SAV 式 $(q^{n+1}-2q^n+q^{n-1})/\Delta t^2 + 2\sigma(q^{n+1}-q^{n-1})/(2\Delta t) + \omega_{\text{pre}}^2(q^{n+1}+q^{n-1})/2 = 0$ から特性方程式 $Az^2 - 2z + B = 0$ を再導出した結果、CY3 の無減衰プリワーピング式 $\omega_{\text{pre}}^2 = \frac{2(1-\cos(\omega\Delta t))}{\Delta t^2\cos(\omega\Delta t)}$ は **$\sigma=0, \omega\Delta t < \pi/2$ において数学的に厳密**（単一モード周波数誤差 $< 0.00003$ cents）であることを証明した。
   - 一方で、減衰モード（$\sigma > 0$）では未補正 $\sigma$ に高域減衰低下誤差（`96 kHz` で 8 kHz: `-13.4%`、結合最大周波数 `13.17 kHz`: 約 `-35%`）が残ることを発見した。これに対し、厳密減衰プリワーピング $\sigma_{\text{pre}} = \frac{\sinh(\sigma\Delta t)}{\Delta t\cos(\omega_d\Delta t)}$ および対応する $\omega_{\text{pre}}^2$ を導出し、CY3 既定挙動を保持したまま `exact_damped_prewarp=True` として CY4 に導入した（周波数・減衰誤差ともに **`< 1e-4`、実質マシン精度**）。
2. **SAV 修正離散エネルギーと真の物理エネルギーの差**:
   - 補助変数と実ポテンシャルの乖離 $\max|\frac{1}{2}\psi^2 - C_0 - V_{\text{nl}}(\mathbf{q})| / E_{\text{peak}}$ は `1x (48 kHz): 0.0676%` → `2x (96 kHz): 0.0202%` → `4x (192 kHz): 0.0050%` と厳密な **2 次精度 $O(\Delta t^2)$** で収束。
3. **SVD 圧縮 Rank $R$ の影響（$N_{\text{nl}}=64$）**:
   - `R=8 (62.7%, diff 34.5%)` → `R=12 (77.5%, 16.2%)` → `R=20 (89.4%, 6.85%)` → `R=32 (96.6%, 2.52%)` → `R=48 (99.1%)`。CY4 では精度と負荷のバランスから **`R=24`** を採用した。

---

## 6. エンジン構成比較（Light / Minimal-Hertz / Standard / Full）と音色 Preset

![CY4 Tiers and Presets Spectrum](../outputs/plots/cy4/cy4_tiers_and_presets_spectrum.png)

### 6.1 同一形状・同一 Jazz Swing イベント列（`7.028 s`, 1 スレッド）での 4 構成比較

| 構成 | 内容 | 描画時間 (s) | RTF | RSS (MB) | OS スレッド | Centroid (Hz) | Flux |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Light** (`B01`) | 線形 Shell + Fresnel 放射 + 仮想ハンマリング + 一方向打撃 | **0.0494** | **0.0070x** | 227.9 | 1 | 3969 | 0.306 |
| **Minimal-Hertz** (`B04`) | 線形 Shell + Fresnel 放射 + 双方向 Hertz（**ハンマリングなし・非線形なし**） | **0.0920** | **0.0131x** | 249.4 | 1 | 4759 | 0.310 |
| **Standard** (`B02`) | Light + 双方向 Hertz（**非線形なし**） | **0.0927** | **0.0132x** | 246.0 | 1 | 4613 | 0.303 |
| **Full** (`B03`) | Standard + 保存系 SAV 非線形結合（`N_nl=64, R=24, 96 kHz`） | **26.1115** | **3.7152x** | 255.3 | 1 | 4516 | 0.298 |

- **`Minimal-Hertz` および `Standard` は `Full` の約 280 倍高速（RTF `0.013x`、実時間の 75 倍速）**であり、通常の Ride 演奏における実用候補として極めて有望。`Full`（非線形結合）は強打や将来の Crash 展開に向けて保持する。

### 6.2 3 方向の音色 Preset（特定市販製品の再現ではない）

1. **[cy4_natural_ride.json](../presets/cy4_natural_ride.json)（Natural Ride）**: 実録音 3 種への物理較正を優先（音楽用 EQ・Bell トリム = `0.0 dB`）。
2. **[cy4_dark_jazz_ride.json](../presets/cy4_dark_jazz_ride.json)（Dark Jazz Ride）**: 柔らかい木製打撃（剛性 0.55x・接触 `2.20 ms`）、48 打痕の濃い仮想ハンマリング、控えめな Bell（物理＋音楽トリム `-2.0 dB`）、暗く温かい Wash（Jazz Swing Centroid `3010 Hz`）。
3. **[cy4_defined_ride.json](../presets/cy4_defined_ride.json)（Defined Ride）**: 鋭いチップ接触（`0.67 ms`）、控えめなハンマリング（22 打痕）、締まった減衰による明瞭なスティック粒立ち（Centroid `5065 Hz`）。

---

## 7. 残る問題と CY5 への提案

### 残る問題
1. **Natural Ride の Bell ピング明瞭度と音量のトレードオフ**: `bell_hardness_scale=0.88` では `Bell-Bow RMS = +1.96 dB` と理想的な音量バランスだった一方 Bell Centroid が `2206 Hz` とやや暗く、`1.08` へ上げると `Bell-Bow RMS = +4.80 dB` へ増加した。実物の Bell の高次局在モード形状（Bell 曲率・頂点肉厚プロファイル）自体の FEM 形状較正が根本解となる。
2. **高域（12.5–16 kHz）シマー量の不足**: Bow 単発では `250 Hz – 10 kHz` が実録音と極めて良好に一致したが、`12.5–16 kHz` が実録音比で約 `8–12 dB` 低い（木製スティックの広い接触時間 `1.7 ms` によるローパス効果＋高域モード密度の影響）。
3. **単一 Ride 形状での外挿限界**: 実録音の 3 個体（Paiste F602 / Sabian AAX 20" / Zildjian A 24"）はそれぞれサイズ・重量・合金が異なり、1 つの仮想形状で完全一致はしない。

### CY5（Ride / Crash / Hi-Hat 展開）への提案
1. **エンジン構成の用途別戦略**: 通常 Ride 演奏の標準ベースとして軽量な `Minimal-Hertz` / `Standard`（RTF `0.013x`）を軸に据え、強打や **Crash（強い幾何学的非線形立ち上がり・大振幅 Wash）** には `Full`（SAV 非線形結合＋より薄肉な Crash Shell FEM プロファイル）を積極適用する。
2. **Bell 形状プロファイルの精密化**: Bell 径・高さ・ショルダー曲率・肉厚勾配をパラメータ化し、Bell/Bow 音色とレベル比を形状側からも調整可能にする。
3. **Hi-Hat 物理モデル**: 上下 2 枚の軸対称 Shell モーダルバンク＋開度依存の片側 Hertz 衝突（シズル／半開きバズ）＋フットチック閉鎖衝撃＋空気キャビティ減衰を CY5 の中核課題とする。
