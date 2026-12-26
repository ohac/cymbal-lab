# CY5 — Parametric Cymbal Engine / Ride, Crash and Hi-Hat: 実験結果・検証報告

- **作成日**: 2026-12-26
- **実装バージョン**: `cymbal-lab 0.5.0-cy5`
- **負荷制限ポリシー**: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `nice -n 15`, 単一プロセス逐次実行（`os_threads=1`, ピーク RSS `418.92 MB`）
- **CY4 試聴記録**: [CY4-listening-notes.md](CY4-listening-notes.md)（CY1〜CY4 全 WAV の SHA-256 ハッシュを完全保持）
- **実験メタデータ**: [cy5_report.json](../outputs/metadata/cy5_report.json)
- **再現スクリプト**: [run_cy5.py](../experiments/run_cy5.py)

---

## 1. Ride 連続打撃に関する CY3 vs CY4 追加比較（Section 3）

CY4 の試聴で `Minimal-Hertz`（`B04` / `D05`）が CY3（`C06`）より不自然評価となった原因を、同一の打撃イベント列（Jazz Swing および Lingering Restrikes）で切り分けた：

| 条件（同一イベント列） | 描画時間 | Centroid (Hz) | Low+LowMid 比率 | HighMid+Air 比率 | 平均接触時間 | 平均力積 | 終盤変調 RMS | 終盤 $r_{\max}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CY3 Classic — Minimal-Hertz Swing** | 0.065 s | 8866 | **3.7%** | 80.5% | **0.51 ms** | 0.048 N·s | **9.8%** | 0.508 |
| **CY3 Classic — Standard Swing** | 0.073 s | 8624 | **5.0%** | 73.0% | **0.53 ms** | 0.046 N·s | **11.4%** | **0.415** |
| **CY4 Natural — Minimal-Hertz Swing** | 0.093 s | 4759 | **13.3%** | 71.7% | **1.54 ms** | 0.123 N·s | **26.1%** | 0.747 |
| **CY4 Natural — Standard Swing** | 0.097 s | 4613 | **24.7%** | 63.7% | **1.50 ms** | 0.113 N·s | **21.4%** | 0.762 |
| **CY3 Classic — Standard Restrikes (`R05`)** | 0.047 s | 7398 | 1.8% | 67.7% | 0.43 ms | 0.057 N·s | 84.8% | 0.879 |
| **CY4 Natural — Standard Restrikes (`R02`)** | 0.062 s | 4824 | 16.2% | 44.3% | 1.23 ms | 0.113 N·s | 14.1% | 0.810 |

- **原因の定量特定**: CY4 では木製チップ相当の長い接触時間（`1.50–1.54 ms`、CY3 の約 3 倍）と 300–1200 Hz 帯の強い Fresnel 放射＋長い $T_{60}$（約 7.8 s）が重なった結果、連続打撃（Jazz Swing）で低中域エネルギーが `13.3–24.7%` まで蓄積し、終盤の包絡変調が **`21–26%`（CY3 の 2.5 倍）** に増大していた。
- **Ride での非線形寄与（Soft / Med / Hard）**: 強打では `peak_Vnl = 1.01%`, 線形比スペクトル L2 差 `14.5%`（弱打 `3.3%`, 中打 `6.7%`）。一方、薄肉 Crash では同差が `55.5%` に達する。

---

## 2. 共通パラメトリックエンジン設計と CY6 Rust/WASM 事前計算シリアライズ

[engine.py](../src/cymbal_lab/engine.py) に Ride・Crash・Hi-Hat プレート共通の物理パイプラインを統合した：

- **構造**: `CymbalEngineSpec`（物理パラメータと `MusicalAdjustments` を明示分離）× `ComputeQualityConfig`（音色 Preset から独立して `light / minimal_hertz / standard / full`, モード数, SVD Rank, Oversampling を指定可能）。
- **事前計算と再生の分離**: `compile_cymbal()` が FEM 固有モード・放射重み・仮想ハンマリング混合行列・疎非線形結合テンソルを構築して `CompiledCymbalArtifact` を生成し、`save_compiled_artifact()` により原子的 `.npz` + `.meta.json` へ保存。
- **CY6 Rust/WASM 埋め込みメモリ試算（実測シリアライズ結果）**:
  - 512 線形モード＋動径プロファイル＋混合行列: **`528.0 KB`（`f32`）**
  - 64 非線形モード × SVD Rank 24 結合テンソル: **`390.0 KB`（`f32`）**
  - フル非線形シンバル 1 枚あたり **合計 ~0.92 MB** で外部ファイル非依存埋め込み可能。

---

## 3. Ride Preset 群とパラメトリックスイープ

![CY5 Ride Presets Comparison](../outputs/plots/cy5/cy5_ride_presets_comparison.png)

5 種の Ride Preset を共通エンジン上に整備した（CY3 互換音色と CY4 較正音色を双方保持）：
1. [cy5_ride_cy3_classic.json](../presets/cy5_ride_cy3_classic.json) — **CY3 Classic Ride**（CY3 の明るく明瞭な音色を完全互換保持）
2. [cy5_ride_natural.json](../presets/cy5_ride_natural.json) — **Natural Ride**（CY4 実録音較正版）
3. [cy5_ride_dark_jazz.json](../presets/cy5_ride_dark_jazz.json) — **Dark Jazz Ride**（暗め・柔らかめ・控えめ Bell）
4. [cy5_ride_defined.json](../presets/cy5_ride_defined.json) — **Defined Ride**（明瞭な粒立ち）
5. [cy5_ride_bright.json](../presets/cy5_ride_bright.json) — **Bright Ride**（EQ ではなく厚肉 `2.35 kg`・高アーチ `28 mm`・硬めチップ `15 g / 1.5e8`・44° 放射による物理設計）

### パラメトリックスイープ結果（同一基準からの単一変数変化）

| 変更パラメータ | 質量 (kg) | 最低モード (Hz) | Bow Centroid (Hz) | Bell Centroid (Hz) | Bell−Bow RMS (dB) | Bow 接触時間 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`20"`, 標準肉厚, Bell 24 mm) | 1.84 | 102.9 | 3242 | 2542 | +4.72 | 1.70 |
| 直径 `18"` / `22"` | 1.53 / 2.19 | 92.6 / 84.9 | **3441 / 3027** | 2592 / 2505 | +3.81 / +3.97 | 1.52 / 0.69 |
| 肉厚 `-20%` / `+20%` | 1.47 / 2.21 | 83.6 / 88.6 | **3110 / 3258** | 2407 / 2579 | +3.66 / +4.12 | **1.96 / 1.46** |
| Bell 高 `18 mm` / `32 mm` | 1.83 / 1.86 | 102.9 / 102.9 | 3168 / 3175 | 2524 / 2506 | **+1.22 / +1.58** | 1.63 / 1.64 |
| スティック硬さ `0.35` / `0.90` | 1.84 | 102.9 | **2430 / 3840** | **1872 / 3045** | +1.29 / +6.09 | 1.87 / 1.61 |

---

## 4. Crash Cymbal の実装と非線形性の寄与

![CY5 Crash vs References](../outputs/plots/cy5/cy5_crash_vs_references_third_octave.png)
![CY5 Crash 16 Hard Nonlinear Overview](../outputs/plots/cy5/cy5_overview_crash16_hard_nonlinear.png)

共通 Shell FEM エンジンから **16" Thin Crash**（[cy5_crash_16_thin.json](../presets/cy5_crash_16_thin.json), `0.831 kg`, `1.30->0.84->0.54 mm`）および **18" Medium Crash**（[cy5_crash_18_medium.json](../presets/cy5_crash_18_medium.json), `1.271 kg`, `1.55->1.02->0.66 mm`）を構築した。

- **16" Thin Crash 線形（Standard）vs 非線形（Full SAV）速度比較**:
  - Soft (`v=0.30`): `peak_Vnl = 0.55%`, スペクトル L2 差 **`14.8%`**, エネルギー収支誤差 `7.78e-14`
  - Medium (`v=0.62`): `peak_Vnl = 1.50%`, スペクトル L2 差 **`37.3%`**, エネルギー収支誤差 `3.96e-14`
  - Hard (`v=0.95`): `peak_Vnl = 1.93%`, スペクトル L2 差 **`55.5%`**（Ride 強打の約 4 倍の強いエネルギー再分配！）, エネルギー収支誤差 `3.15e-14`
- **実録音（分析専用）との比較**: DRSKit Paiste Giant Beat Crash（Centroid `6178 Hz`）、AVL Sabian AA 16" Crash（`3389 Hz`）、AAX 17" Crash（`3864 Hz`）に対し、CY5 16" Thin（`4189 Hz`）・18" Medium（`3840 Hz`）は 315 Hz–16 kHz の 1/3 オクターブ分布・$T_{60}$ で妥当な範囲に収まった。

---

## 5. 14" Dual-Shell Hi-Hat の実装（検証済み物理 PoC）

![CY5 Hi-Hat Articulations](../outputs/plots/cy5/cy5_hihat_articulations_spectrum.png)
![CY5 Hi-Hat Groove Overview](../outputs/plots/cy5/cy5_overview_hihat_groove.png)

[hihat.py](../src/cymbal_lab/hihat.py) により、共通 Shell FEM で構築した **Top（14", `0.719 kg`, `f0=86.1 Hz`）** と **Bottom（14", `0.974 kg`, `f0=115.7 Hz`）** の独立振動状態を `96 kHz`（2x）で連成した（Preset: [cy5_hihat_14_pair.json](../presets/cy5_hihat_14_pair.json)）。

- **固有物理処理**: 時間変化ペダル開度 $g(t)$、外周 6 点・微小チルト付の片側圧縮専用 Hertz + ヒステリシス縁衝突（作用反作用 $+F_j / -F_j$）、閉鎖クランプ摩擦・近似空気キャビティ減衰、ペダル閉鎖衝撃（Chick）、ハンドチョーク。
- **検証済み動作実績**:
  - `H01 Closed`: `280` 縁衝突、強クランプ減衰で短く鋭い減衰（`min_F = 0.0 N`）
  - `H02 Half-Open (0.55 mm)`: **`146` 回の物理縁バズ・シズル衝突**（ピーク `67.3 N`, `min_F = 0.0 N`）
  - `H03 Open (15 mm)`: **`0` 衝突**（自由振動）
  - `H04 Pedal Chick`: スティック打撃ゼロで **`78` 回の閉鎖衝突** により Chick 音を生成（ピーク `37.6 N`）
  - `H05 Open->Closed + Choke`: 振動中閉鎖と 1.70 s ハンドチョークが発散なく動作
  - `H06 8th/16th Groove`: 4.2 s 連続演奏で **`1,742` 回の縁衝突** を安定処理（`RTF = 2.60x`, `min_F = 0.0 N`, クリッピングゼロ）
- **近似と限界の明示**: 閉鎖時の空気キャビティポンピングは 3D CFD ではなく開度依存減衰で近似し、縁接触は連続 2D FEM ではなく外周 6 点離散 Hertz 接触としている（検証済み PoC として位置付け）。

---

## 6. 組み合わせ演奏・計算時間・残る問題・CY6 Rust 移植提案

![CY5 Combined Performance](../outputs/plots/cy5/cy5_overview_cymbal_set_combo.png)

- **計算時間・メモリ（単一スレッド `os_threads=1`, `nice -n 15`）**:
  - Stage 1 Ride Audit: `110.9 s` (`RSS 280.7 MB`) / Stage 2 Crash: `119.1 s` (`300.4 MB`) / Stage 3 Hi-Hat: `41.2 s` (`293.4 MB`) / Stage 4 Combo (`8.5 s`: Hi-Hat `21.6 s` + Bright Ride Standard `0.07 s` + 16" Crash Full NL `31.9 s`): `54.7 s` (`peak RSS 418.9 MB`)。
- **残る問題と限界**:
  1. Crash の強非線形時（64 モード限定）の高域カスケード幅は、さらに高次モードまで結合対象を広げるか Airy 応力縮約を行えばより劇的な爆発的シマー（"shhh" 立ち上がり）が得られる可能性がある。
  2. Hi-Hat の実録音（DRSKit Closed Centroid `9991 Hz`, AVL Closed `11941 Hz`）と比べると、現在の 256 モード・14" Hi-Hat はやや中域寄りのため、10–18 kHz の高次モード増強・空気キャビティ高域バイパス調整が改善余地。
  3. Ride の Jazz Swing 連続演奏では、CY4 の長い接触時間による低中域蓄積と CY3 の明瞭さの中間バランスを、今後ユーザー試聴評価を踏まえて絞り込む必要がある。
- **CY6（Rust 最適化・移植）への提案**:
  1. `CompiledCymbalArtifact` の `.npz` + `.meta.json` 形式をそのまま Rust の静的バイナリ／`serde` ローダへ接続（512 モード `528 KB` + 非線形 `390 KB`）。
  2. 線形 ZOH 共振器・双方向 Hertz・Hi-Hat 6 点縁接触・SAV Sherman–Morrison 更新をすべて `f32` SIMD（`wide` / `std::simd` / WASM `simd128`）化することで、現在の Python `Full (RTF 3.7x)`・`Hi-Hat (RTF 2.5x)` を **リアルタイム余裕（`RTF < 0.1x`）** へ高速化可能。
  3. 同一の共通 Rust DSP クレートに Ride / Crash / Hi-Hat と `Light / Standard / Full` 品質切替を集約し、CY7 の Functone WASM Plugin ABI へクリーンに橋渡しする。
