# CY5.5 実験結果報告 — External Excitation, Stochastic Dynamics, and Brush/Mallet Exciters

- **フェーズ**: CY5.5 — External Excitation, Stochastic Dynamics, and Unified Brush/Mallet Exciters
- **バージョン**: `0.5.5-cy55`
- **実行環境**: Python 3.14.10 / Linux (`nice -n 15`, 単一スレッド BLAS/OMP 厳守: `OPENBLAS=1, OMP=1, MKL=1, NUMEXPR=1, BLIS=1`, 実測 `os_threads=1`, `libgomp num_threads=1`)
- **既存成果の保持**: CY1（34 WAV）・CY2（52 WAV）・CY3（36 WAV）・CY4（36 WAV）・CY5（34 WAV）の全ハッシュおよび `stochastic.enabled=False` 時のビット完全一致を維持。

---

## 1. CY5 ユーザー主観試聴結果の記録

CY5 の主観評価（合計: **良い 11 / 普通 4 / 不自然 2**）は [CY5-listening-notes.md](CY5-listening-notes.md) に原文通り保存し、全 34 本の CY5 WAV の SHA-256 を [cy5_wav_hashes.json](../outputs/metadata/cy5_wav_hashes.json) に固定した。

- **Ride（5/5 良い）**: CY3 Classic・CY4 Standard Restrikes・CY5 Bright すべて良好。`CY4 Standard Lingering Restrikes` の好評価により Ride における仮想ハンマリングの重要性が示唆された。
- **Crash（18" Medium 良い / 16" Thin 普通）**: 16" Thin の Wash・シマー立ち上がり・余韻複雑さが改善対象。
- **Hi-Hat（Closed / Half-Open / Groove 良い / Open 普通 / Pedal Chick & Open→Closed 不自然）**: ペダル閉鎖音（H04・H05）に不自然さが集中。

---

## 2. 汎用外部オーディオ励振インターフェース（Modal Resonator / サイドチェイン）

実装: [external_excitation.py](../src/cymbal_lab/external_excitation.py)

- **物理モデル上の位置付け**: 外部 PCM/WAV 信号 $u_j(t)$ を励振点 $(r_j, \theta_j)$ における**一方向の一般化外力** $F_k^{\text{ext}}(t) = \sum_j g_j \, \phi_k(r_j, \theta_j) \, e_k \, \tilde{u}_j(t)$ としてモーダル共振器へ注入する（外部励振体への反作用は返さない一方向モデルであることを明記）。
- **主な機能**:
  - 任意 NumPy 配列または WAV ファイル（自動リサンプリング・モノラル化）の入力
  - 因果的 DC 除去（20 Hz ハイパス）およびオプション帯域制限（Butterworth SOS）
  - 複数励振点 $(r_j, \theta_j)$ への独立励振・開始時刻・Gain 指定
  - 内蔵打撃（Stick）と外部励振の**同一振動状態 `z` 共有**による同時併用
  - 線形 ZOH（`standard`/`light`）および CY3/CY4 保存系非線形 SAV（`full`）の両対応
  - 入力終了後の自然な自由減衰、無入力時の厳密無音、既定 `dry_mix = 0.0`（共振器出力のみ）

| WAV | 外部入力 | 対象モデル / Tier | Render [s] | RTF | Centroid [Hz] | Peak [dBFS] | 備考 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `E01_ext_impulse_ride.wav` | 1.5 ms 帯域制限 Impulse | Bright Ride / Standard | 0.041 | 0.012 | 4177 | -31.1 | 最小インパルス応答確認 |
| `E02_ext_sine_sweep_ride.wav` | 120 Hz → 10 kHz 対数スイープ (2.0 s) | Bright Ride / Standard | 0.562 | 0.140 | 5626 | -20.0 | 個別固有モードの連続励起＋自由減衰 |
| `E03_ext_noise_multipoint_and_strike_ride.wav` | 2 点帯域制限ノイズ + 内蔵 Bell/Bow 打撃 | Bright Ride / Standard | 0.424 | 0.112 | 5468 | -8.4 | 状態共有による外部励振＋打撃の併用 |
| `E04_ext_percussive_crash_nonlinear.wav` | 短い打楽器的トランジェント | 16" Thin Crash / **Full SAV** | 15.15 | 3.787 | 5011 | -26.0 | SAV 相対エネルギー誤差 $3.8\times 10^{-14}$ |
| `E05_ext_sustained_chord_resonator.wav` | 持続和音（2.2 s）＋ 2.0 s 自由減衰 | Bright Ride / Standard | 0.630 | 0.150 | 987 | -42.5 | 汎用メタリック Resonator Effect 実演 |

---

## 3. 確率的ダイナミクス（Mechanism A〜E）の実装と独立アブレーション

実装: [stochastic.py](../src/cymbal_lab/stochastic.py)（すべて **物理シェル固有モード基盤上に載せる経験的・確率的 DSP 層** として明示分離。`enabled=False` 時は既存物理出力とビット完全一致）

| 機構 | 方式概要 | 追加エネルギー制御 |
| :--- | :--- | :--- |
| **A. ノイズ共振器励振** | White / Pink / 3-Band（Low/Mid/High 独立 Gain）、1〜4 点空間励振、固定減衰エンベロープまたは振動エネルギー連動 | エネルギー連動時は上界 `noise_energy_ceiling` による劣線形散逸設計で自己発振・正帰還を構造的に防止（追加エネルギー比 $< 0.04\%$） |
| **B. 打撃パラメータ微小変動** | イベント番号キーの SplitMix64 により半径・角度・速度・Hertz 剛性・反発係数を微小変動 | $0\%$（ユーザー演奏意図を保持する微小幅に制限） |
| **C. モード時間変動** | ブロック単位（48 sample = 1 ms）の相関 Ornstein–Uhlenbeck AR(1) 過程で周波数（$\pm 0.14\%$ 以内）・減衰率（$\pm 8\%$ 以内）を滑らかに状態保持更新 | $0\%$（クリック・人工ビブラート・過剰コーラスなし） |
| **D. 確率的モード間エネルギー伝達** | 隣接モード対へ微小ランダム角度 $\theta$ の **直交 2D Givens 回転** $R(\theta)$ を適用（偶数／奇数ペアを交互更新） | **厳密 $0\%$**（$\|R(\theta)\mathbf{z}\|^2 \equiv \|\mathbf{z}\|^2$、完全エネルギー保存・$O(M)$ 計算量） |
| **E. 直接シマーノイズ混合** | 4.8–16 kHz 帯域制限ノイズを **4 kHz 以上高域モード RMS** と打撃速度依存 Wash エンベロープ（$v^{1.6}$）で厳密ゲート混合 | 直接混合（無入力・Choke 時は厳密 `0.0`、余韻で高域ヒスが残留しないよう高域減衰へ追従） |

### Ride（CY4 Natural, Jazz Swing 7.03 s）独立アブレーション結果

| 条件 | Render [s] | RTF | Centroid [Hz] | Flux | Tail Mod [%] | Tail Autocorr $r$ | 追加励振比 | 直接ノイズ比 | 有効モード数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_baseline_off`（CY4 Standard） | 0.090 | 0.013 | 4613 | 0.303 | 21.4 | 0.762 | 0.0000 | 0.000 | — |
| `A1_noise_white_fixed` | 2.691 | 0.383 | 4509 | 0.305 | 21.2 | 0.758 | 0.00002 | 0.000 | 14.4 |
| `A2_noise_pink_fixed` | 2.675 | 0.381 | 4498 | 0.304 | 21.2 | 0.758 | 0.00002 | 0.000 | 14.4 |
| `A3_noise_3band_energy_3pt` | 2.742 | 0.390 | 4544 | 0.305 | 21.2 | 0.758 | 0.00001 | 0.000 | 14.3 |
| `B_strike_variation_only` | 1.120 | 0.159 | 4518 | 0.319 | 22.9 | 0.763 | 0.0000 | 0.000 | 15.5 |
| **`C1_modal_drift_independent`** | **1.496** | **0.213** | **4535** | **0.319** | **7.1** | **0.442** | **0.0000** | **0.000** | **13.3** |
| `C2_modal_drift_shared` | 1.508 | 0.215 | 4597 | 0.314 | 30.2 | 0.848 | 0.0000 | 0.000 | 14.5 |
| **`D_givens_diffusion_only`** | **1.284** | **0.183** | **4310** | **0.351** | **19.3** | **0.793** | **0.0000** | **0.000** | **18.8** |
| `E_direct_shimmer_only` | 1.257 | 0.179 | 6366 | 0.307 | 21.4 | 0.761 | 0.0000 | 0.113 | 14.3 |
| `Combo_balanced_medium` | 3.379 | 0.481 | 4956 | 0.324 | 23.1 | 0.825 | 0.0000 | 0.043 | 16.8 |

**重要な発見**:
1. **周期的余韻の改善には `C1`（モード独立 OU 微小変動）が最も顕著な効果**を示した（`Tail Mod: 21.4% -> 7.1%`, `Tail Autocorr r: 0.762 -> 0.442`, Centroid 保持 `4535 Hz`）。一方、全モード共有ドリフト `C2` はうなり位相が揃ってしまい逆効果（`30.2%`, `r=0.848`）であった。
2. **モード間エネルギー分散には `D`（エネルギー保存型 Givens 回転）が最も強力**で、追加エネルギーゼロのまま有効モード数を `14.4 -> 18.8`、Spectral Flux を `0.303 -> 0.351` へ押し上げた。
3. **Seed 間の音色一貫性**: 異なる 3 組の Seed（11 / 22 / 33）で `Centroid = 4976 / 4833 / 4920 Hz`（$\pm 1.5\%$ 以内）、`RMS = -32.54 / -32.08 / -32.15 dBFS`（$\pm 0.25\text{ dB}$ 以内）と Preset 個性を保った自然な揺らぎを確認した。

---

## 4. 16" Thin / 18" Medium Crash の Wash・シマー改善と軽量代替可能性

| WAV | 方式 | Render [s] | RTF | Attack→Wash Centroid [Hz] | Air T60 [s] | Tail Mod [%] | Tail $r$ | 直接シマー比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K01_crash16_linear_baseline_hard.wav` | 16" Linear OFF | 0.026 | 0.006 | 7468 → 4093 | 1.50 | 17.9 | 0.781 | 0.000 |
| （参考: CY5 `K03_crash16_thin_hard_nonlinear.wav`） | 16" Full SAV NL | ~19.0 | ~4.2 | — | — | — | — | 0.000 |
| **`K02_crash16_linear_stoch_hard.wav`** | **16" Linear + Stoch (Hard v=0.95)** | **2.18** | **0.485** | **7620 → 5138** | **2.09** | **12.0** | **0.437** | **0.153** |
| **`K03_crash16_linear_stoch_soft.wav`** | **16" Linear + Stoch (Soft v=0.32)** | **1.98** | **0.496** | **6437 → 5147** | **3.54** | **12.5** | **0.559** | **0.039** |
| `K04_crash18_med_stoch_hard.wav` | 18" Medium Linear + Mild Stoch | 2.39 | 0.478 | 6430 → 4262 | 1.87 | 9.3 | 0.481 | 0.048 |

- **軽量モデルによる Full SAV 代替の可能性**: Python 実行時点で **約 8.7 倍高速**（`2.18 s` vs Full SAV `~19 s`、Rust 移植後は 512 モード線形＋Givens＋シマーが $O(M)$ なので **RTF $< 0.02$** が見込める）でありながら、強打時（`K02`）は高域シマーと Wash が自然に立ち上がり（`direct_noise_ratio = 15.3%`, `Tail r: 0.781 -> 0.437`）、弱打時（`K03`）はシマー比が `3.9%` に自動で抑えられる打撃強度応答を獲得した。最終的な採否はユーザー試聴で判断する。

---

## 5. Hi-Hat Pedal Chick の原因分析と改善

実装: [hihat.py](../src/cymbal_lab/hihat.py)（既定 `pedal_chick_character=0.0` で CY5 ビット完全互換を維持）

### 原因分析（CY5 `H04` vs 実録音 2 種）

| 指標 | 実録音: DRSKit Paiste F602 Foot (OHR) | 実録音: AVL Sabian Rock Hat Pedal | CY5 旧モデル (`H01`, char=0.0) | **CY5.5 改善版 (`H02`, char=0.90)** |
| :--- | :---: | :---: | :---: | :---: |
| **Attack 10–90% [ms]** | **24.63** | **23.04** | **0.88**（単発スパイク！） | **17.33**（漸進的 20 ms 閉鎖） |
| **Centroid [Hz]** | **9708** | **11105** | 8766 | **9156** |
| **Low (100–400 Hz) [%]** | 12.2 | 5.2 | **0.02**（欠如） | **3.6**（エア・クッション回復） |
| **Low-Mid (400–1.2 kHz) [%]** | 7.4 | 4.3 | **0.06**（欠如） | **4.3** |
| **Air (8–20 kHz) [%]** | 39.8 | 52.4 | 68.7 | **62.3** |
| **High-Mid / Air T60 [s]** | 0.29 / 0.21 | 0.22 / 0.14 | 0.14 / 0.13（過剰減衰） | **0.17 / 0.17** |

**判明した 3 つの根本原因**:
1. CY5 のペダル閉鎖トリガが `g <= 0.4 mm` 交差時の **1 サンプル単発スパイク**（`Atk 10–90 = 0.88 ms`）だったため、実物の傾いた縁が約 18–25 ms かけて擦れ合いながら閉じる「ツッ・チック（*tsss-CHK*）」の立ち上がりが欠落していた。
2. 閉鎖時に上下シンバル間に閉じ込められる空気の圧縮音（170–760 Hz の低中域ボディ）が完全に欠如していた（`Low+LowMid = 0.08%` vs 実録 `9.5–19.6%`）。
3. 閉鎖直後から `closed_extra_damping = 42 s⁻¹` が即座に最大適用され、Chick の自然な短い余韻が過度に刈り取られていた。

**CY5.5 での改善内容**（物理縁接触＋経験的 Chick Exciter の役割分離）:
- 既存の単発トリガを無効化し、6 点の傾いた縁に沿った **0〜18 ms の漸進的マイクロ接触列＋縁擦過ノイズ励振** を Top/Bottom 共振器へ注入。
- 閉鎖直前の空気圧縮（170–760 Hz 低中域パフ）と空気抜け金属摩擦（6.8–17.5 kHz *tsss-CHK*）を厳密ゲート付きの経験的直接成分として少量合成（静止時・Choke 時は厳密 `0.0`）。
- 閉鎖直後約 200 ms のみクランプ減衰を緩やかに遷移させ（0.55x → 1.0x）、Closed / Half-Open / Groove の良好な音色を一切崩さずに `H02`・`H03`（Open→Closed＋Choke）・`H05`（Groove）を改善した。

---

## 6. 共通 Exciter 体系と Brush / Mallet の実装結果

実装: [exciters.py](../src/cymbal_lab/exciters.py)

シンバル本体 Preset（`CompiledCymbalArtifact` / `CompiledHiHatPair`）と独立して **Stick / Mallet / Brush / External Audio / Stochastic Noise** の 5 種 Exciter を組み合わせ可能にした。

### Mallet（Soft Felt / Medium Felt / Hard Rubber）
- **物理近似**: 低剛性・高有効質量・高ヒステリシス損失の **双方向 Hertz 接触** ＋ 5 点ガウス重み空間パッチ平均（フェルト径より短波長の空間モードを物理的に自然減衰）。
- **軽量比較方式**: 滑らかな $\sin^{2.2}(\pi t/T_c)$ パルスによる `mode="smooth_pulse"` を併設し、Hertz 方式と比較可能にした。
- **Mallet Roll / Cymbal Swell**: 左右交互打撃位置＋SplitMix64 微小揺らぎ＋クレッシェンド包絡で 18" Medium Crash の滑らかな Swell（`X07`）を実装。

### Brush（Tap / Slap / Sweep / Scrape / Swirl）
- **物理／経験的ハイブリッド近似**:
  1. ワイヤー束ファン幅（`contact_spread_norm`）にわたる確率的マイクロ打撃列（Tap: 5–12 本、Slap: 9–19 本＋パーム成分、Sweep/Scrape/Swirl: 旋盤溝への連続マイクロ引っ掛かり）
  2. 複数ファン点（4 点）の独立帯域制限ノイズによる連続共振器励振。**64 sample (1.33 ms) ブロック境界の空間モード応答を $C^0$ 線形補間**し、さらに開始・停止に $\ge 12\text{ ms}$ コサインフェードを適用して **連続移動・開始停止時のクリックを完全防止**。
  3. 圧力×掃引速度で厳密ゲートされた直接ワイヤー擦過音（全体 RMS の 12.8–14.0% に抑え、無接触 `pressure=0` および Choke 時は厳密 `0.0`）。
- **Hi-Hat Brush**: 既存の 14" Dual-Shell Hi-Hat にそのまま接続し、Closed → Half-Open シズル → Closed の連続 Brush Groove（`X08`）を実装。

### Brush / Mallet 試聴 WAV（X01〜X08）定量測定結果

| WAV | 楽器 × Exciter | Render [s] | RTF | Centroid [Hz] | Peak [dBFS] | 接触時間 [ms] / 直接擦過比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `X01_ride_exciter_stick_ref.wav` | Bright Ride × Stick（基準 4 打） | 0.036 | 0.007 | **7225** | -10.5 | 基準 Stick（Hertz） |
| `X02_ride_mallet_soft_felt_hertz.wav` | Bright Ride × Soft Felt Mallet (Hertz) | 0.740 | 0.148 | **1005** | -34.6 | `mean_contact = 3.01 ms`, 5 点面積平均 |
| `X03_ride_mallet_hard_rubber_hertz.wav` | Bright Ride × Hard Rubber Mallet (Hertz) | 0.736 | 0.147 | **3397** | -23.5 | `mean_contact = 0.82 ms`, 5 点面積平均 |
| `X04_ride_mallet_soft_pulse_light.wav` | Bright Ride × Soft Felt (Smooth Pulse) | 0.736 | 0.147 | **441** | -41.8 | `mean_contact = 3.51 ms`（軽量比較） |
| `X05_ride_brush_jazz_swing.wav` | Bright Ride × Brush Jazz Swing | 1.508 | 0.251 | **10649** | -38.9 | 202 micro-impacts, 直接擦過比 **12.9%** |
| `X06_ride_brush_sweep_swirl.wav` | Bright Ride × Brush Sweep/Scrape/Swirl | 2.349 | 0.452 | **10472** | -24.0 | 313 micro-impacts, 直接擦過比 **14.0%** |
| `X07_crash18_mallet_swell.wav` | 18" Medium Crash × Soft Felt Swell | 1.751 | 0.302 | **1820** | -29.2 | 48 交互打撃, `mean_contact = 5.01 ms` |
| `X08_hihat14_brush_groove.wav` | 14" Hi-Hat × Brush Continuous Groove | 2.314 | 0.514 | **10850** | -21.3 | 293 micro-impacts, Closed/Half-Open 連続 |

---

## 7. 公開パラメータ体系と Seed 設計

- **有効性が確認できた公開候補パラメータ**:
  - 確率的ダイナミクス（`StochasticConfig`）: `enabled`, `randomness`, `excitation_noise`, `shimmer`, `wash`, `strike_variation`, `modal_drift`, `modal_diffusion`
  - Hi-Hat（`render_hihat_events`）: `pedal_chick_character`, `open_shimmer`
  - Mallet（`MalletParams`）: `hardness`, `effective_mass_kg`, `contact_stiffness_k_h`, `contact_time_ms`, `contact_loss_restitution`, `contact_area_radius_norm`, `mode`
  - Brush（`BrushParams`）: `brush_density`, `wire_stiffness`, `pressure`, `sweep_speed`, `contact_spread_norm`, `noise_color`, `direct_scrape_mix`
- **分離 Seed 体系**:
  - `instrument_seed`: 個体差・モード独立 OU ドリフト用
  - `performance_seed`: 打撃イベント番号キーの SplitMix64 微小変動用（ブロック分割・キャッシュに非依存）
  - `noise_seed` / `chick_seed` / `brush.seed`: 連続励振ノイズ・Givens 拡散・Pedal Chick・Brush マイクロ打撃用

---

## 8. CY6 Rust / WASM 移植設計仕様（Section 12）

| 項目 | 設計仕様（CY6 移植ターゲット） |
| :--- | :--- |
| **事前計算とランタイムの分離** | FEM・放射・減衰・仮想ハンマリング・非線形係数（必要時）は Python/オフライン側で `CompiledCymbalArtifact` へシリアライズ済み。Rust/WASM ランタイムはモードテーブル読込のみで外部ファイルアクセス不要。 |
| **ランタイム状態変数** | 線形/確率モーダル ($M=512$): 複素状態 `z_re[M], z_im[M]` (4 KB in `f32`), 係数 `a_re/im[M], b_re/im[M], gam_re/im[M]` (12 KB), OU 状態 `u_f[M], u_d[M]` (4 KB), フィルタ SOS 状態 (< 1 KB), Hertz スティック/マレット状態 (`x_s, v_s`, 16 B) → **合計約 24 KB/楽器（L1 キャッシュ常駐可能！）**。Dual-Shell Hi-Hat ($2\times 256$) でも **約 26 KB**。 |
| **PRNG 仕様（WASM 決定論）** | イベント単位変動は **SplitMix64**（整数 64-bit 演算のみで Python・Rust・WASM 間でビット完全一致）、連続ノイズ／Givens 回転は **Xoshiro128++ / PCG32**（ブロック長に依存せずサンプル／固定制御ステップ 48 sample で進行）。OS 乱数・浮動小数点非決定命令は使用しない。 |
| **処理単位と計算量** | 音響サンプル単位 (48 kHz): 複素 1 極更新 `z = a*z + b*F` と内積出力 `Re(gam * z)` = 約 $8M$ FLOPs/sample（$M=512$ で ~196 MFLOPs/s）。制御ブロック単位 (48〜64 sample = 1.0–1.33 ms): OU 係数更新・直交 Givens 回転・Brush 空間補間 = 全体負荷の **5% 未満**。 |
| **SIMD 化の可能性** | Structure-of-Arrays（`z_re[M]`, `z_im[M]` 連続配置）により `wasm32` `simd128`（`f32x4`）および x86 AVX2（`f32x8`）で 4〜8 モード同時更新が直結可能。直交 Givens 回転も偶数／奇数ストライド 2 ペアをそのまま SIMD 化可能。 |
| **`f32` 化の影響と対策** | $M=512$ の複素極半径 $|a_k| = e^{-\sigma_k / 48000}$ は低域長減衰モード（$T_{60}\approx 12\text{ s}$）で $1 - |a_k| \approx 1.2\times 10^{-5}$ となり `f32` 仮数 24-bit（$\varepsilon \approx 1.2\times 10^{-7}$）で約 1% の減衰誤差が出得る。**対策**: 事前計算テーブルからの極計算のみ `f64` で行い、ランタイムのモード回転は `f32`（または低域 32 モードのみ `f64`）とし、ブロック境界での `z` ノルム検証テストを CY6 で設ける。 |
| **WASM 再現性の注意点** | `fast-math` / FMA 縮約の差による微小ドリフトを避けるため IEEE-754 厳格演算を維持し、三角関数（Givens `sin/cos`・極更新）は微小角近似または決定論的テーブル／多項式実装（`libm` 固定）を採用する。 |
| **将来 Functone Plugin ABI 案** | 1) **Percussion Instrument Mode**: イベントリスト（Stick / Mallet / Brush ジェスチャ / Pedal / Choke）を受け取り連続振動状態を保持して Q4.28 Planar Audio を出力。<br>2) **Audio-In Resonator Effect Mode**: サイドチェイン／入力オーディオチャネル配列＋励振点 `(r, theta, gain)` を受け取り、内蔵打撃と同一の `CymbalState` へ一般化外力注入して共振出力（`dry_mix` 可変）を返す構成。 |

---

## 9. 計算時間・メモリ使用量・検証結果

- **CY5.5 実行時間（単一スレッド・`nice -n 15`）**:
  - Stages 1–5（23 WAV + アブレーション 10 条件 + プロット 7 枚）: `155.02 s`（ピーク RSS `725.5 MB`）
  - Stage 6 Brush/Mallet（8 WAV + プロット 3 枚）: `17.26 s`（ピーク RSS `448.1 MB`）
  - 合計 **31 WAV（＋正規化版 31 WAV）、プロット 10 枚**、クリッピング 0 件、NaN/Inf 0 件。
- **回帰・検証テスト**: CY1〜CY5.5 全 52 テスト（`test_cy1.py` 20 + `test_cy2.py` 10 + `test_cy3.py` 6 + `test_cy4.py` 4 + `test_cy5.py` 5 + `test_cy55.py` 7）を単一スレッド制限下で実行・確認（CY1〜CY5 全 WAV ハッシュ保持・確率処理 OFF ビット一致・Seed 再現性・無入力無音・減衰・Choke・外部励振・Hi-Hat Pedal Chick・Mallet・Brush クリックレス検証）。

---

## 10. 残る問題と CY6 への提案

1. **Brush / Mallet の実録音比較未実施**: 今回は物理構造と音楽的バランスで初期較正したが、実録 Brush Sweep / Mallet Swell との比較による微調整余地がある（特に Soft Felt Mallet の低域 vs 中域バランス、および Brush 連続擦過の粒度感）。
2. **Ride の `Combo_balanced_medium` の尾の変調**: 単体の `C1`（モード独立 OU ドリフト）では `Tail Mod: 21.4% -> 7.1%` まで大幅に低減したが、`D`（Givens 拡散）や `B` と同時適用した `Combo` では一部帯域の再結合で自己相関値が残るケースがある。最終的には **ユーザー試聴で `R02`（弱）・`R03`（中）・`R05`（Givens のみ）のどれが最も自然か** を確認し、CY6 Rust 既定プロファイルを確定する。
3. **Hi-Hat 96 kHz ループの計算コスト**: Python 実装では Hi-Hat が `RTF ~ 1.5–3.0` と最も重いが、構造は単純な 2×256 複素極更新＋6 点縁接触なので、CY6 の Rust/SIMD 化で **50〜100 倍高速化（RTF < 0.03）** が最も大きく効く対象である。
4. **CY6 着手順序の提案**: (1) 線形 ZOH + 双方向 Hertz + 外部励振の最小 Rust コア → (2) CY5.5 確率層（SplitMix64 + OU + Givens + 高域ゲートシマー）と Mallet/Brush Exciter・Sizzle 付加処理 → (3) Dual-Shell Hi-Hat（改善 Pedal Chick 付）→ (4) 必要に応じた SAV 非線形オプション → (5) Python 出力との数値一致・RTF・WASM ビルド検証。

---

## 11. CY5.5 最終補足実験（独立 OU モード変動・Sizzle Cymbal・Brush Ride 調整）

- **CY5.5 ユーザー主観試聴記録**: [CY5.5-listening-notes.md](CY5.5-listening-notes.md)（**良い 24 / 普通 5 / 不自然 2**、シンバル演奏系 26 本中 不自然 0）
- **CY5.5 62 WAV ハッシュ固定**: [cy55_wav_hashes.json](../outputs/metadata/cy55_wav_hashes.json)（固定ゲイン 31 本＋正規化 31 本 = 62 本を全件 SHA-256 保護）
- **CY6 Rust/WASM 移植スコープ・数値契約書**: [CY6-rust-contract.md](CY6-rust-contract.md)（PRNG・固定制御量子・OU・Givens 物理エネルギー一致条件・`f32/f64` 境界・Native↔WASM 契約）
- **Sizzle 実装**: [sizzle.py](../src/cymbal_lab/sizzle.py)（Rivet / Chain 対応、Noise Sizzle + Stochastic Sizzle ハイブリッド、受動減衰＋局所速度連動＋自己持続振動防止、Stick / Brush / Mallet 直交対応）
- **追加試聴 WAV（`outputs/wav/cy55_supp/`・8 本＋正規化 8 本）**:
  - `S01`（Independent OU Drift のみ Jazz Swing: `Mod=7.1%`, `TailR=0.442`）、`S02`（同 Restrikes: `Mod=12.9%`, `TailR=0.355`）
  - `S03`（Rivet Sizzle 弱: 508 collisions, `SzRatio=13.4%`）、`S04`（Rivet Sizzle 中: 885 collisions, `SzRatio=28.3%`）、`S05`（Chain Sizzle: 2332 collisions, `SzRatio=48.2%`）
  - `S06`（Sizzle Ride × Brush）、`S07`（Sizzle Ride × Soft Felt Mallet）
  - `S08`（Brush Ride Jazz Swing 調整候補: `Mod=4.5%`, `TailR=0.269`, `ScrapeRatio=18.1%`）
- **回帰・検証テスト**: CY1〜CY5.5 全 54 テスト通過（CY1–CY5.5 全 WAV ハッシュ保持・Sizzle OFF ビット一致・無入力無音・自己持続振動なし・Choke 消音・単一スレッド制限）。
