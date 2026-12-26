# CY6 Rust / WASM 移植スコープおよび再現性・数値契約書

- **対象フェーズ**: CY6（Rust DSP 実装・最適化）および CY7（Functone WASM Plugin 統合）
- **前提**: CY1〜CY5.5（補足実験含む）の Python 研究成果およびユーザー試聴評価（CY5.5 本編: 良い 23 / 普通 6 / 不自然 2、シンバル演奏系 26 本中 不自然 0、補足 8 本: 良い 8 / 8）に基づく仕様整理。
- **注意**: 本書は移植前の設計契約であり、CY5.5 時点では Rust 実装および Functone 本体変更を行わない。

---

## 1. CY6 移植対象スコープ（ユーザー試聴評価に基づく確定構成）

### コア設計原則
1. **音色 Preset（物理形状・事前計算モードバンク）と計算品質・Exciter・付加処理を完全分離する**。
2. 事前計算（Sanders–Koiter Shell FEM・3D Fresnel 放射・減衰較正・仮想ハンマリング・必要時の非線形係数）はオフライン（Python 等）で行い、シリアライズされた `CompiledCymbalArtifact` を Rust/WASM へ埋め込む（実行時ファイル I/O 不要）。

### 移植コンポーネント一覧

| カテゴリ | コンポーネント | CY6 での位置付け | 根拠（ユーザー評価・計算量） |
| :--- | :--- | :--- | :--- |
| **基本共振器** | 線形 ZOH 二次モーダル共振器バンク（$M=32\sim 512$） | **必須・標準コア** | $O(M)$、L1 キャッシュ常駐（~24 KB）、CY1 32/128 金属音色も共通維持 |
| **Ride Tier** | `Light`（一方向パルス）/ `Minimal-Hertz`（ハンマリング無）/ `Standard`（双方向 Hertz＋仮想ハンマリング） | **全 3 Tier 維持** | CY5.5 で `R06` Minimal-Hertz＋確率、`R07` Light＋確率、`R02–R04` Standard＋確率すべて「良い」 |
| **確率的 DSP 層** | 独立 OU モードドリフト・直交 Givens 拡散・高域ゲートシマー・打撃微小変動・帯域制限ノイズ励振 | **実用標準機能候補（ON/OFF・強度可変）** | Ride（7/8 良い）および 16"/18" Crash（3/3 良い）で最も高い音質対計算量比 |
| **非線形 SAV** | SVD 圧縮保存系非線形モーダル結合（`Full` Tier） | **オプション保持（削除しない）** | 強打時の物理基準および将来の特殊用途として保持（既定 Crash は Linear＋Stochastic を主力候補） |
| **Hi-Hat** | 14" Dual-Shell（$2\times 256$）＋6 点片側 Hertz 縁接触＋開閉＋Choke＋**改良 Pedal Chick** | **新規 Preset の標準候補**（旧互換 `character=0.0` も保持） | CY5.5 `H02`/`H03`/`H04`/`H05` すべて「良い」、Rust/SIMD で 50–100 倍高速化見込み |
| **共通 Exciter** | Stick（Hertz / Pulse）・**Mallet（Hertz＋面積平均 / Smooth Pulse 両保持）**・**Brush（Tap/Slap/Sweep/Scrape/Swirl, クリックレス補間）**・**外部オーディオ励振** | **共通 Exciter 体系として統合** | Mallet 4/4 良い、Brush Sweep/Hi-Hat 良い、外部励振 E01/E03 良い。E02/E05 のシンセ的音色も **Resonator Effect として排除せず保持** |
| **付加機能** | **Sizzle Cymbal（Rivet / Chain — Noise & Stochastic ハイブリッド）** | **楽器・Exciter 独立の付加処理** | 受動減衰＋局所速度連動の軽量設計、Stick / Brush / Mallet すべてに直交適用可能 |
| **既存互換 Preset** | CY1 32/128 Modes、CY3 Classic Ride、CY4 Natural/Dark/Defined、CY5 Bright、16"/18" Crash、14" Hi-Hat | **全保持** | 過去評価が良好な音色資産を維持 |

---

## 2. PRNG・Seed 展開・ブロック長非依存の乱数更新規則

### 2.1 アルゴリズム仕様（整数演算のみで完全定義）

1. **イベント・離散キー用（ステートレス）: SplitMix64**
   - 状態幅: `u64`（すべて `wrapping_add` / `wrapping_mul` の明示 64-bit 剰余算）
   - 鍵混合:
     ```rust
     let key: u64 = (seed as u64 & 0xFFFF_FFFF)
         .wrapping_mul(0x9E37_79B1)
         .wrapping_add((event_index as u64).wrapping_mul(0x85EB_CA77))
         .wrapping_add((param_tag as u64).wrapping_mul(0xC2B2_AE3D));
     let s = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
     let mut z = s;
     z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
     z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
     z = z ^ (z >> 31);
     ```
   - 浮動小数点変換:
     - `f64` 一様乱数 $[0, 1)$: `((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))`
     - `f32` 一様乱数 $[0, 1)$: `((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))`
   - 特徴: イベント番号 `event_index` とパラメータ識別子 `param_tag` から直接生成するため、**ブロック分割・キャッシュ・スキップの有無に一切依存しない**。

2. **連続ストリーム用（ノイズ・OU 過程・Givens 拡散）: Xoshiro256++（または PCG32）**
   - Seed 展開: 独立した 3 系統（`instrument_seed`, `performance_seed`, `noise_seed`、および `chick_seed` / `brush_seed` / `sizzle_seed`）をそれぞれ固定ドメインタグ付きで SplitMix64 に 4 回通して 256-bit 初期状態へ展開する。
   - ガウス乱数変換: Box–Muller 法（2 出力ペア `z0, z1` を固定順で消費、対数下限 `u1.max(1e-30)` 固定）または固定 Ziggurat テーブル。

### 2.2 ブロックサイズ非依存の乱数消費契約
- DAW / ホストのオーディオバッファ長（例: 64, 128, 256, 512, 1024 sample や端数フレーム）によって乱数消費順序が変わることを禁止する。
- **固定内部制御量子（Control Quantum）**:
  - モーダル確率層・Sizzle: 固定 **`Q_ctrl = 48` sample**（48 kHz で厳密 1.0 ms）ごとに制御ステップ `b_idx = 0, 1, 2, ...` を進行。
  - Brush 連続移動補間: 固定 **`Q_brush = 64` sample**（1.333 ms）。
  - 連続ノイズ生成: サンプルインデックス `n = 0, 1, 2, ...` に対して 1 sample ずつ厳密に決定論進行。
- これにより、1 秒を `1 × 48000` でレンダリングしても `375 × 128` で分割レンダリングしても **同一環境内でビット完全一致** する。

---

## 3. OU 過程・Givens 回転のエネルギー保存条件（厳密導出）

### 3.1 Ornstein–Uhlenbeck（OU）過程の更新規則
- 制御周期 $\Delta t_{\text{ctrl}} = Q_{\text{ctrl}} / f_s$（既定 $1.0\text{ ms}$）ごとに各モード $k = 0 \dots M-1$ の無次元状態 $u_{f,k}, u_{d,k} \in \mathbb{R}$（初期値 $0$）を更新：
  $$\alpha = e^{-\Delta t_{\text{ctrl}} / \tau_{\text{drift}}}, \quad \sigma_{\text{ou}} = \sqrt{1 - \alpha^2}$$
  $$u_k[b+1] = \alpha \, u_k[b] + \sigma_{\text{ou}} \, \xi_k[b], \quad \xi_k[b] \sim \mathcal{N}(0, 1)$$
- 共有成分と独立成分の混合: $v_k = s_{\text{shared}} u_{\text{shared}} + (1 - s_{\text{shared}}) u_k$。CY5.5 の知見より、周期的余韻の低減には **`s_shared = 0.0`（完全独立）** を標準とする。
- 周波数・減衰のクランプ上限: $|\Delta \omega_k / \omega_k| \le 0.004$、$|\Delta \sigma_k / \sigma_k| \le 0.25$。複素状態 $z_k$ 自体はリセットせず極係数 $(a_k, b_k)$ のみ滑らかに更新する（状態保持・クリックレス）。

### 3.2 Givens 回転のノルム保存と物理モードエネルギー保存の一致条件

ZOH モーダル共振器の複素状態変数は、質量正規化モーダル座標 $q_k$（$\mathbf{\Phi}^T \mathbf{M} \mathbf{\Phi} = \mathbf{I}$）に対して
$$z_k = \dot{q}_k + (\sigma_k - i \omega_{d,k}) q_k, \qquad \omega_{d,k} = \sqrt{\omega_{0,k}^2 - \sigma_k^2}$$
と定義される。このとき状態ノルム二乗 $|z_k|^2$ を展開すると：
$$|z_k|^2 = (\dot{q}_k + \sigma_k q_k)^2 + \omega_{d,k}^2 q_k^2 = \dot{q}_k^2 + (\sigma_k^2 + \omega_{d,k}^2) q_k^2 + 2\sigma_k q_k \dot{q}_k = 2 E_k + 2\sigma_k q_k \dot{q}_k$$
ここで $E_k = \frac{1}{2}\dot{q}_k^2 + \frac{1}{2}\omega_{0,k}^2 q_k^2$ はモード $k$ の**物理的力学的エネルギー（運動エネルギー＋弾性ひずみエネルギー）**である。

**したがって、2 モード対 $(a, b)$ への直交 2D Givens 回転 $R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{pmatrix}$ による状態ノルム保存 $|z_a'|^2 + |z_b'|^2 \equiv |z_a|^2 + |z_b|^2$ が物理的モードエネルギー保存 $E_a' + E_b' = E_a + E_b$ と一致する条件は以下の通り**：

1. **必須前提（質量正規化）**: モード基底が質量正規化（$\mathbf{\Phi}^T \mathbf{M} \mathbf{\Phi} = \mathbf{I}$、全モードのモーダル質量 $m_k \equiv 1$）されていること。もし任意の経験的振幅スケーリングが出力ではなく状態 $z_k$ に混入していると、$|z_a|^2 + |z_b|^2$ 保存は物理エネルギー保存にならない。CY2–CY5.5 の FEM モードは質量正規化済みであり、放射重みは出力合成側 $\gamma_k$ に分離されているため前提を満たす。
2. **無減衰極限（$\sigma_a = \sigma_b = 0$）**: 交差項 $2\sigma_k q_k \dot{q}_k \equiv 0$ となり、$|z_k|^2 \equiv 2 E_k$ が恒等的に成立するため、**Givens 回転は物理エネルギーを厳密に保存する**。
3. **弱減衰シンバルモード（$\sigma_k \ll \omega_{0,k}$, $Q_k = \omega_{0,k}/(2\sigma_k) \sim 500\text{–}5000$）**: 交差項の相対大きさは $O(1/Q_k) \lesssim 0.1\%$ であり、$|z_k|^2 = 2 E_k (1 + O(10^{-3}))$ の範囲で物理エネルギー保存と一致する（隣接モード対 $\omega_a \approx \omega_b$ のため振動数差による非物理的な運動/ひずみ比の偏りも最小）。
4. **強減衰モード（Choke 中・Closed Hi-Hat 等）の厳密化オプション**: 減衰が大きく $Q_k$ が低い状態でも厳密に $E_a' + E_b' \equiv E_a + E_b$ を保つ必要がある場合は、エネルギー正準座標 $u_k = \dot{q}_k + i \omega_{0,k} q_k$（$|u_k|^2 \equiv 2 E_k$ 恒等）へ一時変換して Givens 回転するか、Choke / 閉鎖中は Givens 回転角度 $\theta \to 0$ へ減衰させる（CY5.5 では Choke 後に急速減衰・Open Hi-Hat のみ $g > 5\text{ mm}$ で適用しており、低 $Q$ 域での誤差を回避済み）。

---

## 4. 外部励振・Hi-Hat・Sizzle のランタイム状態管理

| サブシステム | 保持すべきランタイム状態（1 インスタンスあたり） | 状態更新・境界契約 |
| :--- | :--- | :--- |
| **外部オーディオ励振** | 共有モーダル状態 `z[M]`、チャネル別 1 次 DC 除去 SOS 状態（各 2 float）、オプション帯域制限 SOS 状態、空間結合ベクトル `drv_j[M]`（励振点変更時のみ再計算） | 外部入力は一方向一般化外力として内蔵打撃と同一 `z` へ加算。入力ゼロ時は厳密 0.0、入力停止後は自然な自由減衰。 |
| **Hi-Hat（Dual-Shell）** | Top/Bottom 複素状態 `z_top[256], z_bot[256]`、内部 2x オーバーサンプル用ポリフェーズ状態、スティック接触状態 `(x_s, v_s, active)`、6 点縁接触フラグ `rim_in_contact[6]`、ペダル開度履歴 `(g_prev, chick_cooldown)`、Choke 状態 `(choke_active, choke_mult)`、Pedal Chick 進行エンベロープ状態 | 片側接触力 $F \ge 0$ 厳守（引張禁止）、`pedal_chick_character = 0.0` で CY5 互換動作、`choke` 時は Top/Bottom・直接 Chick・Open Shimmer すべて指数減衰。 |
| **Sizzle（Rivet / Chain）** | 接触点別局所速度包絡 `loc_env[K]`（$K \le 20$）、受動減衰係数 `damp_mult`、進行中マイクロ衝突バースト減衰バッファ（リングバッファ長 $\approx 1024$ sample）、バンドパス SOS 状態（2 系統） | 静止時および Choke 時は厳密 0.0。再励振力上界 $\ll$ 受動減衰損失を不変条件とし、自己持続振動を禁止。 |

---

## 5. `f32` / `f64` 使い分けと数値許容誤差・クロスプラットフォーム契約

### 5.1 `f32` と `f64` の使い分け（CY6 Rust 実装指針）
- **`f64` を必須とする処理**:
  1. 事前計算テーブルからの極計算 $a_k = e^{(-\sigma_k - i\omega_{d,k})\Delta t}$ および $b_k = (a_k - 1)/p_k$（特に低域長減衰モード $T_{60} \approx 12\text{ s}$ では $1 - |a_k| \approx 1.2\times 10^{-5}$ のため `f32` 直接計算だと減衰率に ~1% の量子化誤差が出る）。
  2. 双方向 Hertz 接触のサブステップ変位積分（`x_s, v_s` は $\sim 10^{-5}\text{ m}$ オーダーで $K_H \alpha^{3/2}$ の感度が大きいため `f64` 維持、コストは無視小）。
  3. オプションの非線形 SAV 積分器（補助変数 $r$ のエネルギー保存 $10^{-14}$ 維持のため `f64` 維持）。
- **`f32`（SIMD `f32x4` / `f32x8`）を標準とする処理**:
  1. 48 kHz モーダル更新の内側ループ（`z_re[M], z_im[M]` の SoA 配列更新と出力内積）。ただし極半径 $|a_k|$ は `f64` で算出後に丸め、10 秒減衰テストで減衰時間誤差 $< 0.5\%$ を検証する（必要に応じて低域 32 モードのみ `f64` レーンに分離可能）。
  2. 帯域制限ノイズ、直接シマー、Brush 擦過、Sizzle バースト合成。

### 5.2 Python リファレンス ↔ Rust 間の数値許容誤差契約
Python（`f64` NumPy/SciPy）と Rust（`f32` SIMD + `f64` 極/接触）の検証では、言語・精度差を踏まえ以下の定量契約を採用する：

| 検証項目 | 許容誤差（Python `f64` vs Rust） | 備考 |
| :--- | :---: | :--- |
| 線形 ZOH 単発打撃（同一 `f64` パス） | 相対 L2 誤差 $< 10^{-10}$ | リファレンス実装の一致確認 |
| 線形 ZOH 単発打撃（Rust `f32` SIMD パス） | 相対 RMS 誤差 $< 10^{-4}$（$-80\text{ dB}$）、Peak 差 $< 0.02\text{ dB}$ | 10 秒長減衰の帯域 $T_{60}$ 差 $< 1\%$ |
| 双方向 Hertz 接触（力積・最大接触力・接触時間） | 相対誤差 $< 10^{-4}$ | `f64` 接触積分維持 |
| 確率的 DSP（同一 Seed・同一 PRNG） | 帯域スペクトル差 $< 0.5\text{ dB}$、RMS 差 $< 0.2\text{ dB}$ | 乱数系列一致前提（確率過程は非カオスだがフィルタ丸め差あり） |
| 無入力無音 / NaN・Inf / クリップ | **厳密 0.0 / 0 件** | 絶対不変条件 |

### 5.3 Native ↔ WASM 間の再現性契約（重要な注意点）
**同一の PRNG（SplitMix64 + Xoshiro256++）を使用しても、浮動小数点 DSP 全体の Native（x86_64/aarch64）と WASM（`wasm32-unknown-unknown`）間のビット完全一致は自動的には保証されない。**

主な非一致要因：
1. **FMA（Fused Multiply-Add）縮約**: x86 AVX2+FMA や aarch64 は `a*b + c` を単一丸めで実行し得るが、標準 WASM は個別丸めを行う。
2. **超越関数 `sin`/`cos`/`exp`/`pow` の `libm` 差異**: OS 標準の `libm` と Rust/WASM 側の `libm` で 1–2 ULP の差が生じ、数万サンプルの位相回転で蓄積する。
3. **SIMD 水平加算（reduction）の結合順序**: `f32x8` と `f32x4` で加算順序が異なり丸めが変わる。

**CY6 / CY7 の再現性契約（2 段階）**:
- **Tier 1（同一ターゲット内ビット完全一致 — 必須）**: 同一バイナリ（例: WASM ブラウザ／CLI 内）では、同一 Seed・同一入力・任意バッファ長に対して **100% ビット完全一致**（固定制御量子＋非決定命令・FMA 縮約無効化＋決定論的 `libm` クレート使用）。
- **Tier 2（Native ↔ WASM クロスプラットフォーム一致 — 数値契約）**: 同一の純 Rust `libm` 実装と非 FMA 演算を用いつつ、SIMD 幅の違いによる丸め差を含め **波形 SNR $> 100\text{ dB}$（`f64` パス） / $> 75\text{ dB}$（`f32` SIMD パス）、かつ知覚・スペクトル統計差 $< 0.05\text{ dB}$** をクロスプラットフォーム合格基準とする。完全ビット一致が必須な用途（Functone 黄金テスト等）では `wasm32` ビルド自体またはスカラー非 FMA 基準パスを固定リファレンスとする。
