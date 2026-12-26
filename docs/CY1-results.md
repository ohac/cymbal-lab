# CY1 Experiment Results & Evaluation (`cymbal-lab` v0.1.0-cy1)

本ドキュメントは、CY1（線形 Modal Synthesis ベースライン構築・検証・分析）の実験結果、数式モデル、物理パラメータと経験的パラメータの整理、ベンチマーク、検証結果、限界、および CY2 以降の提案を記録したものである。

- **実行環境**: Linux x86_64 (`Linux-6.18.67-x86_64`), Python 3.14.10 (`numpy`, `scipy`, `matplotlib`, `pytest` via Nix flake)
- **再現コマンド**: `nix develop path:. --override-input nixpkgs nixpkgs --no-write-lock-file --command python3 experiments/run_cy1.py`
- **メタデータ出力**: `outputs/metadata/cy1_report.json`
- **サンプリングレート**: 48,000 Hz / 24-bit PCM / Mono / Seed = 42

---

## 1. 採用した合成モデルとその数式

### 1.1 状態保持型二次モーダル共振器バンク（Model A / B 共通コア）

各振動モード $k \in \{1, \dots, M\}$ を、外部からの打撃力 $F(t)$ を受け取る減衰二次共振器（調和振動子）として実装した：

$$\ddot{q}_k(t) + 2\sigma_k \dot{q}_k(t) + \omega_{0,k}^2 q_k(t) = g_k \phi_k(r_s, \theta_s) F(t)$$

ここで $\omega_{0,k} = 2\pi f_k$（すべてのモードは $f_k < 0.45 f_s = 21{,}600\text{ Hz}$ に厳密制限）、$\sigma_k = \frac{\ln 1000}{T_{60,k}}$（厳密に不足減衰 $\sigma_k < \omega_{0,k}$）、$\omega_{d,k} = \sqrt{\omega_{0,k}^2 - \sigma_k^2}$ である。

複素状態変数 $z_k(t) = \dot{q}_k(t) + (\sigma_k - j\omega_{d,k}) q_k(t)$ を導入すると 1 階複素 ODE $\dot{z}_k = p_k z_k + u_k(t)$（$p_k = -\sigma_k - j\omega_{d,k}$）に帰着し、零次ホールド（ZOH）により周波数ワープなし・無条件安定（$|a_k| = e^{-\sigma_k \Delta t} < 1$）な離散時間更新を得る：

$$z_k[n+1] = a_k z_k[n] + b_k u_k[n], \qquad a_k = e^{p_k \Delta t}, \quad b_k = \frac{a_k - 1}{p_k}$$

音響出力は放射重み $R_k$ を乗じたモーダル速度 $\dot{q}_k$ の重ね合わせである：

$$y[n] = G_{\text{out}} \sum_{k=1}^M \operatorname{Re}\!\left(\gamma_k z_k[n]\right), \qquad \gamma_k = R_k \left(1 - j\frac{\sigma_k}{\omega_{d,k}}\right) e^{j\theta_{0,k}}$$

打撃接触区間（$F[n] \neq 0$）はサンプル単位で厳密更新し、打撃間の無入力自由減衰区間は同一の複素状態 $z_k$ を保持したまま厳密なブロック行列積（BLAS）で高速計算する。両者が相対誤差 $< 10^{-10}$ で一致することは単体テストで検証済みである。

### 1.2 モード生成の 2 方式比較（Model A vs Model B）

- **Model A（経験的非調和ベースライン `empirical_inharmonic`）**:
  - 物理方程式は解かず、2D 平板の Weyl 則（定数モード密度）を意識した準一様分布 $f_k = f_{\min} + (f_{\max} - f_{\min}) u_k^\gamma$ に決定的ジッターを加えて非調和列を生成。空間応答は疑似指数 $(n_k, s_k)$ による経験的動径プロファイルで近似。
- **Model B（物理導出ベースライン `kirchhoff_plate`）**:
  - 自由端円形 Kirchhoff–Love 薄板 PDE $\nabla^4 w + \frac{\rho h}{D}\ddot{w} = 0$（$D = \frac{E h^3}{12(1-\nu^2)}$）に対し、$r=a$ での曲げモーメント $M_r=0$・Kelvin–Kirchhoff 有効せん断力 $V_r=0$ の特性行列式（`jv` + 指数スケーリング変形ベッセル関数 `ive` でオーバーフロー回避）を `brentq` で数値求解し、全弾性固有値 $\lambda_{n,s}$ および質量正規化固有関数 $\tilde{W}_{n,s}(r/a)\{\cos(n\theta), \sin(n\theta)\}$ を導出：
    $$f_{n,s} = \frac{\lambda_{n,s}^2}{2\pi a^2}\sqrt{\frac{D}{\rho h}}$$
  - 20"（$0.508\text{ m}$）・板厚 $1.10\text{ mm}$・B20 ブロンズ（$E=85.1\text{ GPa}, \rho=8700\text{ kg/m}^3, \nu=0.36$、質量 $1.94\text{ kg}$）の平板では、$21.6\text{ kHz}$ 未満に **2,130 個**の物理弾性モードが存在し、最低弾性モード $(2,0)$ は $13.54\text{ Hz}$、物理コインシデンス周波数は $f_c = 17{,}590\text{ Hz}$ となった。
  - **重要**: 平板仮定であり、実シンバルの曲面（Bell/Bow）および肉厚勾配（Taper）は CY1 には含まない。

### 1.3 打撃モデルと補助ノイズ分離

- **打撃位置**: 半径比 $r_s/a$（Bell = `0.18`, Bow = `0.62`, Edge = `0.96`）および角度 $\theta_s$ を指定可能。各モードの励起係数は $\phi_k(r_s, \theta_s) = \tilde{W}_k(r_s/a)\cdot\{1, \sqrt{2}\cos(n_k\theta_s), \sqrt{2}\sin(n_k\theta_s)\}$。
- **接触時間と力パルス**: Hertz 接触スケーリング（$T_c \propto v^{-1/5}$）を参考にした経験的接触時間 $T_c = T_{c,\text{base}}(2.20 - 1.70 H)(0.50 / v)^{0.22}$ と非対称 $\sin^{1.5}$ 力パルス（力積 $\propto v^{1.35}$）。強打・硬スティックほど $T_c$ が短くなり、音量だけでなく高域励起帯域が広がる。
- **補助ノイズ**: デフォルト `noise_mix = 0.0`（純粋モーダル音のみ）。分離比較用として `noise_mix = 0.05` のスティック接触クリック単体 WAV と加算 WAV を `outputs/wav/experimental/` に別途出力した。

---

## 2. 実装した物理パラメータと経験的パラメータの区分

### 2.1 物理方程式に直接反映されるパラメータ（Model B のみ公開）

| パラメータ | JSON キー | 既定値 | 物理方程式での役割 |
| :--- | :--- | :--- | :--- |
| Diameter | `plate_physical.diameter_m` | `0.508` m (20") | 半径 $a=D/2$ として $f_{n,s} \propto a^{-2}$・質量 $M \propto a^2$ に直接反映 |
| Thickness | `plate_physical.thickness_m` | `0.00110` m (1.1 mm) | $D \propto h^3$, $f_{n,s} \propto h$, $f_c \propto h^{-1}$, 質量 $M \propto h$ に直接反映 |
| Density | `plate_physical.density_kg_m3` | `8700.0` kg/m³ | B20 ブロンズ密度。$f_{n,s} \propto \rho^{-1/2}$, $f_c \propto \rho^{1/2}$ に直接反映 |
| Young's Modulus | `plate_physical.youngs_modulus_pa` | `85.1e9` Pa | B20 ブロンズ弾性率。$D \propto E$, $f_{n,s} \propto E^{1/2}$, $f_c \propto E^{-1/2}$ |
| Poisson's Ratio | `plate_physical.poissons_ratio` | `0.36` | 自由端境界条件 $M_r=0, V_r=0$ の行列式根 $\lambda_{n,s}(\nu)$ および $D$ に直接反映 |
| Air Speed | `plate_physical.air_speed_m_s` | `343.0` m/s | コインシデンス周波数 $f_c = \frac{c_0^2}{2\pi}\sqrt{\rho h / D}$ に直接反映 |

> **未実装物理パラメータの非公開徹底**: Model A（`jazz_ride_empirical.json`）では `plate_physical` を設定不可（バリデーションエラー）とし、未実装の物理パラメータが有効であるかのように見せない構成としている。

### 2.2 経験的・音色調整用パラメータ（明示的に分離）

- **対称性破れ・支持減衰（`plate_empirical`, Model B）**: `asymmetry_split_ratio = 0.0025`（縮退ペア $\cos/\sin$ の微細周波数分裂によるうなり再現）、`mount_center_damping = 0.35`（中心フェルト接触による $r=0$ 変位モードの追加減衰）。
- **周波数依存減衰（`damping`, 共通）**: $\sigma(f) = \left(0.85 + 0.52 (f / 1000)^{0.90}\right) e^{\epsilon_k}$（`mode_decay_variation = 0.22`）。
- **音響放射重み近似（`radiation`, 共通）**: $f_c$ に向かう遷移（`low_freq_floor = 0.04`, `rolloff_exponent = 1.5`）＋非バッフル低域短絡抑制（180 Hz 2 次ハイパス近似）＋高域ロールオフ（`16500 Hz`）。
- **打撃パルス（`strike_defaults`, 共通）**: `stick_hardness = 0.68`, `contact_time_ms_base = 0.18 ms`, `strike_angle_rad = 0.0`, `noise_mix = 0.0`。
- **モード選択・共通ゲイン（`synthesis`, 共通）**: `mode_count`, `mode_selection = "full_band_subsample"`（モード数比較で帯域幅ではなくモード密度の効果を純粋比較するため、最低次 8 モードを保持し残りを全帯域均等間引き）, `output_gain = 3.2`（全比較 WAV で固定）。

---

## 3. 生成した WAV と計測結果（48 kHz / 24-bit PCM / Mono / 固定ゲイン）

全 22 ファイル（＋別途 `outputs/wav/normalized/` に音色比較用 `-1 dBFS` 正規化版 12 ファイル）を生成。**全ファイルで NaN/Inf なし、Clipping なし（Peak ≤ -5.5 dBFS）。**

| ファイル（`outputs/wav/` 以下） | 区分 | Peak [dBFS] | RMS [dBFS] | Attack Centroid [Hz] | Wash Centroid [Hz] |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `single_bow_soft.wav` | 単発 Bow 弱 (`v=0.28`) | -27.0 | -50.3 | 4891 | 3114 |
| `single_bow_medium.wav` | 単発 Bow 中 (`v=0.62`) | -16.5 | -40.4 | 5175 | 3359 |
| `single_bow_hard.wav` | 単発 Bow 強 (`v=0.95`) | -9.9 | -34.7 | 5565 | 3630 |
| `single_bell_medium.wav` | 単発 Bell 中 (`v=0.62`) | -15.2 | -38.3 | 4300 | 3053 |
| `single_edge_medium.wav` | 単発 Edge 中 (`v=0.62`) | -12.8 | -42.0 | 5583 | 2884 |
| `single_bow_long_decay.wav` | 長減衰確認 (10 s) | -13.2 | -40.9 | 5565 | 3630 |
| `modes_0032_bow_medium.wav` | モード数比較 (32) | -15.9 | -35.5 | 4685 | 2748 |
| `modes_0128_bow_medium.wav` | モード数比較 (128) | -17.4 | -39.6 | 4988 | 2601 |
| `modes_0512_bow_medium.wav` | モード数比較 (512) | -13.8 | -37.6 | 5565 | 3630 |
| `modes_2048_bow_medium.wav` | モード数比較 (2048) | -12.5 | -37.5 | 5333 | 3229 |
| `pattern_steady_ride.wav` | 一定間隔ライド (132 BPM) | -15.0 | -32.7 | 4938 | 3074 |
| `pattern_jazz_swing_ride.wav` | ジャズ Swing Ride (138 BPM) | -13.6 | -31.4 | 4924 | 4504 |
| `pattern_accented_ride.wav` | アクセント付 Ride (Bell/Edge) | -5.5 | -28.8 | 5688 | 3240 |
| `pattern_soft_hard_mixed.wav` | 弱打・強打混在パターン | -6.6 | -31.1 | 5969 | 3997 |
| `pattern_lingering_restrikes.wav` | 余韻中の連続再打撃 | -8.9 | -30.0 | 5071 | 3597 |
| `compare_model_a_empirical_bow_medium.wav` | Model A 比較 Bow 中 | -19.3 | -42.5 | 4328 | 2765 |
| `compare_model_a_empirical_bell_medium.wav` | Model A 比較 Bell 中 | -22.0 | -46.6 | 4702 | 3232 |
| `compare_model_a_empirical_edge_medium.wav` | Model A 比較 Edge 中 | -9.0 | -32.5 | 5165 | 3229 |
| `compare_model_a_empirical_jazz_swing.wav` | Model A 比較 Swing Ride | -16.2 | -33.2 | 4263 | 2822 |
| `experimental/compare_stick_noise_only.wav` | 補助ノイズ単独 (`mix=0.05`) | -22.4 | -64.5 | 2036 | — |
| `experimental/compare_bow_medium_with_stick_noise.wav` | Model B + 補助ノイズ | -13.7 | -40.4 | 5216 | 3359 |
| `experimental/exp_empirical_nonlinear_bow_hard.wav` | 経験的非線形近似実験 | -9.9 | -34.7 | 5699 | 3652 |

### 周波数帯域別減衰特性（`single_bow_long_decay.wav`, 10 s）

| 帯域 | Band Peak [dBFS] | 推定 $T_{60}$ [s] |
| :--- | ---: | ---: |
| Low (100–400 Hz) | -47.2 | 10.52 |
| Low-Mid (400–1.2 kHz) | -45.2 | 5.98 |
| Mid (1.2–3.5 kHz) | -30.0 | 3.81 |
| High-Mid (3.5–8 kHz) | -26.4 | 2.85 |
| Air/Shimmer (8–20 kHz) | -38.2 | 1.97 |

---

## 4. モード数ごとの計算時間・メモリ使用量（4.0 s @ 48 kHz）

| Mode Count $M$ | モード固有値生成 [s] | 4 s レンダリング [s] | Real-Time Factor | Python 占有メモリ [MB] | 推定 Rust/WASM f32 状態 [KB] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.383 | 0.007 | 0.0017 | 0.33 | 1.0 |
| 128 | 0.419 | 0.011 | 0.0028 | 1.32 | 4.0 |
| 512 | 0.543 | 0.026 | 0.0065 | 5.30 | 16.0 |
| 2048 | 0.773 | 3.743 | 0.9357 | 21.18 | 64.0 |

- **観察**: 512 モードまでは L2/L3 キャッシュ内に収まり極めて高速（4 秒音声を 26 ms でレンダリング）。2048 モードでは Python の BLAS 自由減衰キャッシュ（16.8 MB）がキャッシュ境界を跨ぐため急増した（1 回目実行時は 0.41 s、2 回目実行時は 3.74 s とキャッシュ/スレッド揺らぎの影響大）。将来の Rust/WASM 実装では BLAS キャッシュ表を持たず `f32` SIMD で直接複素共振器を更新するため、2048 モードでもコア状態メモリはわずか **64 KB** 程度に収まる見込み。

---

## 5. 検証結果（物理・数値・聴感の分離評価）

1. **数値計算上の正しさ（自動テスト 20/20 PASSED）**:
   - NaN / Inf / 発散なし、意図しない Clipping なし。
   - 同一環境・同一設定・同一 Seed でのビット完全一致（`np.array_equal`）。
   - 無入力・velocity=0 で厳密なゼロ出力。
   - 全モード周波数が $0.45 f_s$ 未満、離散極 $|a_k| < 1$（折り返し・不安定なし）。
   - ブロック高速化共振器とサンプル単位厳密 ZOH 共振器の一致（相対誤差 $< 10^{-10}$）。
   - 連続打撃および分割レンダリング（`reset_before=False`）における振動状態保持を確認。
   - 24-bit PCM WAV 書き出し・読み込み往復誤差 $< 10^{-6}$。
2. **物理モデルとしての正しさ**:
   - Model B の自由端円形 Kirchhoff–Love 固有値 $\lambda_{n,s}^2$（$\nu=0.33$）は Leissa (1969) NASA SP-160 Table 2.2 の基準値（$(2,0)=5.253$, $(0,1)=9.084$, $(3,0)=12.23$, $(1,1)=20.52$）と相対誤差 $< 0.5\%$ で一致。
   - ただし「平板・均一厚・無穴・線形」という理想化範囲での正しさであり、実シンバルの曲面・肉厚テーパー・非線形結合はまだ含まない。
3. **聴感上の自然さ（未試聴につき断定しない）**:
   - 本環境では人間によるスピーカー/ヘッドホン試聴を実施していないため、「自然なシンバル音になった」とは断定しない。スペクトル重心推移（Attack ~5.2 kHz → Wash ~3.4 kHz）や帯域別 $T_{60}$、モード密度プロット上は想定通りの挙動だが、最終評価はユーザーによる試聴に委ねる。

---

## 6. 現時点でのモデルの限界と CY2 以降の改善提案

### 限界（CY1 で明確化した点）

1. **曲面とベル形状・肉厚勾配の欠如（Model B の最大要因）**:
   - 平板では最低弾性モード $(2,0)$ が 13.5 Hz と低すぎ、Bell 領域（$r=0.18$）に実シンバル特有の「厚みのあるドーム共振（クリアで高いピン音）」が生まれない。Bell の重心（4300 Hz）が Bow（5175 Hz）より低い点も平板仮定の表れである。
2. **線形性による強打ダイナミクスの頭打ち**:
   - 線形モデルでは接触時間短縮による高域ブーストはあるものの、実シンバルの強打で起きる「打撃後に遅れて膨らむ Wash（低次→高次エネルギーカスケード）」や振幅依存ピッチ変化を物理的に再現できない（CY1 の `nonlinear_proto.py` はあくまで経験的近似）。
3. **打撃モデルの片方向性**:
   - スティック接触力 $F(t)$ を事前定義波形として注入しているため、すでに大きく振動しているシンバルへの再打撃時に「シンバルの現在変位・速度に応じた実効衝突速度変化やチョーク/バウンス」が反映されない。
4. **音響放射モデルの簡略化**:
   - 空間位置・指向性やモード形状 $(n, s)$ ごとの放射効率差（高節径モードほど音響短絡が強い）を周波数のみの近似関数で代表している。
5. **実録音との比較未実施**:
   - 適切なライセンスの実録ライドシンバル WAV を外部取得せず、代わりに `experiments/analyze_wav.py` を用意した段階。

### ロードマップ修正案（CY1 の知見を反映）

- **CY2 の重点化**: いきなり 3D フル FEM に進むのではなく、**軸対称変肉厚シェル（Bell + Bow + Taper + 中心穴）の 1D-radial × Fourier($n\theta$) FEM** による固有値解析を優先する。これにより数秒の事前計算で Bell/Bow/Edge の実形状固有モードが得られ、CY1 の最大弱点（Bell の響きと低域の平板らしさ）を直接解消できる。あわせてモード $(n, s)$ 依存の Rayleigh 積分放射重みも導入する。
- **CY3 の段階設計**: フル FDTD ではなく、CY2 のシェル固有モード基底上での**疎な非線形モーダル結合（Ducceschi–Touzé 型エネルギー保存スキーム）＋双方向 Hertz 接触**を主軸とし、将来の Rust/WASM 移植性を維持する。
- **CY4 の早期並行開始**: ユーザーが保有する実録ジャズライド WAV を `experiments/analyze_wav.py` にかけて帯域 $T_{60}$・スペクトル包絡を CY2 の段階から参照できるようにする。
