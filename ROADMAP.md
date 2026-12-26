# Cymbal Physical Modeling Roadmap (`cymbal-lab`)

> 最終目標: オフラインDAW [Functone](https://github.com/ohac/functone) のWASM Pluginとして組み込み可能な、物理モデルに基づく高品質シンバル音源（および外部オーディオ入力を持つ Resonator Effect）の確立。
> 現段階（CY1〜CY5.5）ではFunctone本体へ統合せず、音響品質・音楽的自然さ・実験の再現性を最優先する。

## 全体フェーズ（暫定計画）

| Phase | テーマ | 主な目標 | 状態 |
| :--- | :--- | :--- | :--- |
| **CY1** | **Research and Linear Modal Synthesis Baseline** | 技術調査、線形Modal Synthesis基盤（経験的非調和モデルA＋Kirchhoff–Love円形薄板固有振動モデルB）、打撃モデル、48 kHz試聴WAV生成、分析・可視化、検証テスト | **完了** |
| **CY2** | **Physically Derived Plate and Shell Modes** | 曲面を持つ薄肉Shell（Bell + Bow + Tapered Thickness + 中心穴）の軸対称/2D FEMによる固有値解析と事前計算モード生成、音響放射効率（Rayleigh積分 / 非バッフル補正）、モード選択・余韻改善、単一スレッド負荷制限・キャッシュ基盤 | **完了** |
| **CY3** | **Nonlinear Vibration and Strike Modeling** | von Kármán / 曲面Shellの保存系疎非線形モーダル結合（SAV積分＋周波数プリワーピング）、片側Hertz＋ヒステリシス減衰による双方向スティック接触、仮想ハンマリング非対称摂動、独立アブレーションとエネルギー収支検証 | **完了** |
| **CY4** | **Reference Recording Analysis and Parameter Estimation** | 実録ライドシンバル 3 種（DRSKit Paiste F602 / AVL Sabian AAX 20" / AVL Zildjian A 24"）の 1/3 オクターブ減衰・スペクトル・ESPRIT 解析、3D 有限距離 Fresnel 放射・減衰・Hertz 接触・非線形の段階的較正、Light/Minimal-Hertz/Standard/Full 比較、3 音色 Preset、CY3 SAV 数値監査 | **完了** |
| **CY5** | **Ride, Crash and Hi-Hat Models** | 共通パラメトリックエンジン（音色 Spec × 品質 Tier 分離・Rust/WASM 向け事前計算シリアライズ）、CY3/CY4 Ride 連続打撃比較・5 Ride Preset、16"/18" Crash（強非線形検証）、14" 上下 2 枚連成 Hi-Hat（開閉・シズル・Pedal Chick・Choke）、組み合わせ演奏 | **完了** |
| **CY5.5** | **External Excitation and Stochastic Dynamics** | 任意 PCM/WAV による外部オーディオ励振（汎用 Modal Resonator / サイドチェイン用途）、確率的ダイナミクス A〜E（ノイズ励振・打撃変動・独立 OU モードドリフト・保存系 Givens 拡散・高域シマー）、Hi-Hat Pedal Chick 改善、共通 Exciter 体系（Stick / Mallet / Brush）、最終補足実験（独立 OU・Sizzle・Brush Ride） | **正式完了（Python 研究完了）** |
| **CY6a** | **Cymbalium Repository & Rust DSP Foundation** | 独立 Rust リポジトリ `cymbalium` 作成、Workspace / Nix `flake.nix`、モードデータ形式（`CMYM` v1）と変換ツール、`f64` スカラー線形モーダル共振器・基本一方向励振・最小 CLI・Python 参照実装比較・ライセンス／来歴整理 | **完了** |
| **CY6b** | **Hertz Contact, Hammering & Stochastic DSP** | 双方向 Hertz 接触、仮想ハンマリング済みモード、確率的 DSP A〜E、Independent OU Modal Drift、Ride / Crash 主要 Preset | **完了** |
| **CY6c** | **Hi-Hat, Brush/Mallet, Sizzle & External/SAV** | Hi-Hat Dual Shell・改良 Pedal Chick、Brush / Mallet、Rivet / Chain Sizzle、外部オーディオ励振、Full 非線形 SAV オプション | **完了（14 良い / 0 普通 / 0 不自然 / 7 未評価）** |
| **CY6d** | **SIMD Optimization, WASM & Final Verification** | Safe Rust `f64` / ハイブリッド `f32` バックエンド、`wasm32-unknown-unknown` Scalar/SIMD128 実動検証、Nix 検証、数値契約最終検証、CY7 引き継ぎ文書、試聴合格（`D01/D06/D11/D12` 差なし、`D04` 軽微差で問題なし、他7件未評価） | **完了（CY6 全体完了）** |
| **CY7a** | **Functone ABI v1 Cymbalium Plugin** | `cymbalium-functone` Adapter（外部依存0、compile-time資産埋め込み、Q4.28）、実Functone Wasmtime Host 統合検証（`plate-32`/`plate-128` SIMD128 が既定 `10M` Fuel で Project `render`/`stems`/Exact Range 通過、512 mode Ride/Crash が `--fuel 60M` で `SNR 116–121.5 dB`）、CY7b 要件整理 | **完了（試聴待ち）** |
| **CY7b** | **General Physical-Modeling ABI Extensions** | 設定可能 Fuel、楽器単位永続インスタンス・Module 再利用、Sample Offset イベント、連続 Pedal/Choke、Audio Input、Latency/Tail 報告、共有 Asset | 次フェーズ（未着手） |

## CY1からのフィードバックによる修正案

CY1 の実装・分析結果（詳細は `docs/CY1-results.md` 参照）を踏まえ、以下の通りロードマップを具体化・修正することを提案する：

1. **CY2（曲面・変肉厚シェル固有モード）を軸対称 1D-radial × Fourier($n\theta$) FEM に絞って高速着地する**:
   - CY1 の Model B（平板 Kirchhoff–Love）は 20" B20 ブロンズで 2,130 モードを厳密導出できた一方、平板ゆえに最低モード $(2,0)$ が $13.5\text{ Hz}$ と低く、Bell ドーム特有の局在モードが欠如した。
   - フル 3D FEM の前に、軸対称シェル要素（肉厚テーパー＋Bell/Bow 曲率＋中心穴）で周方向波数 $n$ ごとに固有値解析を行えば数秒で物理モード表を生成でき、将来の事前計算埋め込みにも直結する。
   - 同時に、周波数のみの近似放射重みから、$(n, s)$ モード形状に基づく Rayleigh 積分放射効率計算へ拡張する。
2. **CY3（非線形＋双方向接触）はシェル基底上の疎な非線形モーダル法（Ducceschi–Touzé 型）を主軸にする**:
   - CY1 で 512 モードの線形共振器が RTF `0.0065` と極めて軽量であることを確認した。将来の Rust/WASM 移植性を保つため、重い全面 FDTD ではなく「低次〜中次モード間の疎な 2 次/3 次モーダル結合＋双方向 Hertz 接触（ヒステリシス減衰付）」を本命とし、小規模 FDTD は検証リファレンス用途に限定する。
3. **CY4（実録音分析）の計測基盤を CY2 と並行活用する**:
   - CY1 で `experiments/analyze_wav.py` を整備済み。ユーザー提供の実録ジャズライド WAV が入手でき次第、CY2 の減衰・Bell/Bow バランス調整の定量ターゲットとして早期活用する。
4. **CY6（最適化）に向けたメモリ設計メモ**:
   - CY1 のベンチマークで、Python 側の BLAS ブロックキャッシュが 2048 モード時にキャッシュサイズ超過（16.8 MB）で急減速する現象を観測した。Rust/WASM 実装ではキャッシュ表を使わず `f32` SIMD で直接複素 1 極共振器を更新することで、2048 モードでも約 64 KB の省メモリ・高速動作を狙う。

## CY2・CY3 からのフィードバック（CY4 へ向けた更新）

- **CY2（軸対称 Shell FEM・空間放射・負荷制限）**: 変肉厚 Bell+Bow 曲面 Shell（`C04`）＋空間放射・減衰改善で CY1 より音色が前進した一方、Jazz Swing 終盤余韻の繰り返し感と Bell のリアリティ不足が課題として残った。単一スレッド負荷制限（`scripts/run_limited.sh`）＋原子的キャッシュを全フェーズの標準運用として定着させた。
- **CY3（保存系非線形モーダル・双方向 Hertz 接触・仮想ハンマリング非対称）**:
  - SVD 圧縮 SAV 積分器（周波数プリワーピング付）で $10^{-14}$ レベルのエネルギー保存と強打時の高域 Wash 成長を実現。
  - 仮想ハンマリング摂動（物理 $\delta\mathbf{M}, \delta\mathbf{K}$）が単体で最大の余韻ループ感低減（`r_max: 0.465 -> 0.234`）を示した一方、Jazz Swing の弱振幅終盤余韻には依然ビート（`r=0.484`）が残存し、弱振幅余韻は非線形性だけでは解決しないことを確認。
  - 双方向 Hertz 接触の力積（Bow 強打 `0.084 N·s`）が一方向パルス（`0.150 N·s`）より低く、Combined モデルで非線形結合強度が低下した。**CY4 の実録音比較において、帯域 $T_{60}$・Bell/Bow 比・スティック接触力積・非線形強度 $\gamma_{\text{nl}}$ を実データで定量校正する**。

## CY5.5 — External Excitation and Stochastic Dynamics（CY5 完了後・CY6 前に追加）

### 基本方針
- 物理モデルは「自然で音楽的に魅力のある音」を生成するための手段であり、厳密な物理現象の再現そのものを最終目的としない。
- 物理モデルを基礎としつつ、確率的処理・経験的近似・信号処理・ノイズ合成等を積極的に検討する。物理的根拠の有無は明示記録するが、物理的に厳密でないことだけを理由に有効な音響処理を排除しない。
- 既存の単一スレッド制限、キャッシュ、決定論的再現性、回帰テストの方針を維持する。

### 研究対象
1. **外部オーディオ励振（汎用 Modal Resonator / サイドチェイン相当）**:
   - 任意の PCM/WAV 信号による共振器励振（EXC!TE CYMBAL PRO のサイドチェインに相当）
   - 励振位置・入力 Gain の指定、内蔵打撃と外部励振の併用、複数位置への独立励振、連続入力対応
   - 線形・非線形共振器での比較、将来の Functone 向け **オーディオ入力付き Resonator Effect** としての活用検討
2. **確率的な音色改善（周期的余韻・人工的うなり・繰り返し感の解消を重視）**:
   - 打撃後に減衰する帯域制限ノイズによる共振器励振（White / Pink / Band-limited Noise 比較）
   - 複数位置への独立ノイズ励振、振動エネルギーに応じたノイズ励振量制御
   - 打撃位置・速度・角度・接触特性の微小変動
   - モード周波数・減衰率の微小な時間変動、確率的なモード間エネルギー伝達
   - 必要に応じた直接ノイズ成分の混合

### 評価方針
- 既存の純物理モデルを変更せずそのまま利用できる設定を保持し、確率的処理は任意に ON/OFF・強度可変・Seed 決定論的とする。
- 無入力時に意図しない持続音が発生しないこと、ノイズによる不自然な余韻延長や音色劣化がないことを検証する。
- 自己相関等の測定値だけを最適化目標とせず、音楽的な自然さと好みを重視し、**軽量な線形モデル＋確率的処理の組み合わせが Full 非線形モデルの代替になり得るか**を検証する。
- 詳細な実装指示は CY5 のユーザー試聴後に決定する。
