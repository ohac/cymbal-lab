# cymbal-lab

物理モデリングによる自然なシンバル音源合成（第一対象: ジャズ・ライドシンバル）の研究・実験プロジェクト。
最終的にはオフライン DAW [Functone](https://github.com/ohac/functone) の WASM Plugin 化を見据えつつ、独立した Python 実験基盤として音響品質・物理的妥当性・再現性を最優先しています。

## 標準の負荷制限ポリシー（CY2 以降すべての実験に適用）

CPU 全コア並列負荷を避けるため、`cymbal-lab` は以下を既定の実行ポリシーとしています：

- `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` / `NUMEXPR_NUM_THREADS=1` / `BLIS_NUM_THREADS=1`
- `flake.nix` / `shell.nix` / `cymbal_lab/__init__.py` / `scripts/run_limited.sh`（`nice -n 15` 付）で NumPy・SciPy の import より前に強制適用
- 重い実験プロセスは並列起動せず単一プロセスで逐次実行し、FEM 計算結果は `outputs/cache/shell_fem/` へ原子的にディスクキャッシュ

## ディレクトリ構成

```text
cymbal-lab/
  flake.nix                 # NixOS 再現環境（単一スレッド環境変数 + threadpoolctl 含む）
  shell.nix                 # nix-shell 互換環境
  scripts/
    run_limited.sh          # 標準の単一スレッド + nice -n 15 実行ランチャー
  docs/
    research.md             # 技術調査・手法比較・確認済み参考文献（CY1〜CY3）
    CY1-results.md          # CY1 実験結果・数式・ベンチマーク
    CY1-listening-notes.md  # CY1 ユーザー主観試聴記録
    CY2-results.md          # CY2 調査・Shell FEM・空間放射・負荷制限結果
    CY2-listening-notes.md  # CY2 ユーザー主観試聴記録
    CY3-results.md          # CY3 保存系非線形モーダル・双方向接触・非対称摂動結果
    CY3-listening-notes.md  # CY3 ユーザー主観試聴記録（追加試聴含む）
    CY4-results.md          # CY4 実録音分析・3D Fresnel 較正・SAV 数値監査・エンジン比較
    CY4-listening-notes.md  # CY4 ユーザー主観試聴記録
    CY5-results.md          # CY5 共通パラメトリックエンジン・Ride/Crash/Hi-Hat 実験結果
    CY5-listening-notes.md  # CY5 ユーザー主観試聴記録
    CY5.5-results.md        # CY5.5 外部励振・確率的ダイナミクス・Pedal Chick 改善・Brush/Mallet・補足実験結果
    CY5.5-listening-notes.md # CY5.5 ユーザー主観試聴記録（良い24/普通5/不自然2）
    CY6-rust-contract.md    # CY6 Rust/WASM 移植スコープ・PRNG/OU/Givens/精度・再現性契約書
  src/cymbal_lab/
    runtime.py              # BLAS/OMP 単一スレッド強制・threadpoolctl/proc 検査
    cache.py                # 原子的ディスクキャッシュ・破損検出・JSONL 進捗ログ
    config.py               # 物理/経験パラメータ分離済み設定 Schema（JSON I/O）
    modes.py                # CY1 Model A (経験的) & Model B (Kirchhoff-Love 平板)
    shell_fem.py            # CY2 軸対称 1D-radial x Fourier(n*theta) Sanders-Koiter Shell FEM
    radiation.py            # CY2 モード形状依存 Rayleigh 積分 + 非バッフル双極子補正
    cy2_modes.py            # CY2 モード選択 A/B/C/D・減衰バリエーション・Shell->ModalBank 接続
    nonlinear_modal.py      # CY3/CY4/CY5 物理導出 von Karman + 曲面 Shell 疎非線形結合・SAV 積分器
    bidirectional_strike.py # CY3/CY4/CY5 片側 Hertz + ヒステリシス双方向スティック接触
    asymmetry.py            # CY3/CY4/CY5 仮想ハンマリング 2D 肉厚/残留応力摂動
    reference_analysis.py   # CY4/CY5 実録音 1/3 オクターブ T20/T30/T60・ESPRIT・アーカイブ直接読込
    cy4_audit.py            # CY4 SAV 数値監査（厳密減衰プリワーピング・修正 vs 物理エネルギー・Rank）
    cy4_calibration.py      # CY4 3D Fresnel 近接放射・減衰較正
    engine.py               # CY5 共通パラメトリックエンジン・Preset 管理・Rust 向けシリアライズ
    hihat.py                # CY5/CY5.5 14" 上下 2 枚連成 Dual-Shell Hi-Hat（改善 Pedal Chick 付）
    external_excitation.py  # CY5.5 汎用外部オーディオ励振（Modal Resonator / サイドチェイン）
    stochastic.py           # CY5.5 確率的ダイナミクス A〜E（ノイズ励振・OU ドリフト・Givens 拡散・シマー）
    exciters.py             # CY5.5 共通 Exciter 体系（Stick / Mallet / Brush on Ride/Crash/Hi-Hat）
    sizzle.py               # CY5.5 Sizzle Cymbal 付加機能（Rivet / Chain — Noise & Stochastic ハイブリッド）
    strike.py               # 打撃位置 (r, theta)・接触時間・力パルス・分離ノイズ
    resonator.py            # 状態保持型二次モーダル共振器バンク
    synth.py                # 合成エンジン・原子的 24-bit PCM WAV I/O
    analysis.py             # 波形・FFT・多視点スペクトログラム・帯域減衰・外部 WAV 分析
    nonlinear_proto.py      # [分離実験] CY1 経験的非線形近似プロトタイプ
  presets/
    jazz_ride_plate.json               # CY1 Model B（保持）
    jazz_ride_empirical.json           # CY1 Model A（保持）
    cy2_shell_flat_plate.json          # CY2 FEM 平板
    cy2_shell_curved.json              # CY2 FEM 曲面 Shell
    cy2_shell_bell.json                # CY2 FEM Bell + Bow Shell
    cy2_shell_variable_thickness.json  # CY2 FEM 変肉厚 Bell + Bow Shell
    cy3_shell_nonlinear_combined.json  # CY3 非線形＋双方向接触＋仮想ハンマリング結合プリセット
    cy4_natural_ride.json              # CY4 Natural Ride（実録音較正・純物理）
    cy4_dark_jazz_ride.json            # CY4 Dark Jazz Ride（柔らかめ・控えめ Bell・暗め Wash）
    cy4_defined_ride.json              # CY4 Defined Ride（明瞭なスティック粒立ち）
  experiments/
    run_cy1.py                # CY1 再現スクリプト
    investigate_cy1.py        # CY1 512 vs 2048・Bow 余韻の定量調査スクリプト
    run_cy2.py                # CY2 段階実行・中断再開対応実験スクリプト
    run_cy3.py                # CY3 段階実行・中断再開対応実験スクリプト
    analyze_references_cy4.py # CY4 実録音分析（分析専用・アーカイブ直接読込）
    calibrate_cy4.py          # CY4 段階的物理較正・Bell/Bow/Edge 原因分解スクリプト
    run_cy4.py                # CY4 試聴 WAV・プロット再現スクリプト
    run_cy5.py                # CY5 Ride / Crash / Hi-Hat / 組み合わせ演奏再現スクリプト
    run_cy55.py               # CY5.5 外部励振・確率的処理・Pedal Chick・Brush/Mallet 実験スクリプト
    run_cy55_supplement.py    # CY5.5 最終補足実験スクリプト（独立 OU ドリフト・Sizzle・Brush Ride 調整）
    analyze_wav.py            # ユーザー提供の実録シンバル WAV / アーカイブ分析 CLI
  tests/
    test_cy1.py             # CY1 検証テスト（20 cases）
    test_cy2.py             # CY2 検証・CY1 ハッシュ回帰・負荷制限・キャッシュテスト（10 cases）
    test_cy3.py             # CY3 エネルギー保存・双方向接触・非対称摂動・CY2 回帰テスト（6 cases）
    test_cy4.py             # CY4 厳密減衰プリワーピング・Fresnel・エンジン・CY3 回帰テスト（4 cases）
    test_cy5.py             # CY5 共通エンジン・シリアライズ・Crash・Hi-Hat・CY4 回帰テスト（5 cases）
    test_cy55.py            # CY5.5 外部励振・確率的処理・Pedal Chick・Mallet/Brush・Sizzle・ハッシュ回帰テスト（9 cases）
  outputs/
    wav/                    # CY1, wav/cy2/, wav/cy3/（すべて保持）および wav/cy4/
    plots/                  # CY1, plots/cy2/, plots/cy3/, plots/cy4/
    cache/                  # FEM 固有モード・非線形結合テンソル・チェックポイントキャッシュ
    metadata/               # ハッシュ・診断・実験レポート・進捗ログ
```

## 実行方法（NixOS / Linux）

### 1. 全検証テストの実行（単一スレッド・低優先度）

```bash
cd cymbal-lab
./scripts/run_limited.sh pytest -v
```

### 2. CY2 / CY3 実験の再実行（キャッシュ再利用・中断再開対応）

```bash
cd cymbal-lab
# CY2 実験（段階実行: small -> c01 -> group_c -> group_d / all）
./scripts/run_limited.sh python3 experiments/run_cy2.py --stage all

# CY3 実験（段階実行: verify -> group_ab -> patterns / all）
./scripts/run_limited.sh python3 experiments/run_cy3.py --stage all
```

### 3. 優先試聴 WAV の再生例（CY3）

```bash
cd cymbal-lab
# 強打時の線形 vs 非線形モード結合（固定ゲイン同一）
mpv outputs/wav/cy3/A05_cy2_linear_bow_hard.wav \
    outputs/wav/cy3/A06_cy3_nl_bow_hard.wav

# 独立因子アブレーション（正規化版で音色・余韻比較）
mpv outputs/wav/cy3/normalized/B01_linear_baseline_bow_hard_norm_-1dBFS.wav \
    outputs/wav/cy3/normalized/B02_nonlinear_only_bow_hard_norm_-1dBFS.wav \
    outputs/wav/cy3/normalized/B03_bidirectional_only_bow_hard_norm_-1dBFS.wav \
    outputs/wav/cy3/normalized/B04_asymmetry_only_bow_hard_norm_-1dBFS.wav \
    outputs/wav/cy3/normalized/B05_combined_cy3_bow_hard_norm_-1dBFS.wav

# Jazz Swing 比較（CY2 D01 vs CY3 NL Only vs CY3 Combined, 正規化版）
mpv outputs/wav/cy2/normalized/D01_cy2_shell_jazz_swing_identical_norm_-1dBFS.wav \
    outputs/wav/cy3/normalized/C05_cy3_nl_only_jazz_swing_norm_-1dBFS.wav \
    outputs/wav/cy3/normalized/C01_cy3_combined_jazz_swing_norm_-1dBFS.wav
```

## ドキュメント

- 技術調査と参考文献: [docs/research.md](docs/research.md)
- CY1 実験結果: [docs/CY1-results.md](docs/CY1-results.md) / CY1 試聴記録: [docs/CY1-listening-notes.md](docs/CY1-listening-notes.md)
- CY2 実験結果・数値検証: [docs/CY2-results.md](docs/CY2-results.md) / CY2 試聴記録: [docs/CY2-listening-notes.md](docs/CY2-listening-notes.md)
- CY3 実験結果・エネルギー検証: [docs/CY3-results.md](docs/CY3-results.md) / CY3 試聴記録: [docs/CY3-listening-notes.md](docs/CY3-listening-notes.md)
- CY4 実験結果・実録音較正: [docs/CY4-results.md](docs/CY4-results.md) / CY4 試聴記録: [docs/CY4-listening-notes.md](docs/CY4-listening-notes.md)
- CY5 実験結果・Ride/Crash/Hi-Hat: [docs/CY5-results.md](docs/CY5-results.md) / CY5 試聴記録: [docs/CY5-listening-notes.md](docs/CY5-listening-notes.md)
- CY5.5 実験結果・外部励振・確率的ダイナミクス・Brush/Mallet: [docs/CY5.5-results.md](docs/CY5.5-results.md) / CY5.5 試聴記録: [docs/CY5.5-listening-notes.md](docs/CY5.5-listening-notes.md)
- CY6 Rust/WASM 移植スコープ・数値契約書: [docs/CY6-rust-contract.md](docs/CY6-rust-contract.md)
- ロードマップ: [ROADMAP.md](ROADMAP.md)
