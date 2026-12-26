# CY5.5 ユーザー主観試聴記録

- 記録日: 2026-12-26
- 対象: CY5.5 外部オーディオ励振・確率的ダイナミクス・Hi-Hat Pedal Chick 改善・Brush / Mallet Exciter（全 31 本）
- 注記: 以下はユーザー本人による主観評価の原文記録であり、客観測定値や一般論へ置き換えていない。

---

## Ride

- `R01 CY4 Standard 基準`: 普通。他のRideと比べると相対的に周期的要素が目立つ
- `R02 確率的処理 弱`: 良い
- `R03 確率的処理 中`: 良い
- `R04 確率的処理 強`: 良い
- `R05 Givens拡散のみ`: 良い
- `R06 Minimal-Hertz＋確率`: 良い
- `R07 Light＋確率`: 良い
- `R08 確率処理 Lingering Restrikes`: 良い

## Crash

- `K01 16インチ Linear 基準`: 普通
- `K02 16インチ 確率処理 強打`: 良い
- `K03 16インチ 確率処理 弱打`: 良い
- `K04 18インチ Medium＋確率処理`: 良い

## Hi-Hat

- `H01 Pedal Chick 改善前`: 普通
- `H02 Pedal Chick 改善後`: 良い
- `H03 Open to Closed / Choke`: 良い
- `H04 Open Shimmer`: 良い
- `H05 改善版 Groove`: 良い

## Brush / Mallet

- `X01 Stick 基準`: 普通
- `X02 Soft Felt Mallet Hertz`: 良い
- `X03 Hard Rubber Mallet`: 良い
- `X04 Soft Felt Mallet Pulse`: 良い
- `X05 Brush Ride Jazz Swing`: 普通
- `X06 Brush Sweep / Swirl`: 良い
- `X07 18インチ Crash Mallet Swell`: 良い
- `X08 Hi-Hat Brush Groove`: 良い

## 外部励振

- `E01 Impulse`: 良い
- `E02 Sine Sweep`: 不自然。シンセのよう
- `E03 複数位置ノイズ＋打撃`: 良い
- `E04 外部打撃＋非線形Crash`: 普通
- `E05 持続コード Resonator`: 不自然。シンセのよう

## 組み合わせ

- `M01 Ride + Crash + Hi-Hat 軽量版`: 良い

---

## 集計と研究上の位置付け

- **合計**: **良い 23 / 普通 6 / 不自然 2**（集計訂正済み：Ride 7/1/0, Crash 3/1/0, Hi-Hat 4/1/0, Brush/Mallet 6/2/0, 外部励振 2/1/2, 組み合わせ 1/0/0）
- **シンバル演奏系（26 本）**: 良い 21 / 普通 5 / **不自然 0**。Ride の確率的処理（弱・中・強・Givens のみ・Minimal-Hertz・Light・Restrikes）、16"/18" Crash の線形＋確率的処理、Hi-Hat Pedal Chick 改善（H02・H03・H04・H05）、Mallet（Soft Felt Hertz / Hard Rubber / Smooth Pulse / Crash Swell）、Brush（Sweep/Swirl / Hi-Hat Groove）、組み合わせ軽量版 M01 のいずれも「良い」評価を獲得。
- **外部励振（E02・E05）**: シンセ的な音色は通常のシンバル演奏とは異なる **Resonator Effect** として利用可能であるため、必ずしも修正対象とせず保持する。
- **補足実験の焦点**:
  1. アブレーションで自己相関・包絡変調が最も低下した C1 Independent OU Modal Drift の単独試聴（R03・R05 は自己相関が低下していなくても「良い」評価を得たため、自己相関のみを採否基準としない）。
  2. リベット／チェーン付加の Sizzle Cymbal。
  3. `X05 Brush Ride Jazz Swing` の小規模調整候補 1 本。

---

## CY5.5 最終補足実験（S01〜S08）試聴結果

- 記録日: 2026-12-26
- ユーザー主観評価原文: **「全部いい感じでした」**（8 本すべて良好）
  - `S01 Independent OU Modal Drift のみ Jazz Swing`: 良い
  - `S02 Independent OU Modal Drift のみ Lingering Restrikes`: 良い
  - `S03 Rivet Sizzle Ride 弱`: 良い
  - `S04 Rivet Sizzle Ride 中`: 良い
  - `S05 Chain Sizzle Ride`: 良い
  - `S06 Sizzle Ride Brush 演奏`: 良い
  - `S07 Sizzle Ride Mallet 演奏`: 良い
  - `S08 Brush Ride Jazz Swing 改善候補`: 良い

### 正式完了と CY6 Rust 移植への採用決定
- **CY5.5 および Python 版の主要な音色研究を正式に Complete とする**。
- CY5.5 補足実験の 16 WAV（固定ゲイン 8 本＋正規化 8 本）の SHA-256 を `outputs/metadata/cy55_supp_wav_hashes.json` に固定。
- 以下を正式な Rust（Cymbalium）移植対象に含める：
  - Independent OU Modal Drift
  - 既存の複合確率的 DSP
  - Rivet Sizzle / Chain Sizzle
  - Sizzle と Brush / Mallet の組み合わせ
  - 改良 Brush Ride Jazz Swing
