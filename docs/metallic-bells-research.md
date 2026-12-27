# Metallic Bells & Struck Percussion Research

> `cymbal-lab` 内の独立モジュール（[src/cymbal_lab/metallic_bells.py](../src/cymbal_lab/metallic_bells.py)）として追加。既存の CY1〜CY5.5、`bonsho.py`、`specialty_cymbals.py`、`cymbalium`、`functone` は未変更。

## 1. ライセンス確認済みの参照音源（再配布・コミット禁止）

格納先: gitignored の `outputs/reference/permissive_bells/`（分析結果: `outputs/metadata/permissive_bells_analysis.json`）

| ファイル | ライセンス / 作者 | 仕様 | SHA-256 | 主な観測ピーク |
|---|---|---|---|---|
| `Cowbell.ogg` | **Public Domain** (`Freddythehat`) | `44.1 kHz` / Stereo / `10.2 s` | `a888c638...adb12a6` | `625, 637, 666, 682 Hz`（台形箱クラスタ）、`1270, 1738, 2059 Hz` |
| `Agogo.ogg` | **Public Domain** (`Freddythehat`) | `44.1 kHz` / Stereo / `8.2 s` | `bd7ad02d...6b76e5` | Low `1015.9 Hz` + `4176 / 5411 Hz`、High `1424.1 Hz` + `7528 / 8356 Hz` |
| `LatinTriangle.ogg` | **Public Domain** (`Freddythehat`) | `44.1 kHz` / Stereo / `16.2 s` | `2d0876f0...a75f1` | `4751.9, 5212.0, 6542.1, 8515.9 Hz`（高Qスチールバー） |
| `Small_tibetan_singing_bowl.ogg` | **CC BY-SA 4.0** (`Cassa342`) | `44.1 kHz` / Stereo / `54.4 s` | `2be16a0d...d0cb4` | **`352.4, 995.7, 1872.9, 2939.3 Hz`**（比 `1.000 : 2.825 : 5.315 : 8.341`、Rayleigh理論値と約1%一致！） |

> **ボクシングゴング（Boxing Ring Bell）について**: Wikimedia Commons 上で明示ライセンスの単独音源が見つからなかったため、鋼製ドームベルの物理ベース（705 Hz 基音＋非調和金属部分音クラスタ＋スチールハンマー打撃＋ダブレットうなり）として実装しました。

## 2. 試聴WAV一覧（48 kHz / PCM24 / Mono）

格納先: `outputs/wav/metallic_bells/`（スクリプト: [experiments/run_metallic_bells.py](../experiments/run_metallic_bells.py)）

| File | 内容 |
|---|---|
| `BX01_boxing_bell_single.wav` | ボクシングゴング 単発（5.0 s） |
| `BX02_boxing_bell_round_start.wav` | ボクシングゴング 3連打「カン・カン・カン！」（位相連続、6.5 s） |
| `CW01_cowbell_pattern.wav` | ラテン・カウベル パターン（PD較正、2.8 s） |
| `AG01_agogo_pattern.wav` | アゴゴ 2音ベル パターン（PD較正、4.2 s） |
| `TR01_triangle_single_and_hits.wav` | トライアングル 単発＋連打（PD較正、7.0 s） |
| `SB01_singing_bowl_struck.wav` | チベタン・シンギングボウル 打撃（CC BY-SA 4.0較正、18.0 s） |
