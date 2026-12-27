# Specialty Cymbals Research — Splash, China, Gong & Accent Bell

> 既存の CY1〜CY5.5、`bonsho.py`、`cymbalium`、`functone` には一切変更を加えず、`cymbal-lab` 内の独立モジュールとして追加。

## 1. ライセンス確認済みの参照音源分析（再配布・コミット禁止）

格納先: gitignored の `outputs/reference/permissive_cymbals/`（分析結果JSON: `outputs/metadata/permissive_cymbals_analysis.json`、スクリプト: [analyze_permissive_cymbals.py](../experiments/analyze_permissive_cymbals.py)）

| ファイル | 出典・作者 | ライセンス | 仕様 | SHA-256 | 主な音響特徴 |
|---|---|---|---|---|---|
| `China_cymbal_music.ogg` | Wikimedia Commons / `Krol111` | **CC BY-SA 4.0** | `44.1 kHz` / Stereo / `3.25 s` | `b8422a27...b72af5` | **`800–2000 Hz` が 60–75%**、`2–5 kHz` が 22–35%、`250–800 Hz` はわずか `0.2%`！主要ピーク: `1189, 1331, 1433, 1447, 1564, 1670, 2049, 3117 Hz` |
| `Cymbal_sounds.ogg` | Wikimedia Commons / `pdsounds.org #699` (`aradlaw`) | **Public Domain** | `44.1 kHz` / Mono / `48.8 s` | `8e10577e...2ae8efb` | Sabian 16" ペア。初期重心 `5360 Hz` → 中期 `3198 Hz`。帯域別 $T_{60}$: `200–800 Hz: 7.6 s`, `800–2k: 5.7 s`, `2–5k: 5.3 s`, `5–12k: 2.7 s` |
| `Gong_or_bell_vibrant.ogg` | Wikimedia Commons / `pdsounds.org #200` (`stephan`) | **Public Domain** | `44.1 kHz` / Stereo / `64.0 s` | `64c5c902...dc35cbd6` | **`40–250 Hz` が 69–82%**、`800 Hz` 超は **`0.0%`**。疎な4ピーク: `96.9 Hz (-3.8 dB)`, `193.8 Hz (0 dB)`, `325.7 Hz (-8.5 dB)`, `482.5 Hz (-19.9 dB)`、$T_{60} \approx 20.6\text{ s}$ |

> **Splash について**: 現時点で明示ライセンスかつ単体直接取得可能な Wikimedia 単独ファイルが見つからなかったため（`spatial-intelligence/drumsamples` はライセンス未記載のため**不使用**）、物理的な小径薄板スケーリング（8" / 10"、高域寄り・短減衰）でモデル化。今後の候補としては *Salamander Drumkit*（`CC BY-SA 3.0`、Paiste 8" PST5 Splash / 18" Innovations China / 6" Accent 収録）が有力。

## 2. 物理モデルと試聴WAV一覧（48 kHz / PCM24 / Mono）

実装: [src/cymbal_lab/specialty_cymbals.py](../src/cymbal_lab/specialty_cymbals.py) / 実験: [experiments/run_specialty_cymbals.py](../experiments/run_specialty_cymbals.py)

格納先: `outputs/wav/specialty/`

| File | 内容 | 物理・較正ポイント |
|---|---|---|
| `SP01_splash_8_thin.wav` | 8" Thin Splash（2.5 s） | 高域集中・短減衰（$T_{60}\approx 0.7\text{–}1.5\text{ s}$）・軽快なアタック |
| `SP02_splash_10_dark.wav` | 10" Medium-Thin Splash（3.0 s） | 8"より少し低く温かいスプラッシュ |
| `CH01_china_18_trash.wav` | 18" Trash China（5.0 s） | 反り返りフランジによる `250–800 Hz` の抜け＋`1.1–3.1 kHz` 密集クラスタ＋トラッシュノイズ |
| `CH02_china_18_modal_only.wav` | 18" China（ノイズなし比較、5.0 s） | モーダル共振器バンクのみの音色確認用 |
| `CH03_china_14_mini.wav` | 14" Mini China（3.5 s） | 短く鋭いトラッシュ・アタック |
| `GN01_gong_24_dark.wav` | 24" Dark Meditative Gong（22 s） | PD実測音源の4低次モード較正＋うなり＋ソフトマレット打撃 |
| `AC01_accent_6_bell.wav` | 6" Thick Accent Bell Chime（8.0 s） | 厚肉小ドームのガラス質な高Qチャイム |
| `FX01_specialty_sequence.wav` | 組み合わせ演奏（9.0 s） | 8" Splash → 6" Accent → 14" Mini China → 10" Splash → 18" Trash China |
