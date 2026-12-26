# CY1 ユーザー試聴記録（主観評価ログ）

本ドキュメントは、CY1 の試聴用 WAV に対する**ユーザー本人による聴感評価**をそのまま記録したものである。
客観的な数値指標や一般的な音響評価と混同せず、CY2 以降の設計・検証の出発点として保持する。

- **記録日**: CY1 完了後（CY2 開始時）
- **対象バージョン**: `cymbal-lab` v0.1.0-cy1
- **比較基準として保持する主要 WAV**:
  - Model B / 32, 128, 512, 2048 Modes（32・128 Modes はライド以外の金属系音源としての利用価値があるため削除せず保持）
  - Bell Medium, Edge Medium, Bow Soft, Bow Medium
  - Soft/Hard Mixed Pattern, Jazz Swing Ride Pattern, Accented Ride Pattern

---

## 1. モード数比較（Model B, Bow Medium）

- **32 Modes**: 綺麗な音であり、楽器として使えそうだが、ライドシンバルではない。
- **128 Modes**: 同様に綺麗な音だが、ライドシンバルではない。
- **512 Modes**: ライドシンバルらしく聞こえる。
- **2048 Modes**: 512 Modes とはかなり異なる音になった。ユーザーは **512 Modes の方がライドらしい**と評価した。

## 2. Model A（経験的） vs Model B（物理平板）

- 明らかに物理平板モデルである **Model B の方がよい**。
- 経験的な Model A は不自然さが強い。

## 3. 打撃位置と強弱（Model B, 512 Modes）

- **single_bell_medium**: よい音。
- **single_bow_medium**: 後半のループのように聞こえる余韻が少し不自然で、聴いていて疲れそう。
- **single_edge_medium**: よい音。
- **single_bow_soft**: よい音。
- **pattern_soft_hard_mixed**: かなりリアリティがある。
- **備考**: Medium や Hard がうるさく感じるのは、強弱のない単体の音として聴いていることも原因かもしれない。

## 4. 連続打撃パターン（Model B, 512 Modes）

- **pattern_jazz_swing_ride**: 音があまりよくない。
- **pattern_accented_ride**: バリエーションがあり自然さを感じる。
- **pattern_lingering_restrikes**: 打撃間のつながりはよいが、音自体は不自然。

## 5. 分離実験

- **補助 Stick Noise の有無**: ほとんど違いが分からない。
- **経験的 Nonlinear Prototype の有無**: 違いがよく分からない。

---

## CY2 への直接的な調査・設計課題

1. **512 Modes vs 2048 Modes**: モード数を増やしたことでなぜ音質が「ライドらしさ」から離れたのかを、モード選択方式・振幅補正・周波数/エネルギー分布・近接ビートの観点から定量解明する。
2. **Bow Medium 後半のループ的な余韻・聴き疲れ**: 実装バグ（周期アーティファクト等）の有無を切り分けた上で、残存狭帯域ピーク・自己相関・ビート周期・減衰分布を調査し、減衰モデル・放射モデルの改善で独立に検証する。
3. **形状の物理化（軸対称曲面 Shell）**: 均一平板 → 曲面 Shell → Bell Shell → 変肉厚 Bell Shell を段階的に比較し、Bell/Bow/Edge の物理的特徴と演奏パターンとしての自然さを高める。
4. **音響放射の物理化**: モード形状に依存した音響放射モデル（Rayleigh 積分＋非バッフル短絡考慮）を導入し、CY1 経験重みと同一モード集合上で独立比較する。
