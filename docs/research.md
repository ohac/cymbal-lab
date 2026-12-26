# Cymbal Physical Modeling Technical Research (CY1)

本ドキュメントは、シンバル（特にジャズ・ライドシンバル）の物理モデリングによる音源合成手法に関する技術調査と、将来の Rust / WASM（Functone Plugin）移植を見据えた比較検討をまとめたものである。

> **引用方針**: 本ドキュメントには実際に確認できた書籍・論文・技術資料のみを記録し、未確認の文献や推測による引用は行わない。

---

## 1. シンバル音響の物理的特徴

シンバルは一般に B20 ブロンズ（Cu–20% Sn 等の青銅合金）で作られた、中心穴・カップ（Bell）・曲面（Bow）・外周に向かって薄くなる肉厚勾配（Taper）およびハンマリング・レイジングによる微細な非対称性・残留応力を持つ薄肉シェル構造である（Fletcher & Rossing, 1998; Ogawa et al., 2019）。

ライドシンバルの音響には以下の特徴がある：

1. **高密度かつ非調和な固有振動モード**: 弦や管と異なり、薄板・シェルの曲げ波は分散性（位相速度 $\propto \sqrt{\omega}$）を持ち、固有振動数は整数倍にならず、高域に向かって多数のモードが密集する（Rossing & Peterson; Fletcher & Rossing, 1998）。
2. **打撃位置依存のスペクトル**: Bell（中心寄り・厚肉・ドーム形状）、Bow（中間・曲面）、Edge（自由端・薄肉）では、各モードの節円・節径分布（モード形状）が大きく異なるため、励起される周波数帯域と減衰構造が顕著に変化する。
3. **非線形性とエネルギーカスケード**: 大振幅打撃時、薄肉シェルの幾何学的非線形性（曲げと面内伸張の連成）により、低次モードから高次モードへのエネルギー移動（Wash / Crash の立ち上がり）、振幅依存の周波数シフト、さらにはカオス的振動が生じる（Chaigne, Touzé & Thomas, 2005; Touzé & Chaigne, 2000）。
4. **周波数依存の減衰と音響放射**: 金属内部損失（熱弾性・結晶粒界散逸）と空気への音響放射損失が周波数に依存する。また曲げ波速度が空気中の音速と一致する**コインシデンス周波数（臨界周波数）**付近で放射効率が急増し、シンバル特有の煌びやかな高域（Shimmer）に寄与する。

---

## 2. 主要な物理モデリング・音響合成手法の調査

### 2.1 Modal Synthesis（モーダル合成）

- **概要**: 連続体（板・シェル）の振動を固有振動モードの重ね合わせ $w(\mathbf{x}, t) = \sum_{k=1}^M \phi_k(\mathbf{x}) q_k(t)$ として表現し、各モードを独立または結合した二次共振器（減衰調和振動子）として時間積分する（Adrien, 1991）。
- **利点**:
  - 空間離散化をオンラインで解く必要がなく、計算量はモード数 $M$ に対して $O(M)$ / sample と予測可能。
  - モード周波数・減衰・モード形状・放射重みを事前計算（解析解またはオフライン FEM）して埋め込めるため、将来の Rust / WASM プラグイン化との親和性が極めて高い。
  - 二次共振器として実装すれば、振動中の再打撃（状態保持）や連続的な外力入力が自然に扱える。
- **限界**:
  - 線形モーダル合成ではモード間が独立であるため、強打時の高域 Wash 増大やピッチグライド、カオス的エネルギー拡散を本質的には再現できない。
  - 解決策として、後述の**非線形モーダル合成（Nonlinear Modal Synthesis）**（Ducceschi & Touzé, 2015）への拡張パスが存在する。

### 2.2 円形薄板の振動モデルと Kirchhoff–Love Plate Theory

- **概要**: 薄板の横変位 $w(r, \theta, t)$ を支配する 4 階偏微分方程式（Kirchhoff–Love 理論）：
  $$\nabla^4 w + \frac{\rho h}{D}\frac{\partial^2 w}{\partial t^2} = 0, \qquad D = \frac{E h^3}{12(1-\nu^2)}$$
  ここで $\rho$ は密度、$h$ は板厚、$E$ はヤング率、$\nu$ はポアソン比、$D$ は曲げ剛性である。
- **自由端円形薄板の解析解**:
  半径 $a$、自由端（$r=a$ で曲げモーメント $M_r = 0$ かつ Kelvin–Kirchhoff 有効せん断力 $V_r = 0$）の円板では、変数分離解は第 1 種ベッセル関数 $J_n$ と変形ベッセル関数 $I_n$ の線形結合で与えられる（Leissa, 1969）：
  $$W_{n,s}(r) = A J_n\!\left(\lambda_{n,s}\frac{r}{a}\right) + C I_n\!\left(\lambda_{n,s}\frac{r}{a}\right)$$
  境界条件の行列式が 0 となる無次元固有値 $\lambda_{n,s}$（$n$: 節径数、$s$: 節円数）から固有振動数が求まる：
  $$f_{n,s} = \frac{\lambda_{n,s}^2}{2\pi a^2}\sqrt{\frac{D}{\rho h}} = \frac{\lambda_{n,s}^2 h}{2\pi a^2}\sqrt{\frac{E}{12 \rho (1-\nu^2)}}$$
  自由端円板では境界条件に $\nu$ が直接入るため、$\lambda_{n,s}$ 自体がポアソン比 $\nu$ に依存する。最低弾性モードは $(n=2, s=0)$ であり、$(n=0, 1)$ の零固有値は剛体並進・回転に対応する。
- **CY1 での位置づけ**: 実シンバルの曲面・肉厚変化・ベル形状は含まないが、**物理パラメータ（直径・板厚・密度・ヤング率・ポアソン比）がそのまま固有振動数と空間モード形状（Bell/Bow/Edge応答）を決定する厳密な物理ベースライン（Model B）**として極めて有用である。

### 2.3 曲面を持つ薄肉 Shell の振動モデル

- **概要**: Love の薄肉シェル理論および浅球殻（shallow spherical shell）モデルでは、曲率の存在により面外曲げ変形と面内伸張（膜応力）が線形段階から連成する（Thomas, Touzé & Chaigne, 2005; Bilbao, 2010）。
- **シンバルへの影響**:
  - 平板に比べて低〜中域の剛性が高まり、軸対称・低次モードの周波数が大きく上昇する。
  - Bell と Bow の接続部（曲率変化＋肉厚変化）により、Bell に局在した高周波モードと Bow/Edge に広がるモードが分離する。
  - 非線形領域では 2 次および 3 次の非線形項（平板では 3 次のみだが、曲面シェルでは対称性の破れにより 2 次非線形項が現れる）が生じ、1:1:2 内部共振や強いモード間エネルギー移動が起きやすくなる（Thomas, Touzé & Chaigne, 2005）。

### 2.4 Finite Difference Time Domain (FDTD)

- **概要**: 時間・空間の偏微分方程式（線形 Kirchhoff 板、あるいは非線形 von Kármán 板・浅球殻）を格子上の差分スキームで直接時間発展させる（Bilbao, 2005; 2008; 2009; 2010）。
- **利点**:
  - 幾何学的非線形性（von Kármán 方程式）やスティックとの局所的非線形衝突（片側 Hertz 接触）を第一原理から直接シミュレートできる。
  - エネルギー保存スキーム（Bilbao, 2008; Bilbao et al., 2015）により、強打時でも数値的発散を抑えた安定計算が可能。
- **課題**:
  - 高周波（20 kHz）まで数値分散を抑えて解像するには非常に細かい 2D 格子と高い時間サンプリングレート（または陰解法）が必要になり、計算量が極めて大きい。
  - 自由端の曲線境界・変肉厚・Bell 形状を直交格子で扱うと階段近似誤差が出やすい（極座標格子や非構造メッシュでの工夫が必要）。
  - 将来の WASM プラグインで直接リアルタイム〜高速オフライン合成するには重すぎるが、**物理リファレンス生成や CY3 の検証用ベンチマーク**として価値が高い。

### 2.5 Finite Element Method (FEM)

- **概要**: シンバルの 3D 曲面・変肉厚・中心穴・残留応力を含む構造をシェル要素等でメッシュ分割し、質量行列 $\mathbf{M}$ と剛性行列 $\mathbf{K}$ を組み立てて一般化固有値問題 $\mathbf{K}\mathbf{u} = \omega^2 \mathbf{M}\mathbf{u}$ を解く（Ogawa et al., 2019）。
- **利点**:
  - 任意の曲面形状（Bell, Bow, Tapered Edge）、穴、ハンマリングによる局所不均一を正確に表現可能。
  - **オフライン事前計算との相性が抜群**: 重い FEM 固有値解析を事前処理として行い、得られた固有振動数・モード形状・モーダル結合テンソルだけを軽量データとして焼き込めば、発音時は Modal Synthesis として高速実行できる。
- **課題**:
  - 時刻歴非線形 FEM の直接実行は計算負荷が非常に高い。CY2 ではまず**軸対称シェル FEM による線形固有値解析**、CY3 では FEM モード基底への射影による**低次元非線形モーダルモデル（Reduced-Order Model）**が有力なルートとなる。

### 2.6 Digital Waveguide Mesh (DWM)

- **概要**: 1D デジタルウェーブガイドを 2D/3D の散乱ジャンクション格子へ拡張した手法（Van Duyne & Smith, 1993; Smith, *Physical Audio Signal Processing*）。シンバルやゴングに対しては、周波数帯域ごとに分割した **Banded Digital Waveguide Mesh**（Serafin, Huang & Smith）も提案されている。
- **評価**:
  - 基本の 2D DWM は非分散性の膜波動方程式（2 階 PDE）に対応しており、分散性の 4 階曲げ波動方程式（板・シェル）を直接表現するには複雑な全通過分散フィルタや多層メッシュが必要となり、FDTD との境界が曖昧になる。
  - 幾何学的非線形性や変肉厚曲面シェルの厳密なパラメータ対応（$E, \rho, \nu, h$）の観点では、FEM + Modal Synthesis あるいは von Kármán FDTD / 非線形モーダル法に比べ物理的解釈性が劣る。

### 2.7 非線形板振動およびモード間エネルギー移動

- **Föppl–von Kármán 方程式**: 大振幅横変位 $w$ と Airy 応力関数 $\Phi$ を連成させた非線形偏微分方程式（Bilbao, 2008; Chaigne et al., 2005; Ducceschi & Touzé, 2015）：
  $$\rho h \frac{\partial^2 w}{\partial t^2} + D \nabla^4 w = L(w, \Phi) + f_{\text{ext}}, \qquad \frac{1}{E h}\nabla^4 \Phi = -\frac{1}{2} L(w, w)$$
  ここで $L(\cdot, \cdot)$ は Monge–Ampère 双線形演算子。浅球殻の場合は曲率項 $\frac{1}{R}\nabla^2 \Phi$ および $\frac{1}{R}\nabla^2 w$ が加わる。
- **モーダル射影（Nonlinear Modal Coupling）**:
  $w$ と $\Phi$ を線形固有モード基底に射影すると、モード座標 $q_k(t)$ は 2 次（シェル）および 3 次（板・シェル）の結合項を持つ連立常微分方程式系となる（Ducceschi & Touzé, 2015）：
  $$\ddot{q}_k + 2\sigma_k \dot{q}_k + \omega_k^2 q_k + \sum_{p,q} \alpha_{kpq} q_p q_q + \sum_{p,q,r} \beta_{kpqr} q_p q_q q_r = f_k(t)$$
  この結合により、以下のシンバル特有の現象が物理的に説明される：
  - **振幅依存の周波数変化**（Duffing 的硬化/軟化）
  - **高次モードへのエネルギー移動（Wave Turbulence / カスケード）** と強打時の Wash 増大
  - **内部共振による周期倍化・カオス的広帯域スペクトル**（Touzé & Chaigne, 2000; Chaigne et al., 2005）

### 2.8 打撃位置・打撃速度・スティック接触モデル

- **物理的接触モデル（Hertz 接触＋ヒステリシス減衰）**:
  スティック先端とシンバル表面の相対押し込み量 $\alpha(t) = x_{\text{stick}}(t) - w(\mathbf{x}_s, t)$ に対し、非線形接触力（Lankarani & Nikravesh, 1990; Sekiguchi & Samejima, 2023）：
  $$F(t) = \begin{cases} K \alpha(t)^{3/2} + \lambda \alpha(t)^{3/2} \dot{\alpha}(t) & (\alpha > 0) \\ 0 & (\alpha \le 0) \end{cases}$$
  スティックが硬い（$K$ が大きい）ほど、また打撃速度 $v_0$ が大きいほど、接触時間 $T_c$ は短くなり（Hertz 理論では $T_c \propto v_0^{-1/5} K^{-2/5}$）、力パルスのスペクトル帯域が高域へ伸びる。さらに振動中のシンバルへの再打撃では、衝突瞬間の表面速度 $\dot{w}(\mathbf{x}_s, t)$ と変位 $w(\mathbf{x}_s, t)$ によって実効的な相対衝突速度や多重バウンスが変化する。
- **CY1 における簡略化**:
  CY1 では、スティックの硬さ（`stick_hardness`）と打撃速度（`strike_velocity`）に応じて接触時間 $T_c$ と力パルスの非対称性・帯域幅が変化する**平滑化接触力パルス波形（raised-cosine / skewed half-sine 系）**を外部入力 $F(t)$ として二次共振器バンクに供給する。双方向 Hertz 衝突は CY3 の課題とする。

### 2.9 周波数依存の減衰

- シンバルの減衰は主に (1) 金属内部の材料減衰（粘弾性・熱弾性・粒界散逸）、(2) 空気中への音響放射減衰、(3) 中心マウント（フェルト・スタンド）での支持損失からなる。
- 一般に高周波モードほど減衰率 $\sigma_k$ が大きく（$T_{60}$ が短い）、低〜中域モードほど長い余韻を持つ。Rayleigh 減衰モデル（質量比例＋剛性比例：$\sigma(\omega) = \alpha_0 + \alpha_1 \omega^2$）や、べき乗則 $\sigma(f) = \sigma_0 + \sigma_1 (f / f_{\text{ref}})^p$（$p \in [1, 2]$）がモーダル合成でよく用いられる。B20 ブロンズの数値解析では $\rho \approx 8700\text{ kg/m}^3$, $E \approx 85.1\text{ GPa}$, $\nu \approx 0.36$ 等の値が報告されている（Ogawa et al., 2019）。

### 2.10 振動から音響放射への変換

- 板の振動速度 $v(\mathbf{x}, t)$ がすべて同じ効率で音圧へ変換されるわけではない。
- 低周波（空気中波長 $\gg$ 節間距離）では隣接する逆位相領域同士が打ち消し合う**音響短絡（acoustic short-circuiting）**により放射効率 $\sigma_{\text{rad}}(f)$ が著しく低い。
- 曲げ波の位相速度 $c_B(\omega) = \sqrt{\omega}\left(\frac{D}{\rho h}\right)^{1/4}$ が空気音速 $c_0 \approx 343\text{ m/s}$ と一致する**コインシデンス周波数**：
  $$f_c = \frac{c_0^2}{2\pi}\sqrt{\frac{\rho h}{D}}$$
  以上では放射効率が急増して 1 に近づく（厚さ $h \approx 1.3\text{ mm}$ の B20 ブロンズ板では $f_c \approx 9\text{--}11\text{ kHz}$ 付近となる）。
- 厳密な放射計算には Rayleigh 積分（無限バッフル近似）や境界要素法（BEM、非バッフル 3D 回折を考慮）が用いられる。CY1 では各モードに明示的な `radiation_weight` を持たせ、コインシデンス周波数に基づく近似的な周波数依存放射重み関数（あるいは経験的プロファイル）を適用する。

---

## 3. 手法比較表（音質・計算量・実装難易度・解釈性・Rust/WASM移植性）

| 手法 | 音質ポテンシャル | 計算量（発音時） | 実装難易度 | パラメータの解釈可能性 | 将来の Rust/WASM 移植性 | 本研究での位置づけ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Modal Synthesis（経験的モード）** | 中（金属的だが平板的・強打変化に限界） | 低〜中 $O(M)$ | 低 | 低〜中（音色調整寄り） | **極めて高い**（軽量・決定的・SIMD可） | **CY1 Model A**（比較用ベースライン） |
| **Linear Modal Synthesis（Kirchhoff–Love 平板解）** | 中（物理的空間応答あり、ただし曲面欠如） | 低〜中 $O(M)$ | 中（Bessel 固有値探索） | **高い**（$D, h, \rho, E, \nu$ が直接反映） | **極めて高い**（事前計算または起動時計算） | **CY1 Model B**（物理ベースライン） |
| **Precomputed FEM + Linear Modal** | 中〜高（Bell/Bow/Taper の実形状を反映） | 低〜中 $O(M)$ | 中〜高（シェル FEM 構築） | **極めて高い**（実形状・材質を直接反映） | **極めて高い**（モード表をバイナリ埋込） | **CY2 の主力候補** |
| **Nonlinear Modal Synthesis（FEM/板基底 + 結合項）** | **極めて高い**（Wash増大・ピッチ変化・再打撃） | 中〜高 $O(M + N_{\text{coup}})$ | 高（結合係数・安定スキーム） | **高い**（von Kármán / シェル非線形） | **高い**（疎結合・低次元化すれば実用的） | **CY3 の最有力候補** |
| **FDTD（von Kármán 板/浅球殻）** | **極めて高い**（第一原理・衝撃波/非線形） | **極めて高い** $O(N_x N_y N_t)$ | 高（境界条件・安定性・分散） | **極めて高い** | 低い（WASM での実行時間・メモリ大） | 検証用リファレンス / 比較実験候補 |
| **Time-Domain Nonlinear FEM (+ BEM)** | **最高**（任意形状＋非線形＋厳密放射） | 膨大（オフライン解析向け） | 非常に高い | **極めて高い** | 不可（事前解析専用） | オフライン固有値・放射解析（CY2） |
| **Digital Waveguide Mesh / Banded DWM** | 中（分散・非線形の厳密再現が難しい） | 中〜高 | 中〜高 | 中（散乱係数と材質の対応が間接的） | 中 | 調査対象（主路線には採用しない） |

### 設計方針の結論

将来の **Functone WASM Plugin**（外部ファイル非依存、決定的、計算量・メモリ制御可能、オフラインDAWでの高速レンダリング）という要件を満たしつつ最高品質を目指すには、以下のハイブリッド戦略が最も合理的である：

1. **オフライン事前計算（CY2〜CY3）**: FEM / 解析モデルにより、曲面・変肉厚シンバルの固有振動数、モード形状、放射重み、および主要な非線形結合係数を算出する。
2. **発音エンジン（CY1〜CY7）**: 状態保持型の二次共振器バンク（CY1: 線形 → CY3: 疎な非線形結合＋Hertz 衝突）として実装し、事前計算済みのモードパラメータを埋め込んで合成する。

---

## 4. 確認済み参考文献・資料一覧

以下は本調査において実在・書誌情報を確認した文献である：

1. **Adrien, J.-M. (1991).** "The Missing Link: Modal Synthesis." In G. De Poli, A. Piccialli, & C. Roads (Eds.), *Representations of Musical Signals*, MIT Press.
2. **Bilbao, S. (2005).** "Sound synthesis for nonlinear plates." *Proceedings of the 8th International Conference on Digital Audio Effects (DAFx-05)*, Madrid, Spain, pp. 243–248.
3. **Bilbao, S. (2008).** "A family of conservative finite difference schemes for the dynamical von Kármán plate equations." *Numerical Methods for Partial Differential Equations*, 24(1), 193–216.
4. **Bilbao, S. (2009).** *Numerical Sound Synthesis: Finite Difference Schemes and Simulation in Musical Acoustics*. John Wiley & Sons. (Chapter 13: The von Kármán plate model / spherical shell vibrations)
5. **Bilbao, S. (2010).** "Percussion Synthesis Based on Models of Nonlinear Shell Vibration." *IEEE Transactions on Audio, Speech, and Language Processing*, 18(4), 872–880.
6. **Bilbao, S., Thomas, O., Touzé, C., & Ducceschi, M. (2015).** "Conservative Numerical Methods for the Full von Kármán System." *Numerical Methods for Partial Differential Equations*.
7. **Chaigne, A., Touzé, C., & Thomas, O. (2005).** "Nonlinear vibrations and chaos in gongs and cymbals." *Acoustical Science and Technology*, 26(5), 403–409.
8. **Chaigne, A., & Kergomard, J. (2016).** *Acoustics of Musical Instruments*. Springer.
9. **Ducceschi, M., Touzé, C., & Bilbao, S. (2012).** "Nonlinear plate vibrations: A modal approach with application to cymbals and gongs." *Acoustics 2012* (Joint Meeting of SFA and IOA), Nantes, France.
10. **Ducceschi, M., & Touzé, C. (2015).** "Modal approach for nonlinear vibrations of damped impacted plates: Application to sound synthesis of gongs and cymbals." *Journal of Sound and Vibration*, 344, 313–331.
11. **Ducceschi, M., & Touzé, C. (2015).** "Simulations of nonlinear plate dynamics: An accurate and efficient modal algorithm." *Proceedings of the 18th International Conference on Digital Audio Effects (DAFx-15)*, Trondheim, Norway.
12. **Fletcher, N. H., & Rossing, T. D. (1998).** *The Physics of Musical Instruments* (2nd ed.). Springer. (Chapter 20: Cymbals, Gongs, Plates, and Steel Drums)
13. **Lankarani, H. M., & Nikravesh, P. E. (1990).** "A Contact Force Model with Hysteresis Damping for Impact Analysis of Multibody Systems." *Journal of Mechanical Design*.
14. **Leissa, A. W. (1969).** *Vibration of Plates*. NASA SP-160. (Free-edge circular Kirchhoff plate eigenfrequencies and Bessel determinant formulation)
15. **Ogawa, W., Shobu, T., Kakehi, M., Kuratani, F., Koide, T., Monju, Y., & Mizuta, T. (2019).** "Effect of Metal Structure on Damping Characteristics of Cymbals." *Journal of the Japan Institute of Metals and Materials* / *Journal of Physics: Conference Series* (MOVIC/RASD). (B20 bronze FEM properties: $E = 85.1\text{ GPa}$, $\rho = 8700\text{ kg/m}^3$, $\nu = 0.36$)
16. **Rossing, T. D., & Peterson, R. W.** "Vibrations of Plates, Gongs, and Cymbals." *Percussionist* / Percussive Arts Society.
17. **Sekiguchi & Samejima (2023).** "Physical modeling and sound synthesis of the hi-hat." (Thin spherical shell + Hertzian stick contact modeling)
18. **Serafin, S., Huang, P., & Smith, J. O. III.** "The Banded Digital Waveguide Mesh." CCRMA, Stanford University.
19. **Smith, J. O. III.** *Physical Audio Signal Processing*. CCRMA, Stanford University (online textbook, `ccrma.stanford.edu` / `dsprelated.com`).
20. **Thomas, O., Touzé, C., & Chaigne, A. (2003).** "Asymmetric non-linear forced vibrations of free-edge circular plates. Part II: Experiments." *Journal of Sound and Vibration*, 265(5), 1075–1101.
21. **Thomas, O., Touzé, C., & Chaigne, A. (2005).** "Non-linear vibrations of free-edge thin spherical shells: modal interaction rules and 1:1:2 internal resonance." *International Journal of Solids and Structures*, 42(11–12), 3339–3373.
22. **Touzé, C., & Chaigne, A. (2000).** "Lyapunov exponents from experimental time series: application to cymbal vibrations." *Acustica – Acta Acustica*, 86, 557–567.
23. **Touzé, C., Thomas, O., & Chaigne, A. (2002).** "Asymmetric non-linear forced vibrations of free-edge circular plates. Part I: Theory." *Journal of Sound and Vibration*, 258(4), 649–676.
24. **Van Duyne, S. A., & Smith, J. O. III (1993).** "Physical Modeling with the 2-D Digital Waveguide Mesh." *Proceedings of the International Computer Music Conference (ICMC)*, Tokyo, Japan, pp. 40–47.
25. **Shen, J., Xu, J., & Yang, J. (2018).** "The scalar auxiliary variable (SAV) approach for gradient flows." *Journal of Computational Physics*, 353, 407–416.
26. **Bilbao, S., Ducceschi, M., & Zama, F. (2023).** "Explicit exactly energy-conserving methods for Hamiltonian systems." *Journal of Computational Physics*.

---

## 5. CY3 追記: 曲面 Shell の幾何学的非線形モーダル縮約・SAV 積分・双方向接触・非対称摂動

### 5.1 曲面 Shell の幾何学的非線形性と 2 次・3 次モーダル結合

CY2 で導出した Sanders–Koiter 線形軸対称回転殻の固有モード基底 $\{(\tilde{u}_k, \tilde{v}_k, \tilde{w}_k)\}$ 上で、中立面の幾何学的非線形伸び（von Kármán 歪み $\boldsymbol{\varepsilon}^{\text{nl}} = [\frac{1}{2}w_{,s}^2,\; \frac{1}{2}(\frac{1}{r}w_{,\theta})^2,\; w_{,s}(\frac{1}{r}w_{,\theta})]^T$）を考慮すると、膜歪みエネルギーは以下のように書ける：

$$U_{\text{mem}}(\mathbf{q}) = \frac{1}{2}\int_S \left(\boldsymbol{\varepsilon}^{\text{lin}}(\mathbf{q}) + \boldsymbol{\varepsilon}^{\text{nl}}(\mathbf{q})\right)^T \mathbf{D}_m(s) \left(\boldsymbol{\varepsilon}^{\text{lin}}(\mathbf{q}) + \boldsymbol{\varepsilon}^{\text{nl}}(\mathbf{q})\right) dS = U_2^{\text{lin}} + V_3(\mathbf{q}) + V_4(\mathbf{q})$$

- **2 次非線形力（3 次ポテンシャル $V_3(\mathbf{q}) = \int_S (\boldsymbol{\varepsilon}^{\text{lin}})^T \mathbf{D}_m \boldsymbol{\varepsilon}^{\text{nl}} dS$）**: 曲面（$\kappa_s, \kappa_\theta \neq 0$）による線形膜歪み $\boldsymbol{\varepsilon}^{\text{lin}}$ と非線形伸びの交差項から生じる**曲面 Shell 特有の項**であり、平板の曲げモードでは恒等的にゼロとなる（Thomas, Touzé & Chaigne, 2005）。周方向フーリエ展開の直交性より、結合 $(i, j, k)$ は厳密な波数選択則 $n_i = |n_j \pm n_k|$（および偶奇パリティ則）を満たす組のみ非零となる。
- **3 次非線形力（4 次ポテンシャル $V_4(\mathbf{q}) = \frac{1}{2}\int_S (\boldsymbol{\varepsilon}^{\text{nl}})^T \mathbf{D}_m \boldsymbol{\varepsilon}^{\text{nl}} dS \ge 0$）**: 平板・曲面共通の von Kármán 硬化項および 4 モード間エネルギー輸送項（選択則 $n_i \pm n_j \pm n_k \pm n_l = 0$）。
- **近似と厳密解との差（明記すべき物理的仮定）**:
  - 厳密な Föppl–von Kármán 理論（Ducceschi & Touzé, 2015）では面内慣性を無視して Airy 応力関数 $\Phi$ を面内平衡方程式から静的縮約（static condensation）する。一方、線形曲げモード変位から直接 $\boldsymbol{\varepsilon}^{\text{nl}}$ を評価する**変位ベース運動学的 von Kármán 近似**では、面内自由端緩和（in-plane relaxation）を拘束する分だけ非線形剛性を過大評価する傾向がある。
  - CY3 では、物理導出された膜歪みエネルギーを周方向フーリエ×動径基底へ射影した低ランク正定値形式（ランク $R$、$O(R N_{\text{nl}}^2)$ 計算量で密な $O(N_{\text{nl}}^4)$ テンソルを回避）とし、面内緩和の効果を明示的な無次元緩和係数 $\gamma_{\text{nl}} \in [0, 1]$ として分離記録する。

### 5.2 エネルギー保存型 SAV（Scalar Auxiliary Variable）時間積分

非線形ポテンシャル $V_{\text{nl}}(\mathbf{q}) = V_3(\mathbf{q}) + V_4(\mathbf{q})$ は下界 $-C_0$ を持つため、スカラー補助変数 $\psi = \sqrt{2(V_{\text{nl}}(\mathbf{q}) + C_0)}$ と正規化勾配 $\mathbf{g}(\mathbf{q}) = \nabla V_{\text{nl}}(\mathbf{q}) / \psi$ を導入する（Shen et al., 2018; Bilbao, Ducceschi & Zama, 2023）。

線形剛性に台形（陰的）平均を適用した離散時間 SAV スキーム：

$$\frac{\mathbf{q}^{n+1} - 2\mathbf{q}^n + \mathbf{q}^{n-1}}{\Delta t^2} + 2\boldsymbol{\sigma}\frac{\mathbf{q}^{n+1} - \mathbf{q}^{n-1}}{2\Delta t} + \boldsymbol{\Omega}^2\frac{\mathbf{q}^{n+1} + \mathbf{q}^{n-1}}{2} + \mathbf{g}^n\frac{\psi^{n+1/2} + \psi^{n-1/2}}{2} = \mathbf{F}^n$$
$$\psi^{n+1/2} - \psi^{n-1/2} = (\mathbf{g}^n)^T \frac{\mathbf{q}^{n+1} - \mathbf{q}^{n-1}}{2}$$

は、各ステップでランク 1 更新の Sherman–Morrison 公式により**反復（Newton 法）なしで厳密に閉形式求解**でき、かつ任意の $\Delta t$ に対して厳密な離散エネルギー収支：

$$E^{n+1/2} - E^{n-1/2} = W_{\text{ext}}^n - D_{\text{damp}}^n, \qquad E^{n+1/2} = \frac{1}{2}\left\|\frac{\mathbf{q}^{n+1}-\mathbf{q}^n}{\Delta t}\right\|^2 + \frac{1}{4}\left(\|\boldsymbol{\Omega}\mathbf{q}^{n+1}\|^2 + \|\boldsymbol{\Omega}\mathbf{q}^n\|^2\right) + \frac{1}{2}(\psi^{n+1/2})^2 \ge 0$$

を機械精度で満たすため、無条件安定でありクリッピング等の人工的安定化を一切必要としない。

### 5.3 双方向 Hertz＋ヒステリシス減衰スティック接触

スティック有効質量 $m_s$、位置 $x_s(t)$ とシンバル打撃点変位 $w_s(t) = \sum_k \phi_k(r_s, \theta_s) q_k(t)$ の相対押し込み量 $\alpha = x_s - w_s$ に対し、圧縮時のみ発生する片側接触力（Lankarani & Nikravesh, 1990）：

$$F_c(t) = \begin{cases} \max\!\left(0,\; K_H \alpha^{3/2}(1 + \mu_H \dot{\alpha})\right) & (\alpha > 0) \\ 0 & (\alpha \le 0) \end{cases}$$

をスティック運動方程式 $m_s \ddot{x}_s = -F_c(t)$ およびシンバル各モードの運動方程式と連成させることで、振動中シンバルへの再打撃時の相対衝突速度変化・接触時間変化・バウンスを物理的に表現できる。

### 5.4 モーダル部分空間における非対称摂動（仮想ハンマリング）

軸対称 Shell 固有モード基底上で、局所的な肉厚・剛性摂動 $\delta h(r, \theta)$ による質量・剛性摂動行列 $\delta \mathbf{M}, \delta \mathbf{K}$ を組み立て、縮小一般化固有値問題 $(\mathbf{K}_0 + \delta\mathbf{K})\mathbf{C} = \tilde{\omega}^2 (\mathbf{M}_0 + \delta\mathbf{M})\mathbf{C}$ を解くことで、経験的な周波数 Split とは本質的に異なる **(1) 物理的な縮退分裂、(2) 異なる周方向波数 $n \neq n'$ 間の線形結合、(3) 2D 固有振動形状の回転・歪み** を低コストで検証できる。

