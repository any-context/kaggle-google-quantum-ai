# GEN_LEDGER — invsqrt 生成器台帳（段 3、マイルストーン R の総括）

作成 2026-11-20（synthesis）。計画本体は `docs/GENERATOR_PLAN.md`。
入力は 4 本の偵察結果（syed-builder-map / stage-diff / public-lineage / own-patches-inv、各 `build/gen/recon/<label>/`）と、
本ステップで追加した実系統の段別測定（`build/gen/recon/synthesis/`: `chain.py`, `ledger.py`, `occstage.py`,
`chain_stages.json`, `ledger_numbers.json`, `occ_stages.json`, `wp_*.tsv`, `occ_*.npz`）。

コストの定義: cost = Q × C、C = 平均 Toffoli + T/4 + 回転の課金（1 回転 ≈ 7.0〜7.3 Tof 相当）。
44Q では 1 Toffoli = 44 単位、46Q では 46 単位。

## 0. 偵察 4 本の食い違いと、その解消

- stage-diff は Syed v13（47b31838、44Q、75,170.62）を中間点にして「Syed 46→44 が差の 86 %」と分解した。
  一方 public-lineage の指紋（回転 33 本対 34 本、角度ベクトルの並び、CSWAP 0 本対 145 本）では、
  **P28 の祖先は Syed v13 ではない**。祖先は v12 → ahoirg K6 → maoxin a4d46b17 → maoxin f2cdab0b（44Q）である。
  - stage-diff の表は、別ファミリーの 44Q 回路を物差しに使った会計上の分解であって、系統の記述ではない。
- そこで本ステップでは、実系統 5 本（321aff83 → 4560ac0c → a4d46b17 → f2cdab0b → P28）を同じ方法で段ごとに分解し直した。
  - 段境界: Syed の段境界を骨格トークンで順に写像した（CSWAP は CCX として整列）。
  - Toffoli と T: 8192 shot の標本プロファイル。
  - 幅: 全定義域での占有数（3,133,452 入力）。
- 整列率は 3328/3829、3568/3570、**2603/3569（a4d4→f2cd、44Q 化の段）**、3395/3544 だった。
  このため隣り合う段グループ間の境界（特に F/G と C/D）は数 Toffoli ずれうる。各ステップの合計は検証器の厳密値。

## 1. 差の表: Syed v12 → P28（単位 = 公式コスト）

### 1a. 系統ステップ別（厳密: 検証器の値）

| ステップ | Q | ΔToffoli（厳密） | Δ回転+T 課金 /shot | 幅の項 | 算術の項 | 合計 | ソース |
|---|---|---:|---:|---:|---:|---:|---|
| v12 321aff83 → K6 4560ac0c（ahoirg 64 行表） | 46 | −30.820 | +0.448 | 0 | −1,397.09 | **−1,397.09** | 公開（Apache、byte 一致で再ビルド可） |
| K6 → a4d46b17（q21 dead-write 修正 + q21 cached AND + 角度再フィット） | 46 | −2.000 | −0.002 | 0 | −92.10 | **−92.10** | なし（4 opcode hunk、kmx 3316-3427） |
| a4d46b17 → f2cdab0b（maoxin の 44Q 再スケジュール） | 46→44 | −14.625 | **+9.021** | −3,420.59 | −246.57 | **−3,667.16** | **なし** |
| f2cdab0b → P28（maoxin 研磨 6 版 + 自前 tail） | 44 | −13.813 | −0.963 | 0 | −650.15 | **−650.15** | 自前 tail のみ自前（−5.44） |
| **合計** | | −61.258 | +8.504 | −3,420.59 | −2,385.91 | **−5,806.50** | |

厳密値の出所: `build/gen/recon/public-lineage/verify_{321aff83,4560ac0c,a4d46b17}.json` と `build/cv/ledger.jsonl`（f2cdab0b, P28 5d8260a2）。
80,162.73 − 74,356.23 = 5,806.50。ステップ合計の残差は 0.00。

### 1b. 段グループ別（標本 8192 shot、ΔToffoli / ΔT、単位は新しい Q × Δ(Tof + T/4)）

| 段グループ（Syed の段名） | v12 Tof | v12→K6 | K6→a4d4 | a4d4→f2cd（44Q 化） | f2cd→P28 | P28 Tof / T | P28 の行範囲 |
|---|---:|---:|---:|---:|---:|---:|---|
| A 正規化 | 51 | 0 | 0 | 0 | 0 | 51 / 0 | 24-428 |
| B root | 96 | 0 | 0 | 0 | 0 | 96 / 0 | 428-1401 |
| C table1 + coef1 + seed + product15 | 214 | −15（−690） | −2（−92） | −8（−352） | 0 | 189 / 0 | 1401-4042 |
| D divider（位相前） | 306 | 0 | 0 | −1（−44） | 0 | 305 / 0 | 4042-6786 |
| E 位相（Toffoli のみ） | 38 | 0 | 0 | +1（+44） | 0 | 39 / 1 | 6786-7248 |
| F divider（位相後） | 359 | +0.02 | −0.08 | **+10.65 Tof、+1.53 T**（+485） | −8.54 Tof、+1.47 T（−359） | 361.05 / 3 | 7248-13280 |
| G table2 … phase debt | 308.31 | −15.83（−728） | −0.03 | **−16.83（−741）** | −4.63（−204） | 271.00 / 0 | 13280-19308 |
| H root 逆 | 96 | 0 | 0 | −0.5（−22） | −0.25（−11） | 95.25 / 0 | 19308-20322 |
| I 正規化逆 | 43.25 | +0.01 | −0.03 | +0.07 | −0.32（−14） | 42.99 / 0 | 20322-20587 |
| 回転課金（33 本、E に属す） | 230.85 | +0.45 | 0 | **+9.02** | −0.96 | — | 6786-7248 |

**説明できない残差**:
- 段グループの標本 Toffoli 和と厳密値の差は、ステップごとに +0.01、−0.13、+0.02、+0.07 Toffoli（≤ 6 単位）。8192 shot の標本誤差の範囲内。
- 段の中身の分割（例: C 内の table1 と coef1、G 内の table2・coef2・invproduct）は、44Q 化ステップで数十 Toffoli 動く。
  信頼できるのはグループの和だけである（stage-diff と同じ結論）。
- 未説明なのは量ではなく**機構**のほう。a4d4→f2cd の −3,667 単位（差の 63 %）がどう作られたかは誰も文書化しておらず、ソースもない。

### 1c. 幅のデータ（全定義域の占有、`occ_stages.json`）

| 段 | v12 46Q の op（≥44 / =46） | K6 46Q の op（≥45 / =46） | f2cd 44Q の op（=44） | P28 44Q の op（=44） |
|---|---:|---:|---:|---:|
| table1 | 2,749 / 2,468 | 872 / 614 | 912 | 995 |
| seed | 67 / 8 | 35 / 8 | 8 | 8 |
| product15 | 987 / 361 | 750 / 361 | 335 | 335 |
| D divider（位相前） | 2,768 / 704 | 1,451 / 704 | 805 | 805 |
| E 位相 | 495 / 88 | 295 / 88 | 98 | 95 |
| F divider（位相後） | 2,090 / 485 | 1,245 / 485 | 633 | 724 |
| table2 | 3,550 / 3,264 | 1,272 / 1,088 | 1,153 | 1,141 |
| coef2 | 442 / 97 | 331 / 137 | 128 | 104 |
| invproduct | 801 / 194 | 564 / 219 | 152 | 152 |
| restore_coef_A | 151 / 48 | 87 / 38 | 50 | 50 |
| paid-R | 1,255 / 323 | 0（最大 44） | 89 | 61 |
| 合計 | — | **6,902 / 3,742** | 4,363 | **4,470** |

maoxin の 44Q 化は、K6 で 45 本以上を使う **6,902 op（10 段）すべてから 2 本を抜き**、しかも Toffoli を正味 −14.6 にした。
代償は F の +10.65 Tof と回転課金 +9.02（算術誤差の余裕が減った分）。
自前の E18（46→45）は 1 本あたり +34.5 T かかっており、機構が違う（own-patches-inv）。手がかりは 2 つある。
- CSWAP 129 本 → 0 本。各 CSWAP を CX-CCX-CX に書き、制御を 1 本の保持線 q22 にまとめている（f2cdab0b kmx 260-277）。
  K6 は CSWAP のまわりで 9 本の XOR fan-in を毎回計算し直している（4560ac0c 255-300）。
- f2cd 以降の利得はすべて kmx 約 11.4k-15.1k（F 後半から G 前半: 割り算の掃除から第 2 表への受け渡し）にある。

## 2. 各差分を生成器でどう再現するか

| 差分 | 単位 | 再現の手段 | 工数の見積り | リスク |
|---|---:|---|---|---|
| v12 本体（A, B, D, E, F, H, I と表の枠組み） | 基準 | **公開ソースを再利用**。Syed v12（byte 一致を確認済み、37 s、sha 321aff83）。ただし T1/T2 tail、ローダ証明書、SAT form は格納データ | 0.25 日 | 低。パッチは monkeypatch に限られる（`verify_sources` のハッシュ検査） |
| v12→K6（64 行表） | −1,397.1 | **公開ソースを再利用**。ahoirg fork（`driver.py`, `patch_k6.py`, `k6data.json`、worktree の `build/w45/k6/code/` と md5 一致、E20 で実行済み） | 0.25 日 | 低。表と証明書の探索コードは非公開なので、表を変える M1 には自前の探索が要る |
| K6→a4d4（q21 の 2 件 + 角度） | −92.1 | **kmb から再導出**（4 hunk、小）。生成器パッチとして書き、角度は自前 LP（`build/evo2/global-inv/tools/lpfit.py`, `build/evo31/inv-angle-lp/`） | 0.25 日 | 低 |
| a4d4→f2cd: 46→44 の幅（10 段で 2 本ずつ） | −3,420.6 | **kmb から再導出**（maoxin のソースなし）。段ごとに a4d4 と f2cd を差分にかけ、空けた線とその作り方を特定し、生成器の段に書き直す。代替は f2cd/P28 の段ブロックを役割マップつきデータで**再生**（Syed 自身が T1/T2 でやっている方式） | 再導出 3〜6 日（**不明**）、再生 1 日 | **高**。整列 73 %、機構は未文書化。E18 の流儀（retire/rebuild）では +34.5 T/本で届かない |
| a4d4→f2cd: 算術（C −8、G −16.8、F +10.65 Tof +1.5 T、D −1、E +1、H −0.5） | −643.5 | 同上（幅の機構と一体） | 上に含む | 高 |
| a4d4→f2cd: 回転課金 +9.02/shot | +396.9 | 自前の角度 LP で再フィット（864f81cd が margin を 38,858,846 まで戻しており、LP の範囲内）。ただし課金は算術誤差の余裕で決まるので、再導出した段の誤差しだい | 0.25 日 | 中 |
| f2cd→0af21cb8 | −209.0 | kmb から再導出（173 hunk、kmx 11888-20504） | 0.5 日 | 中 |
| 0af2→563d0583（6 部品を再合成、静的 −12 Toffoli） | −236.5 | kmb から再導出（141 hunk、11877-13180）。部品が小さければ自前 SAT でも可 | 0.5 日 | 中 |
| 563d→864f81cd（margin 拡大 + 全 qubit の付け替え） | −70.0 | 角度 LP は自前。付け替えは生成器では不要（配線は生成器が決める） | 0.1 日 | 低 |
| 864f→d0227f3c（割り算の掃除が AND 2 項を第 2 表へ受け渡す） | −85.3 | kmb から再導出（95 hunk、11382-13500）。s5 スケジュールは自前 `fixup_gen.py` と同一 | 0.5 日 | 中 |
| d022→ecf908fe→acc7b9c8（AND 受け渡し、s6 q9 fixup 1.0→0.5、CCZ 遅延） | −44.0 | kmb から再導出（52 + 4 hunk）。s6 は maoxin の設計（モデル上の最適） | 0.25 日 | 低〜中 |
| acc7→P28（自前 final-tail e≤2） | −5.4 | **自前パッチを移植**（`tools/evo/inv_tail_merge.py`, `build/evo38/public-sweep/work/inv/merge.py`） | 0.1 日 | 低 |
| 後段パス（hold −2、affine −5、zpow、relocate_cs2 −1） | v12 に含む | Syed の pipeline を再利用。ただし relocate_cs2 は線名で一致を取るため、配線が変われば書き直す | 0.25 日 | 中 |

**不明な点（正直に書く）**
1. 44Q 化の機構。最大の項で、ソースがなく、どの線をどこで空けたかの地図もまだない。
2. f2cd の回転課金 +9.0 の原因。誤差の余裕が減った理由を測っていない。
3. 自前の s15 6-AND 符号形式（−1 T、46Q で −46 単位）が 44Q 系統にも効くかどうか。未確認。
4. Syed v13 の 44Q ビルダーは「次の公開リリースで出す」とされている（11-16）。evo40 時点では未確認。公開されれば別ファミリー（34 回転）のソースが手に入る。

## 3. M0 の具体計画

### 合格条件（GENERATOR_PLAN より）
1 コマンドで 44Q の invsqrt を出し、公式検証器で ≤ 74,356.23 × 1.001 = **74,430.6**。

### 2 段構えにする
- **M0a（足場とパリティ）**: 生成器の枠組み。段ごとにブロックの出し方を選べる（`gen` = 自前生成、`replay` = 公開 kmb の段ブロックを役割マップつきで再生）。
  全段 replay で P28 と同コスト。生成済みの段が増えても検証器のコストは変わらない、という形で前進を測る。
- **M0b（本物のパリティ）**: replay を 0 にする。replay が残る段は台帳に明記する。

### ディレクトリ構成（`src/gen_invsqrt/`、git 管理）
```
src/gen_invsqrt/
  build.py            # 1 コマンド: python -m gen_invsqrt.build --out X.kmb [--stage S=gen|replay ...] [--Q 44]
  layout.py           # 44Q の wire 役割表（段の入口と出口で、どの線が何を持つか）。段間の契約
  stages/             # 1 段 1 モジュール、emit(ctx) -> kmx 行
    norm.py root.py table.py coef.py seed.py product.py divider.py phase.py cleanup.py tail.py
  replay/             # 公開 kmb の段ブロック（データ、出所と sha と Apache の表記つき）+ 役割マップ
  passes/             # hold, affine, zpow merge, fredkin, relocate, angle LP（後段パス）
  data/               # k6data.json、ローダ証明書、角度（出所つき）
  tests/              # 段境界での全定義域状態一致（bsim）、段の Toffoli 期待値、最後に公式検証器
build/gen/vendor/     # git 管理外: Syed v12 tree、ahoirg fork（ハッシュ固定、信頼しない資料。コピーして実行、python -I）
```

### 作業パッケージ（順序、合格試験、並行性）

| WP | 内容 | 合格試験（公式検証器は `tools/local_cv.py --tasks invsqrt`） | 依存 | 並行 |
|---|---|---|---|---|
| **WP1** | vendor 化: Syed v12 と ahoirg K6 fork をハッシュ固定でコピーし、`build.py --base k6` で K6 を出す | PASS、78,765.64、sha 4560ac0c（byte 一致）。さらに q21 の 2 件 + LP で 78,673.5 以下 | なし | WP2, WP3 と並行 |
| **WP2** | replay 足場: P28 kmx を本台帳の 17 段境界（`chain_stages.json` の p28）で切り、段ごとの役割マップを作る。`build.py --all-replay` | PASS、74,356.23（P28 と同じ sha か、同コスト）。段境界ごとの bsim 状態一致テスト | なし | WP1, WP3 と並行 |
| **WP3** | 44Q 化の機構を解読: a4d46b17 と f2cdab0b を段ごとに差分にかける。K6 の ≥45 op（6,902）を持つ 10 段それぞれで、空けた 2 本、CSWAP→保持 q22 Fredkin 化の効果、F の +10.65 と G の −16.8 の中身、回転課金 +9.0 の原因を調べる | 段ごとに「機構 + 再現した段の Toffoli（±0.5）+ 段の占有 ≤44」の表。最初に D（1,451 op）、F（1,245）、table2（1,272）、table1（872）の 4 段 | なし | WP1, WP2 と並行 |
| WP4 | A, B, H, I を gen 化（全系統で同じ Toffoli: 51 / 96 / 95.25 / 42.99）。P28 の配線に合わせる | replay を置き換えても PASS、コスト変化 ≤ +0.5 単位 | WP2 | WP5-7 と並行 |
| WP5 | C（K6 表 + coef + seed + product15、44Q で 189 Tof）を gen 化 | PASS、C グループ 189 ± 0.5 Tof、占有 ≤44 | WP1, WP3 | 可 |
| WP6 | D/E/F（divider + 位相、305 / 39 / 361 Tof + 3 T）を gen 化 + 角度 LP | PASS、D+E+F 合計 ±1 Tof、margin ≥ 38,858,846 | WP1, WP3 | 可 |
| WP7 | G（table2 … paid-R、271 Tof）を gen 化。maoxin の研磨を再導出し、自前 s5/s6/tail を当てる | PASS、G 271 ± 0.5 | WP3 | 可 |
| WP8 | 統合: replay 0 で 1 コマンド | **≤ 74,430.6、44Q**（M0b） | WP4-7 | — |

## 4. go/no-go

- **M0a（足場 + replay を許すパリティ）が 2〜3 日以内に ≤ 74,356.23 に届く確率: 約 85 %**。
  全段 replay なら P28 そのものなので、リスクは役割マップと段境界の切り方だけ。A/B/H/I と C の gen 化までは現実的。
- **M0b（replay なし、全段自前生成）が 2〜3 日以内に届く確率: 約 10〜15 %**。1 % 以内（≤ 75,100）でも約 20 %。
  - 44Q に届かない限り 46Q の K6 + a4d4（78,673、+5.8 %）が上限で、1 % 以内には入らない。
  - 44Q には maoxin の再スケジュールの再導出が要る。
- **最大の障害**: a4d46b17 → f2cdab0b の 46→44 再スケジュール（−3,667 単位、差の 63 %）。
  - ソースがなく、機構は未文書化。整列も 73 % しか取れない。
  - 自前の既知手段（E18 の retire/rebuild）は +34.5 T/本で、方向が逆。
- **判定: 条件つき GO**。
  - WP1〜WP3 を並行で始め、1 日目の終わりに WP3 で判断する。
  - D、F、table2、table1 の 4 段で、機構を説明でき、段の Toffoli を ±0.5 で再現できていれば、M0b を続ける。
  - できていなければ M0 を M0a（replay 混在）と定義し直し、gen 化できた段だけを M1 のパラメタ化に回す。
  - 並行して public sweep で Syed v13 の 44Q ビルダーの公開を毎日確認する（出れば別ファミリーのソースが手に入る）。

## 5. M2 の第一印象（低 Q 再設計はどの段を攻めるか）

liveness の出所は evo32 `inv-q-liveness`（P25 は P28 とほぼ同じ）、`inv-lowq-design`、evo33 `inv-q43-price`、および本台帳の 1c。
- **44 本占有の op は 4,470**。G 側の R12 が 1 ブロック 1,241 op で最大。続いて table1 ROM（995、1 ブロック）、D の pass B（805）、F の M1 rows + s3-s6（約 680）。
  - 107 クラスタはすべて、たった 3 本の idle 区間で覆える: q22（指数 e0、397-6773）、q10（5994-8661）、q25（e3、7344-20312）。
  - ただし flag の k は他の線から復元できない（E17/E22）。
- **Q43 の価格**（evo33）は soft で ≥ 44.75、rigorous で ≥ 36.75。損益分岐は +40。
  rigorous の下限は分岐より 3.25 低いので完全には閉じていない。それでも取れるのは最大で約 140 単位（スコア約 +0.06 %）で、M2 の本命にはならない。
- **情報の床**: 位相の時点で 31 本（y 窓 27 + flag 4）は単射で、最小は 30 本。生きているのは 43 本なので、**12 本は逆計算のための残差スタッシュ**である。
  - スタッシュの補助線は 28〜30 本の情報線に依存し、retire は x を y から逆計算するのとほぼ同じ（約 700 Tof）。この家系のままでは Q36〜40 は無理。
- **攻めどころの順位**（生成器があって初めて触れる、家系をまたぐ設計変更）:
  1. **G（table2 の uncompute + R12 の受け渡し）**: 44 本の op が最も多く（1,141 + 1,241）、maoxin の利得もすべてここに集中していた。
     第 2 表の読み出し幅と、スタッシュの持ち方を変えるのが第一候補。
  2. **table1 ROM（995 op、1 ブロック）**: ROM の出力は 6 本の番地ビットで決まるので、作り直しは 1〜3 AND で安い。
     表の出力幅（K、係数ビット）を M1 のパラメタにすれば幅と精度を同時に掃引できる。
     K6 化で v12 の占有 op 2,749 が 1,021 になった前例がある。
  3. **D/F の divider 行（約 1,530 op）**: 行ごとの carry ancilla を 1 本減らすと 1 行あたり +0.5〜1.25（pebble2 で厳密）。
     行数が多いため、単独では Q43 の分岐を超える。
  4. 別家系の手がかり: Syed v13（47b31838）は 44Q で 44 本占有の op が **2,362**（P28 の約半分）。C はやや高く、1,708 対 1,690。
     43Q の候補としては P28 系よりこちらのほうが近い可能性がある。ソースが公開されたら最初に測る。
- 損益分岐（GENERATOR_PLAN）: C 1,859@Q40、1,957@Q38。この家系の床（43〜44）より下に行くには、x→y の安い in-place 逆を持つ新しい家系が要る。現時点では未知。

## 6. 進捗（2026-11-20 夜、WP1–WP3）

- **WP1 合格**: `src/gen_invsqrt/base_k6.py` が Syed v12 + ahoirg K6 fork（ハッシュ固定の vendor、`build/gen/vendor/MANIFEST.sha256`）から K6 を byte 一致で再ビルド（sha 4560ac0c、公式 78,765.64、独立チェック済み）。
  `passes/q21_k6.py`（maoxin a4d46b17 の q21 2 件）+ `passes/angle_lp.py`（自前 minimax LP）で 78,673.57 = maoxin と期待値同値（残差は draw）。
- **WP2 合格（M0a）**: `src/gen_invsqrt/`（build.py、layout.py に LOWQ 結論 14 のパラメタ、18 段 stages、replay ブロック 18 個 + MANIFEST、passes 登録、全定義域ビットスライス模擬 `tests/sim.py`、段境界テスト、liveness）。
  `--stage all=replay` が P28 と byte 一致（sha 5d8260a2）、公式 74,356.23 を lead が再実行で確認。まだ GENERATED=True の段は 0。
- **WP3（解読、合格条件の一部未達）**: `notes/GEN_WP3_DECODE.md`。maoxin の 46→44 は再スケジュールではなく、table1 以降の中間値を作り直した別回路（共有 span 約 28 次元）。
  幅を空けた機構: R1 = 各 divider 行の carry-in c0 を最後の使用直後に HMR（1 本）、R3 = 行 1 の select bit を保持せず再計算（+1 Tof で 1 本）、
  R2 = F で早期 HMR した積の位相 fixup を条件付き再計算で払う（F +10.625）、R4 = product15 の位相負債を即時に払う（G −6.75）、R5 = table1/table2 ROM の再合成（各 −6、出力を不要になった番地線に in-place で書く）。
  Fredkin 化は幅に寄与しない。段 Toffoli は静的カウントで完全一致（総計 −14.625）。**規則から実際に段を再生成するのは未実施**。回転課金 +9.0 は低位ビット精度の低下が原因と推定（未価格付け）。
  本台帳 §2 の「C −8, D −1」は D 開始位置の誤りで、正しくは C+D −9、F +10.625、G −16.75。
- 次: R1（HMR 前倒し + 区間彩色による線割り当て）を汎用パスとして書き、a4d46b17 の D 段で 44 本に収まるかを全定義域で確認 → R3, R2, R4 → R5（表探索）。A/B/H/I の gen 化（WP4）を並行。

## 7. ThemBones Q39 への乗り換えと M1/M2 計画（2026-11-21）

出典: `build/gen/tb39-vendor-rebuild/NOTES.md`（+ 独立チェック `build/gen/check-tb39-vendor-rebuild/NOTES.md`）、
`build/gen/tb39-profile/PROFILE.md`、`build/gen/public-code-survey/SURVEY.md`。
クレジット: team ThemBones（danishlynxthembones、dataset vqcc-thembones-milestone-generators、Apache-2.0）、上流 Syed Asad Ali（Apache-2.0）。
単位: invsqrt コスト = Q × C。Q39 で 1 Tof/shot = 39 単位 = invsqrt −0.062 % = スコア約 +0.021 %（スコアは 3 課題の幾何平均なので invsqrt −x % ≒ スコア +x/3 %）。
1 本の価値は Q39 で 1,616.8 単位（invsqrt −2.56 %、スコア +0.87 %）。損益分岐は Q38 で ΔC ≤ +42.5、Q37 で ΔC ≤ +87.4（合計）。

### 7.1 新しい基準線: TB39（c639a045、63,055.044、Q39、C = 1,616.8 = Tof 1,379.38 + 回転・T の課金 237.4）

- **作り方**: `python -m gen_invsqrt.build --base tb39`（`src/gen_invsqrt/base_tb39.py: build_tb39(out_kmb, keep, params)`）。
  - vendor は `build/gen/vendor/thembones_inv/`（dataset zip から取り出し、チームの GENERATORS_MANIFEST と全件照合、自前 `MANIFEST.sha256`、LICENSE/NOTICE/third_party 保持）。
  - チームの 1 コマンド駆動 `tools/f9_i1_stack.sh`（KIND q18）を Python で再実装し、temp root にコピーして `python -I` シム経由で実行（HOME = temp root、clean env）。
    例外は 1 箇所（`invsqrt_fc_s19r91pass` が `sys.executable r91_inv_step_build_patch.py` を -I なしで呼ぶ。temp root 内、clean env）。
  - 欠けていた FC18-M9 デバイス `m9dev.json` は自前ツール `src/gen_invsqrt/tb39_m9dev.py` でチームの m9frame + m9q 手順を再導出（`data/tb39_m9dev.json`: 6 CZ、2 Z、符号 1、自由単項 2 個は 0）。
  - パイプライン: srcM → s5 genpatch（q11 lend）→ staged q18 program（6 AND）→ cfg_M + cfg_b312g r91 → emit（40 本、toffolis_exp 1401.88、sha 8358a08e）
    → 幅ステップ（HMR 前倒し + X 対除去 + relabel、40 → 39）→ P1 affine（1427 → 1408）→ post-chain（→ 1405、T-fold −1 T）→ R91 split-debt → kmb。
  - **byte 一致 3 回**（直接、build.py 経由、env -i の独立チェック。proof なしでも同じ sha なので参照 kmb に依存しない）。公式 verifier（default salt）PASS 63,055.04435976352。
    1 ビルド約 140〜150 s（1 コア、numba なしで numpy fallback）。emit だけなら 2 s（`stop_after='emit'`）。
  - これで invsqrt は**生成器コードから出る**（ホスト見解: 賞は生成器コードから、discussion 756131。replay の M0a と splice パッチは該当しない）。
- **パラメタ化済みのつまみ**（`DEFAULT_PARAMS` / `DEFAULT_ENV`）:
  - env: `S5LEND`、`FCGEN`（undo game 形 "7,3,0;9,3,1" = L, C, ccz）、`C1ADD/C1PRED/C1UNDO/C1MIX/C1CCZ/C1MIXBEST`、`R41_XT/R41_XC/R41_XTK`、`FXACCCAP`、
    `I39_CAPS`（段ごとの幅上限 "H1=38,..."）、`FCPOL`、`FX_XC`、`CHIPROG8/CHI6K5`、`AFFLEND`、`R56_LEV`。
  - cfg_M への deep-merge（61 キー: cap 39、sched2、h1c、ep_*、narrow、rowopt_*、ep_retire q18..q21、m、…）、`prog`（q18 staged program）、
    angles、router、m9dev、genpatch、src_edits、early_wires/xpair/relabel/affpass/pubchain/r91 の on/off、chain_env、proof、q_target。
  - つまみの動作確認: `S5LEND=0` → fc19_b312（75819c6a）公式 63,098.90 = 記録の親と一致。**q11 lend の価値は −43.86 単位（−1.125 Tof/shot）**。
- 段の地図（PROFILE §1、全定義域の自前模擬、境界は厳密）: NORM 51 / ROOT 35 / CENTRE 9 / DIV1 120 / DIV2 122 / H1 88 / MAIN 182 / END 124（3 T、33 回転）
  / MAIN_undo 218.13 / H1_undo 106 / DIV2_undo 122 / DIV1_undo 115 / CENTRE_undo 9 / ROOT_undo 35 / NORM_undo 43.25 Tof。
  幅 39 の op は 3,305（166 クラスタ）で、84 % が MAIN + MAIN_undo。NORM/ROOT/CENTRE は ≤ 36。
- **扱いの変更**: P28 replay（§3, §6 の WP2）と WP3 の R1〜R5 は**生成器の土台としては廃止**、参照資料として残す。`--base k6` / `--base p28` も参照用。

### 7.2 TB39 がやったことと、我々の予測との照合

| 項目 | 我々の予測（LOWQ_FEASIBILITY / WP3） | TB39 の実際 | 判定 |
|---|---|---|---|
| 家系 | K1（奇数除数の割り算を桁ごとに戻す）は「死、約 2,600、1 桁 13〜26 Tof」 | 8 ビット根 Q、d = 2Q+1（9 ビット）で非回復型割り算 3 本（DIV1, DIV2, MAIN）、商は剰余の符号に in-place、ROM なし、後半は鏡像。**1 行 8 Tof（順）、8〜9.5（逆）**、C は P28 より −70.9 | **予測が外れた**。K1 の単価を 1.6〜3 倍悲観していた（除数を 9〜10 ビットに縮める発想がなかった） |
| 位相時点の情報の床 | 29〜31 本 | greedy 単射 29（END 開始・初回転とも）、生存 36〜37 | 的中（床に到達） |
| stash | 「HMR 後払い族 s = 7〜11 で Q39〜43 が分岐内」、Q = 32 + s | stash 5 本（根 3 + H1 carry q33 + k 閾値 1）+ 根 4 本（q18〜q21）を END 前後で HMR → 作り直し 15 Tof（3.8/本）→ 直後に Z で払う。s = 7（根 7 ビット）、32 = 27 + 4 + 1 で **Q39 が文字どおり成立** | 機構（R-T5）は的中、単価は予測（E18 の 34.5 T/本、+28〜+132）より 1 桁安い |
| R1 早期 HMR + 区間彩色 | 主な幅のレバー | 幅ステップ 40 → 39（0 Tof）。HMR の遅れは P28 の 1/10（gap 合計 2,149 対 20,956 op） | 的中（TB の T8 + T9 と同じ） |
| R2 HMR 今、fixup 後払い | 使う | 2 clean wire の狭い行: carry を即 HMR、位相負債は undo 行で払う（順 0 CZ、逆 7〜10 CZ + 条件付き CCX 3） | 的中 |
| R3 安い AND は保持せず再計算 | 使う | w25ret（桁 24 を最後の読み出し後に X 測定、w25 = 1 + q21 + q20·w24 を 1 CCX で再構成）、q11 lend | 的中 |
| R4 / R5 | product15 の負債即払い / ROM 再合成 | product も ROM もない | 不適用 |
| 「Q36〜40 はこの族では無理」 | P28 系の結論 | 家系を変えれば Q39 で C も下がる | P28 系に限れば正しかったが、家系変更を見落とした |

教訓: 下界は「家系の中」でしか効かない。LOWQ §3 の家系表で最楽観でも「死」とした行（K1）が勝者だった。単価の見積りは、段の幅（ビット数）を変数として残すべきだった。

### 7.3 レバーの順位

#### M1（Q39 のまま C を下げる）

| 順 | レバー | 価値（単位 / スコア） | 根拠 | 下界・上限 | 手間 |
|---|---|---|---|---|---|
| 1 | **窓幅 L と算術誤差の再配分**（L = 36 → 35、回転 33 → 32） | 回転の課金は LOWQ で L = 35 最適 216.9 対 TB39 の 237.4 → **上限 −20.5 Tof-eq = −800 単位（スコア +0.42 %）**。さらに語が 1 ビット減るので M2 の 1 本にも効く | LOWQ §2（全数: L = 34 から可能、L = 35 で 30 本単射）。TB の `invsqrt_sw_model.py`（T17、`lp_fast` :708）で設計を数秒で価格づけできる | 上限は算術誤差 0 を仮定した値。TB39 の算術誤差が tol をどれだけ使っているか未測定。L = 35 で余りが残らなければ 0 | 小（sw_model を temp copy で回すだけ、半日）。乗れば DIV/MAIN の行数・桁位置の生成器変更が中 |
| 2 | **lend（T5）を他の un-add に広げる** | 1 箇所 ≒ −1 Tof/shot = −39 単位（+0.02 %）。H1 の 1 箇所で実測 −1.125 | S5LEND の実測（63,098.90 → 63,055.04）。`s5_inv_h1end_genpatch.py` の形式。候補は 2 次形式で表せる idle wire を持つ undo ブロック | 箇所ごとに game_price(C+1) − game_price(C) が厳密な上限（T3） | 中（候補探索は自前 sim で全定義域、各 1〜2 h） |
| 3 | **emit 段のつまみ掃引**（`FCGEN` 形、`I39_CAPS`、cfg `sched2`/`h1c`/`rowopt_*`/`ep_*`、q18 program） | 未測定。emit 2 s で toffolis_exp を直接読める | つまみは全部 params に出ている。EA ではなく格子・座標探索で十分な数 | emit の toffolis_exp は post-chain 前の値。post-chain の利得（−22.5）が保たれる保証はない → 上位だけ full build | 小（スクリプト 1 本、数時間）。EA/GPU は使わない |
| 4 | **q33 退役 → 浮いた 1 本を MAIN 行 / undo に渡す**（Q39 のまま） | 推定: undo 行 9.5 → 8〜8.5 Tof × 約 19 行の一部 − q33 再構築 19〜22 → 正味 ±10 程度（不確か） | PROFILE §4.1: q33 は op 6554〜16417 で idle、幅 39 op の 2,882 を覆う | 再構築価格の厳密下界なし（don't-care 3.1 M/2^23 で次数論法が効かない） | 中〜大（H1 の carry を生成器で再 emit） |
| 5 | 角度 LP、post passes（T11/T12） | 0 | TB 角度は LP 最適（evo41、51,917,278 対 51,917,281）、pubpass と T-fold は固定点 | 閉 | — |

#### M2（Q38 / Q37）

| 順 | レバー | 価値 | 根拠 | 下界・上限 | 手間 |
|---|---|---|---|---|---|
| 1 | **Q38: q33 退役 + 残り 423 op（41 クラスタ）の個別処理** | ΔC = 0 なら −1,616.8 単位（スコア +0.87 %）。見積り ΔC +40〜+55 → 分岐 +42.5 に対し**際どい**（ΔC +30 なら −476 単位 = +0.25 %） | q33 1 本で 2,882/3,305 を被覆（rebuild 19〜22 AND、推定）。DIV2 の carry = MAJ(q19,q26,q32) で 1 AND、DIV2_undo の q29 は定数 1 で 0。DIV1/DIV2 の undo 行は順方向より 5〜7 本広い → pebble2 で +0.5/行 × 17 ≒ +8.5（上側）。H1/H1_undo 21 クラスタは低 fan-in 一時値の再計算（q37 = f(q3,q13) など）で +10〜21 | 厳密下界なし。厳密化の道具: T3 `game_price(n, C−1)` で undo ブロックごとの 1 本の価格は**厳密**に出る。q33 の rebuild は SAT（codesat2 / T16 の幅制約テンプレート）で上から締める | 大（emit 側の変更が要る）。まず価格表（小）で go/no-go |
| 2 | **L = 35 による語 1 ビット削減**（M1 #1 と同じ） | M2 #1 の被覆を補助。MAIN 行の幅 39 = 語 20 + 窓 + carry 2 + U 8 + v 7 + k 4 の語側が 1 減る | LOWQ §2（30 本単射） | 算術誤差の余り次第（未測定） | M1 #1 の判定に便乗 |
| 3 | `I39_CAPS` 全段 38 の emit 試験 | どの段が 38 を拒否するかの厳密な地図（コスト 0 の情報） | SURVEY §2c-2（`r64_inv_stack_xcrun.py:30-45`） | — | 小（emit 1 回、数分） |
| 4 | Q37 | 分岐 +87.4 | q33 の後は MAIN/END/MAIN_undo で idle なのは情報を持つ k フラグだけ。行を 1 clean wire（Cuccaro 型、約 17 対 8 Tof/行）にすると約 +9 × 49 行 | **この家系では数え上げで死**（厳密証明ではないが桁が違う）。開くには MAIN 自体で 1 本空く語・U の符号化（w25ret の拡張）が要る | 大、後回し |

### 7.4 公開技法の移植（SURVEY §2b の T 番号）

**invsqrt（優先順）**
1. **T3 undo game 価格関数**（`r32_inv_clean_rp_game.py:241 game_price(n, clean, feed, ccz)`）: ブロックごとの「1 本減らすと何 Tof か」を厳密に出す。M2 の go/no-go の根拠になるので最優先。まずは vendor のまま temp copy で呼び、次に自前で `passes/price_game.py` を書く。
2. **T6 squeeze（affine な idle 値の drop）+ T7 small-function rebuild（≤ 6 入力、1〜2 AND）+ R-T5 の Z 後払い**: 自前コードで `passes/squeeze.py` として書く（設計は TB、実装は我々、クレジット明記）。Q38 の残り 423 op と q33 の処理に直接使う。
3. **T8 relabel（多出力 busy 規則: 出力 0/1、seed 1/2 の 4 モードで 0 のときだけ区間終了）+ T9 HMR 前倒し / X 対除去**: `passes/relabel.py`。我々の `tests/liveness_tb39.py` が測る peak を実際の本数にする段。
4. **T5 lend**: 「2 次形式で表せる idle wire を un-add の間だけ貸す」汎用探索。M1 #2 と M2 #1 の両方の道具。
5. **T17 sw_model**: 設計（L、margin、行数、桁位置）の数秒価格づけ。M1 #1 の判定。
6. **T1 kit（LIFO 割り当て、mirror）/ T2 narrow adder / T4 policy emitter**: 自前の段（`stages/*.generate`）を書くときの設計基準。順方向だけ書けば逆が出る。
7. **T16 幅制約つき min-AND SAT**: q33 rebuild の上からの締め付け（既存 `codesat2.py` に幅テンプレートを足す）。
8. **T24 の 4 モード検査**: `tests/sim.py` / `tests/boundary.py` の既定にする（出力 0/1 の両経路の破綻を防ぐ）。
9. 既に TB39 で固定点のもの（T10 hop、T11 c2/c3、T12 T-fold、T13 split-debt）は新しい設計を作ったときに再適用するだけ。

**DQI（将来の gen_dqi）**
- M0 = TB の chain（kit `kv_unfused5` + `DQI_INT_EXT` 29 モジュール、`tools/sh/dqi_int_zc5b.sh`）で file A を再ビルド。記録は 1 回のみ、約 40 分 2 コア、ulimit -v 16 GB、DQI lock。22 ファイルが numba を import（fallback 未確認）。
- 移植価値の高い技法: **2 パス trace + Belady 追い出し**（`dqi_int_zpk2.py:112, 178`、invsqrt の hold/lend にも転用可）、
  **K(2,n) 共有オペランド GF(8) 積表**（154/224/308 項 対 168/252/336）は我々の GF(2^12) 乗算レバーに関係（flip C コードは未同梱 → 自前 walker）、
  幅適応の形選択（`dqi_dq3_inv24.py`）、呼び出しフレーム LCS による splice 照合（`dqi_int_inv17map3.py`）。

**chem（将来の gen_chem）**
- TB の entry `chem_c3_entry_raw.py`、gauge `lead_gauge.py`、`chem_rk7/wr7_table7c.py` は**未同梱** → 自前で書く必要あり。loader エンジン（`chem_own_engine.py`、行列マトロイド parity）と丸めツールはある。
- almondlabs（Apache-2.0、データのみ）は連続 fit だけで chem −0.022 %（スコア +0.0074 %）。手法文（pool ごとの O(46) gauge + 厳密 Givens L1 掃引 + Hellmann-Feynman VJP の拡張ラグランジュで誤差の余りを使い切る）は numpy/scipy だけで再実装できる。
  part の採用自体は lead の public-sweep 案件（本計画の外）。

### 7.5 次の 3 作業パッケージ（受け入れ試験は公式 verifier `.venv/bin/python tools/local_cv.py <dir> --tasks invsqrt`、dqi.kmb と dfthcsos/ は P28/pf から symlink）

| WP | 内容 | 受け入れ試験 | 時間 | lock |
|---|---|---|---|---|
| **G1 価格表と幅地図**（M2 go/no-go） | (a) `I39_CAPS` を全段 38 にした emit で、拒否する段・タグを列挙。(b) T3 `game_price` で FCGEN の各 undo ブロックの C → C−1 の厳密価格表。(c) q33 rebuild を幅制約 SAT で上から締める（≤ 22 AND を目標）。(d) 合計 ΔC の上限・下限 | 表が PROFILE §4.1 の 41 クラスタ + q33 を全部覆い、各行に「厳密 / 見積り」の印。厳密な下限の合計 > 42.5 なら Q38 を閉じる、上限 < 42.5 なら G3 へ。verifier は使わない（ビルドしない）が、(a) の emit 出力は自前 sim で全定義域正しいこと | 半日 | heavy1（emit は軽い） |
| **G2 自前パスでの置き換え**（squeeze / relabel / R-T5） | T6+T7+T8 を自前 `passes/squeeze.py`, `passes/relabel.py`, `passes/rt5.py` として実装し、TB の幅ステップ（ghost_early + xpair + relabel）を自前パスに差し替えて `--base tb39` をビルド | 公式 PASS、**Q = 39、cost ≤ 63,055.04**（同値または改善）。4 モード全定義域で x 復元・scratch 0・位相一致。`S5LEND=0` 版でも同じく 63,098.90 以下 | 1〜2 日 | heavy1 |
| **G3 M1 掃引と L = 35 判定** | (a) sw_model（temp copy、python -I）で TB39 設計の算術誤差と tol の余りを測り、L = 35（32 回転）が成立するか判定。(b) emit つまみ（FCGEN、cfg sched2/h1c/rowopt_*、q18 program、追加 lend 候補）を `stop_after='emit'` で格子掃引し、上位 5 点だけ full build | 公式 PASS で **Q39 かつ cost < 63,055.04**（1 Tof/shot = −39 単位から採用候補）。default salt に加え multi-salt（AGENTS の規則）で悪化なし。(a) が否なら L = 35 を数値つきで閉じる | 1 日 | heavy1（full build は 1 本ずつ） |

G1 の結果で分岐: Q38 が開いていれば G1 → q33 退役の emit 変更（G4 = M2 本線）、閉じていれば G3 の M1 に集中。

## 8. G1–G3 結果（2026-11-21）
- **G1 Q38: no-go（証明ではない）**。厳密下限は合計 +5 のみ、最良見積り ≥ +77、分岐 +42.5。H1/MAIN2/END が cap 38 を拒否。q33 = H1 carry（T0 ビット）の再構築は ≥5 AND（厳密）・見積り ≥55。q33 を 25 Tof 未満で作り直せれば再開。
- **G2: 自前パス**（passes/kops, hmr_early, xpair, relabel, smallfn, squeeze, rt5, width_step）で TB の 40→39 幅ステップを byte 一致で再現（c639a045）。`--own-width-step`。後段パスでは Q38 不可（3671 個の relief op のうち 1933 個が未被覆）。全定義域 4 モード同値テスト tests/equiv4.py。
- **G3: L=35 は閉鎖**（q26 を外した厳密 LP の margin −0.077 tol）。TB の角度はすでに LP 最適。emit つまみ約 120 通りで、位相関数を保ったまま下がるものなし。cap 40 は −20.26 Tof ＝ 39 本目の線の値段。
- **chem**: almondlabs（Apache-2.0）+ **自前の厳密 Givens L1 ゲージ掃引**で −232.7 単位 → 255,327,556.618。DQI: arsen123 の measure-first 6 箇所（−6 T、厳密な恒等式）。→ **P30 CV 31.68179**。

## 9. 賞の規則への対応と「検査ビット型の控え」（2026-11-21）

規則の原文と確認リスト: `docs/PRIZE_RULES.md`。賞の対象は生成コードから作った提出物（B7a）。後処理の扱いは未回答（756131 #3557247）。

| 課題 | 生成コード | 状態 |
|---|---|---|
| invsqrt | `gen_invsqrt --base tb39`（ThemBones ソースから c639a045 を 1 バイトも違わず再生成） | 適格 |
| DQI | `src/gen_dqi`（ticket 859ff092 → file A 2c043a9a → 自前 measure_first → 52ba9691、P30 と 1 バイトも違わない） | **不適格のまま**: file A を作る ThemBones の手順が、公開されていない 7 つの入力を読む（`build/gen/gen-dqi/NOTES.md`）。代わりの経路は、Syed v12 の DQI をソースから作り、そこに自前の変換をかけること（未評価） |
| chem | `src/gen_chem`（自前の閉形式モデル + AL 再フィット + Givens gauge）。255,316,837.9（P30 より −10,718.7）。npz sha 7c5cfabc | 一部適格: 重みは自前計算だが、初期値は ThemBones の公開重み。15 個のローダは固定の公開回路で、語から再コンパイルしていない |

検査ビット型の控え（invsqrt Q38）: **成立しない**（`build/gen/syndrome/NOTES.md`、独立確認済み）。
- q33 はアイドル区間の両端で、他の生きている線から完全に決まる（追加情報 0 bit）。1 bit のシンドロームを置いても線は減らない。減らす唯一の形は「1 本で 2 つの値を代わりに持つ」こと。
- 調べた組み合わせ: フラグ k3 / k2 と組む案、4 フラグ + q33 を 4 線に収める案（情報量だけなら足りる）、他の全線との XOR、END 区間の根ビット。どれも復号に 13〜27 線の関数が必要で、q33 を作り直すより安くならない。4 フラグを 3 線に収めるのは厳密に不可能（11 通りの k をとるクラスが 2 つある）。
- 費用の見積り: DIV +12、q33 の作り直し ≥55（推定）、H1 +10〜21 で、合計 ≥77。損益分岐の +42.5 を超える。厳密に証明できている下界は q33 の作り直し ≥5 AND だけなので、この閉鎖は推定に基づく。
- 残っている道: H1 が下位部分 L を、MAIN で壊されない形で保持する別設計。q33 の作り直し費用の厳密な下界。
- 再現確認: env -i で作業場所を分けて作り直した結果、npz sha 7c5cfabc がビット単位で一致（44 分、4 スレッド）。

## 10. 賞に適格な DQI と自前の角度回路コンパイラ（2026-11-21）

| 部品 | 生成コード | 費用 | P30 との差 |
|---|---|---|---|
| DQI | `gen_dqi.build --base syed`（Syed v12 build.sh → ThemBones の保持処理（shade012 の起動スクリプト経由）→ 自前 leaf19 99 箇所） sha a69eb953 Q889 | 3.60338e11（誤り 0。salt 1 で誤り 1） | +8.32 %。ポートフォリオは 30.849（−2.63 %） |
| chem ローダ | `gen_chem/loader_compile.py`（語だけから組み立てる。決定的） 3709 Tof/pass | 264,515,390 | +3.60 %（全ローダで +13〜18 AND）。混成案で採れるローダは 0 |

- DQI の差 38.7k Tof/shot のうち 85 % は誤り位置の抽出段（atakanaldemir の復号器設計と ThemBones の追加モジュール）。後処理では埋まらず、自前の抽出段が必要。
- ローダの差は、項の組（ペア）の作り方の差。組がすべて揃うような関係式の選び方（厳密なペアリング判定、lmp.c）が次の手。
- 自前の重みの出発点（最小二乗）: err1 41 で、再フィットから回復しない。不採用。
- leaf19 の R 判定を depth 0 に限定するよう修正した（出力は変わらない）。leaf19 の部品テンプレートは manwithacat の HW-31（Apache-2.0）から取ったもの。

## 11. P31 基準での適格版の状況（2026-11-22）

| 部品 | 生成コード | 費用 | P31 との差 |
|---|---|---|---|
| DQI | `gen_dqi.build --base mliston`（mliston の生成器 → 自前 leaf19 4 箇所 + measure_first 1 箇所） db78cc48 Q889 | 3.13731e11（default と salt 1–3 で誤り 0） | +2.85 %（ポートフォリオ 32.826） |
| DQI 厳格版 | 上の構成から、Syed v13 の回路を解読して得た J_A/J_B 表を除いたもの。83ce9189 | 3.14168e11（salt 1 と 3 で誤り 1） | +2.99 % |
| chem ローダ | `gen_chem --loaders dziy`（ThemBones の方式を dziy が整備したもの。語から組み立てる） 3493 Tof/pass。dead23 の連鎖を足すと 3487 | 256,258,490（3487 では 256,030,468） | +1.78 %（+1.69 %） |
| invsqrt Q37 | eaafcc6a は blob。公開されている生成ソースがない | — | 自前の改良は全レバーで負または最適（`build/gen/p31-inv-audit/NOTES.md`） |

- mliston の入力の出どころについての注意: pairex_21990.json は時間制限つき探索の結果で、kit からは再生成できない（回路ではなくデータ）。J_A/J_B 表も同じ種類の注意が要る。
- chem の語と重みは、まだ公開データ（goodpjw2008）。maoxin のローダが安いのは、組み方ではなく、積を作る仕組みそのものが違うため（混合キャッシュと、rank 6〜8 の積）。
- 全部を適格にした組（invsqrt TB39 63,055、DQI mliston、chem dziy）の見積り: 約 32.27（P31 より −2.6 %）。

## 12. Eq. 72（XOR）に合格する化学（2026-11-23）

- 不合格の原因: 競争力のある角度回路はどれも、前の語を z_j5⊕z_j6 の 5 本の線を通してだけ読んでいる。この 5 本は、鎖の上では番地の 2 次の関数に等しい。番地だけから作り直すと、1 本あたり +1 AND。ただし、同時に保持する番地関数が 93 本までという上限（128 − 35 の語ビット）があり、P32 の計画は 98 本を必要とするので入らない。
- f2（`build/gen/xor-dziy/f2`）: 3,579 T/pass。化学 259,526,349（+3.36 %）、スコア 32.80693（−1.10 %）。FULL_XOR_OK、PROVEN 15/15。P32X として staged（予備）。
- 自前のコンパイラ b3: 3,701 T/pass（+5.2 %）。道具: `src/gen_chem/dewire.py`、`xor_family.py`、`loader_compile.py --address-only --row76 span`。
- 残る伸びしろ: 93 本の上限に収まる maoxin 級のエンジン（約 −160 T/pass、スコア +0.8 %）。下位ビットの境界が少ない表の再フィット。
- 11/23 追記（93 本の上限内での削減）: `src/gen_chem/retime38.py`（maoxin の 30 出力の計画を 3|8 分割で読み直し、窓を 3 次元小さくして番地だけの形にする）で、k1/5/7/11 を 268 → 246 に下げた。合計 3,491 T/pass、化学 256,182,035、CV 32.94907。P32X を更新（PROVEN 15/15、FULL_XOR_OK）。
  - 他の手: cap_pebble（線を誤りとして追跡）は 258 で、retime38 に劣る。表の側（cap-table）は、自由な選択がどれも成り立たないことを証明または厳密な数え上げで確認し、有償の変更は損益分岐の 10 倍以上の費用になる。
  - 残り: 自前の 3|8 積エンジン（自由度による下界は 1 枠 241〜243）。24 / 23 出力の枠は推定で閉鎖。

## 13. P32X 基準での 3 本の作業（2026-11-24）

- 公開スイープ（`build/evo43/public-sweep/NOTES.md`）:
  - 新しい XOR 合格の角度回路はない。invsqrt も今のより良いものはない。
  - DQI の 6f78ecdd（goodpjw v12、厳密ではない書き換えを 10 箇所）は、同じ乱数の種で −0.003 %。ただし既定の採点用乱数では誤りが 4 つ出る（当たり外れ）。
  - 化学は prvsiyan の重みを移植して −2.79 単位。合計 +0.001 % で、提出の基準（0.01 %）に届かないため staged しない。
  - 主催者は 11/19（756131）以降、何も回答していない。
- 自前の化学エンジン（`src/gen_chem/engine38.py`）: 30 出力の枠で 269〜272（P32X は 246、b3 は 268）。自前だけで組んだ組は 3,724 T/pass、+3.46 %。差の内訳: 小さな窓での 2-AND カット（13）、終わりの一時線（11〜14）、積が 1 つ余分。次の手は MinRank 型の双線形ソルバ。
- Q37 invsqrt の解読（`tools/inv_decode`）: 段の表を作った（NORM 47、ROOT8 43、ROOT 拡張 59、MID 262、MAIN 200、TAIL 4、PHASE 108、undo）。H1 がなく、出力語は 25 線。ただし系統の判定（FC 系か Syed 系か）は確認担当に否定された。NORM / CENTRE の状態は P28 にも含まれるため、どちらとも決められない。MID、被除数の入れ方、MAIN の undo はまだ解読していない。生成器はまだない。

## 14. 自前エンジン v3 と Q37 の解読（2026-11-24）

- engine38 `--v3`（`csrc/cutsearch2.c` による厳密な単一 AND カットの探索、終端のアンカー解放、適応的な初期の積）の結果:
  - 配線つきの枠 k3/4/6/9/12 が 227、k10 が 226（P32X は 228）。
  - 30 出力の枠は 249（P32X は 246）。積が 97 個あり、アンカーの圧迫が 3。
  - 混成の組は 3,484 T/pass、化学 255,916,010.3。**P33X** として staged（CV 32.96048）。
- Q37 invsqrt の解読（`tools/inv_decode/lineage.py`、全入力で再確認）:
  - 前半の NORM と ROOT は Syed / P28 系統（P28 だけにある値が 638 個）。中間（MID、MAIN、PHASE、undo）は新しい設計。
  - MAIN は d9 = 2·isqrt(n>>4)+1 による非回復型の割り算。
  - MID は q1 = floor(2^14 z) と、N ≈ 2^35(1 − z + z²) を作る（ゲート単位の方式はまだ解読していない）。
  - MAIN の undo は、Y から N を掛け戻して作り直している。
- 根を長くして H1 をなくす案: m=7 では成り立たず、m=8 では成り立つ。ただし線の数は減らないので、Q38 にはならない（線の数え上げによる判定で、暫定）。
- 生成器づくりの次の順番: 自前の MAIN → MID-a → MID-b → PHASE（rotmap + angle_lp）、NORM と ROOT14 は P28 の replay ブロック。目標は 37 本で公式の検証を通すこと。

## 15. 2026-11-24 夜

- chem-v4: カットの全探索に上限 2^(g−1) を入れた（超平面に必ず交わることを証明済み）。k2 と k9 が 226 になり、合計 3,481 T/pass。**P34X** として staged（CV 32.96538）。
  - k3/4/6/12 は、種 0〜2 の範囲では単一 AND のカットが存在しない（その種ごとの証明）。
  - 30 出力の枠は数え上げの下界で閉鎖（248 未満にはならない）。4|7 分割では 25 出力の枠の下界が 218 だが、実際にはまず届かない。
- Q37 の自前生成器（`src/gen_invsqrt/q37`）: NORM 84、ROOT9+CENTRE 54、ROOT14 150、MAIN 335（p=11、37 線）を全入力で確認した。
  - 本数を決めているのは MAIN の精度。丸めた割る数を使う末尾の行では誤差が −3.6〜+4.3 tol になり、正確な末尾なら ±0.74 tol。37 本にするには、末尾を正確にするか、PHASE で補正する必要がある。
  - Q38（p=10）は ±1.97 tol で通らない。Q37 の損益分岐は C < 1,702。
- スイープ 44: DQI の dbb2ada3（厳密でない書き換え、ライセンス欄が other）は −0.003 % だが採用しない。重みの移植は −2.8 単位。主催者の回答はなし。`tools/chem/weight_graft.py` を追加。
