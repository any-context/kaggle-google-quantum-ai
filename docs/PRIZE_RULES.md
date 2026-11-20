# 賞の規則と提出要件（原文引用つき）

作成日 2026-11-21（UTC）。競技 "Google Quantum AI — Verifiable Quantum Circuit Compilation"。

この文書は、賞の対象になる条件を原文のまま引用して整理し、最後にこのリポジトリ用の点検表を置く。

- 引用は英語の原文のまま載せる。日本語は要約と解釈で、**解釈**と書いた部分は公式の回答ではない。
- 出典は Kaggle CLI 2.2.5 で 2026-11-21 に取得した。
  - 規則と概要のページは `kaggle competitions pages <comp> list <comp> --content --page-name <page>` で取った。
  - 議論は `tools/fetch_discussions.py` で取った（120 件、最終取得 2026-11-21）。
  - 論文は `data/verifiable_circuit_compilation.pdf`（arXiv:2610.23832v2）。
- 取得した原文の控えと SHA-256 は `build/gen/rule-text/` にある（`pages/*.txt`、`paper.txt`、`SHA256SUMS`）。
- CLI の議論データでは投稿者名が空になる。そのため「ホスト回答」は、本文の内容と、他の参加者がそれをホスト回答として引用していることから判断した。

リンク

- 規則: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules
- 概要（Prizes / Timeline / Evaluation）: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview
- 議論 756131: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/756131
- 議論 752010: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/752010
- 議論 752085: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/752085
- 議論 760066: https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/760066
- 優勝コードの文書化指針（規則 B7 からのリンク）: https://www.kaggle.com/WinningModelDocumentationGuidelines

---

## 0. 結論（先に要点）

| 問い | 答え | 根拠 |
|---|---|---|
| 賞の対象は、最後に渡すコードで生成したものでなければならないか | **はい。** 提出物の kmb/kmx ファイル全体を生成するロジックが要る。公開されている kmb/kmx を入力にとって最適化をかけたものは対象外 | ホスト回答 756131 #3557120、752010 #3545855、規則 B5・B7 |
| 公開されている Apache-2.0 の生成器コードを使ってよいか | **使ってよいと読める**（ただしホストの明示はない）。Kaggle 運営は、Apache 2.0 で完全に再現できる生成器の公開（752757）を良い例として挙げている。ライセンスの系譜を確認できることが条件 | 752010 #3545851、規則 B5a・C14a |
| のぞき穴最適化やゲージ掃引などの後処理パスは、コードであれば許されるか | **解釈:** 自前の生成器の出力に続けて動くパイプラインの一部なら許される。公開回路を入力にとる場合は許されない。パスを別モジュールにしてよいか、参照生成器から始めてよいかという質問（756131 #3557247）にはまだ回答がない | 756131 #3557120 |
| 何を渡すか | ①生成に使ったソースコード（学習コードと推論コードを含む）②Apache 2.0 のライセンス ③必要な資源と計算環境の説明 ④手法の説明（読めば再現できる程度）⑤完全な再現手順のあるリポジトリへのリンク ⑥受賞の書類 | 規則 B5a・B5c・B7a・C9d |
| 締切 | 最終提出 **2027-01-20 23:59 UTC**。最終提出は最大 2 件を選べる。コードと文書は受賞の通知を受けてから渡す（応答は 1 週間以内、是正は 1 週間以内、書類は 2 週間以内） | Timeline、規則 B2b・C8b・C9b・C9d |
| 3 つの課題すべてに適用されるか | **はい。** "applies for all benchmarks and all prizes"。単一課題賞も追加賞も同じ要件 | 752010 #3545855、Prizes ページ |

---

## 1. ホストの見解（議論から）

### 1.1 議論 756131 — 生成ロジックを必須とする規則（2026-11-19、ホスト回答）

https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/756131#3557120

> As mentioned before, to be eligible for prizes, the submission must contain the logic that generates the entire kmb / kmx submission file. Submissions which take a public kmx / kmb file as input and perform further optimizations on top of it would not be eligible.

- 「提出ファイル全体」を生成するロジックが要る。公開されている kmb/kmx を入力にとって最適化したものは対象外。
- 冒頭の "As mentioned before" は、下の 752010 の回答を指すと読める。

同じスレッドで 2026-11-20 に出た追加質問（**未回答**、#3557247）。

> Suppose we run the official reference generator to produce the initial circuit, then apply our own optimization passes f1 through fn in a fixed order. Would an entry-point script that runs the reference generator and applies those passes, together with their source code and any required configuration or seeds, satisfy the rule? Can the passes live in separate modules, or does the complete pipeline need to be in one file or notebook?
> It would also help to confirm whether calling the official reference generator is allowed, and whether the pipeline may write intermediate KMB/KMX files that it generates itself.

この質問は次の点を尋ねている。いずれもまだ回答がない。

- 参照生成器と自前パスを順に動かす入口スクリプトで足りるか
- パスを別モジュールに分けてよいか
- 自前で生成した中間の kmb/kmx を書き出してよいか

スレッドの元の質問は、jday96314 の DQI 復号器（ライセンスのないリポジトリ）を元にした系譜についてだった。

- jday96314 本人の回答（#3550783）: "I believe the public reimplmentations are fine to use/relicense as Apache 2.0."
- 元のリポジトリは Apache 2.0 で再公開された（#3552625）: "Done: https://github.com/jday96314/QuantumAI-archive"

### 1.2 議論 752010 — 生成器を必須とする規則、全課題と全賞に適用（2026-10-27）

Kaggle 運営（María）の回答（#3545851）。

> As a general best practice in the meantime, prize-winning submissions are expected to include the complete code and generators needed to reproduce the submitted circuits and verify their open-source license lineage (such as the fully reproducible Apache 2.0 generator releases shared in Topic 752757 ). If an upstream notebook has been removed and you cannot verify its original license or reproduce how the compiled artifact was generated, relying on that unverified artifact carries a risk during winner verification.

その 11 分後のホスト回答（#3545855）。755488 では "the hosts confirmed" として引用されている。

> For prize eligibility, a circuit generator that produces the exact circuits must be provided. The requirement applies for all benchmarks and all prizes.

- 「まさにその回路」を出す生成器が要る。**全課題（invsqrt、dqi、dfthcsos）と全賞**に適用される。
- 元の質問は「単一課題賞では、選んだ提出物の 3 部品すべてに適用されるのか、勝った課題だけか」を尋ねていた。この回答は**すべて**と読むのが安全。

同じスレッドで**まだ回答がない**質問がある。化学についての #3548284 と #3555775 は、学習で得た表（U、W、H2_I）を固定の入力にしてよいかを尋ねている。

> is it enough to deliver the circuit generator together with the pinned trained table as its input (plus the training code and settings), even if re-running the training does not reproduce the table bit for bit? Or must the training itself regenerate the exact table?

### 1.3 議論 752085 — 賞を辞退する場合と外部ツール（2026-10-27、Kaggle 運営 María）

> The Winner License and source-code delivery obligations (delivering the code and methodology used to generate your circuits under Apache 2.0) apply only to prize winners as a condition of receiving a prize after the competition closes on January 20, 2027. If a team finishes in a prize position and chooses to decline the prize, they are not required to open-source their solution under the Winner License, and compliant teams are not removed from the leaderboard simply for declining a prize.

> any external tools or software used to generate a submission must comply with the External Data & Tools rules (meaning they must be publicly and reasonably accessible to all participants). Submissions generated using private, closed-source proprietary software that other participants cannot access are not eligible for the leaderboard.

- コードを渡す義務は、**賞を受け取る条件**として競技の終了（2027-01-20）後に生じる。
- 生成に使う外部ツールは、全員が妥当な条件で使えるものでなければならない。

### 1.4 議論 760066 — 中間賞（2026-11-20、Kaggle 運営）

> The notebook must be made public by 11:59pm UTC on Nov 20 to be eligible. Your Option 2 is correct, and the award will go to the highest scoring public notebook published at the deadline.

中間賞はすでに終わった（2026-11-20）。今後かかわるのは最長首位賞、順位賞、単一課題賞の 3 つ。

### 1.5 その他、まだ回答がないもの（要件に影響するもの）

- 755488 と 753316: 公開回路を固定の入力にとる生成器は対象になるか。756131 で実質「否」と答えられた。
- 755427、757522、755302: 最終評価は公開検証器だけで行うのか、追加の検査があるのか。
  - 化学の ANGLE で到達可能な状態だけを満たせばよいのか。
  - 入力に依存する R を使ってよいのか。
- 755996: 受賞の手続きを日本から遠隔で済ませられるか。

---

## 2. 競技規則（rules ページ、原文）

https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules

### 2.1 冒頭

> **WINNER LICENSE TYPE:** Apache 2.0
>
> **DATA ACCESS AND USE:** Apache 2.0

### 2.2 B2 提出の上限

> a. You may submit a maximum of five (5) Submissions per day.
>
> b. You may select up to two (2) Final Submissions (as defined below) for judging.

C18 定義:

> "Final Submission" is the Submission selected by the user, or automatically selected by Kaggle in the event not selected by the user, that is/are used for final placement on the competition leaderboard.

### 2.3 B5 受賞者のライセンス

> **Open Source**: You hereby license and will license your winning Submission and the source code used to generate the Submission under Open Source License Apache 2.0. In the event that input data or pretrained models with an incompatible license are used to generate your winning solution, you do not need to grant an open source license in the preceding sentence for that data and/or model(s).

> c. You may be required by the Sponsor to provide a detailed description of how the winning Submission was generated, to the Competition Sponsor's specifications, as outlined in Section B(7) (*Winners' Obligations*). This may include a detailed description of methodology, where one must be able to reproduce the approach by reading the description, and includes a detailed explanation of the architecture, preprocessing, loss function, training details, hyper-parameters, etc. The description should also include a link to a code repository with complete and detailed instructions so that the results obtained can be reproduced.

### 2.4 B6 外部データとツール（抜粋）

> a. ... you may use data other than the Competition Data ("**External Data**") to develop and test your Submissions. However, you will ensure the External Data is either publicly available and equally accessible to use by all Participants of the Competition for purposes of the competition at no cost to the other Participants, or satisfies the Reasonableness Standard ...

> c. i. Individual Participants and Teams may use automated machine learning tool(s) ("**AMLT**") ... to create a Submission, provided that the Participant or Team ensures that they have an appropriate license to the AMLT such that they are able to comply with the Competition Rules.

### 2.5 B7 受賞者の義務

> a. As a condition to being awarded a Prize, a Prize winner must fulfill the following obligations:
>
> i. Deliver to the Competition Sponsor the final model's software code as used to generate the winning Submission and associated documentation. The delivered software code should follow [these documentation guidelines](https://www.kaggle.com/WinningModelDocumentationGuidelines), must be capable of generating the winning Submission, and contain a description of resources required to build and/or run the executable code successfully. For avoidance of doubt, delivered software code should include training code, inference code, and a description of the required computational environment.

> b. Grant to the Competition Sponsor the license to the winning Submission stated in the Competition Specific Rules above, and represent that you have the unrestricted right to grant that license;
>
> c. Sign and return all Prize acceptance documents as may be required by Competition Sponsor or Kaggle, including without limitation: (a) eligibility certifications; (b) licenses, releases and other agreements required under the Rules; and (c) U.S. tax forms (such as IRS Form W-9 if U.S. resident, IRS Form W-8BEN if foreign resident, or future equivalents).

### 2.6 C6 提出コードの要件

> a. Private Code Sharing. ... during the Competition Period, you are not allowed to privately share source or executable code developed in connection with or based upon the Competition Data or other source or executable code relevant to the Competition ("**Competition Code**"). This prohibition includes sharing Competition Code between separate Teams, unless a Team merger occurs.

> b. Open Source. You hereby license your Submission and the source code used to generate the Submission under the Open Source Initiative license presented on the Competition Website ... that in no event limits commercial use of such code or model containing or depending on such code.

### 2.7 C7 勝者の決め方

> The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules.

### 2.8 C8 通知、C9 賞の手続き（期限）

> C8 b. If a potential winner (i) does not respond to the notification attempt within one (1) week from the first notification attempt or (ii) notifies Kaggle within one week after the Final Submission Deadline that the potential winner does not want to be nominated as a winner or does not want to receive a Prize, then, in each case (i) and (ii) such potential winner will not receive any Prize ...

> C9 b. All Prizes are subject to Competition Sponsor's review and verification of the Participant's eligibility and compliance with these Rules, and the compliance of the winning Submissions with the Submissions Requirements. In the event that the Submission demonstrates non-compliance with these Competition Rules, Competition Sponsor may at its discretion take either of the following actions: (i) disqualify the Submission(s); or (ii) require the potential winner to remediate within one week after notice all issues identified in the Submission(s) (including, without limitation, the resolution of license conflicts, the fulfillment of all obligations required by software licenses, and the removal of any software that violates the software restrictions).

> C9 d. Potential winners must return all required Prize acceptance documents within two (2) weeks following notification of such required documents, or such potential winner will be deemed to have forfeited the prize and another potential winner will be selected.

### 2.9 C14 保証（公開コードを使うときの論点）

> a. You warrant that your Submission is your own original work and, as such, you are the sole and exclusive owner and rights holder of the Submission, and you have the right to make the Submission and grant all required licenses. You agree not to make any Submission that: (i) infringes any third party proprietary rights, intellectual property rights, ... including without limitation, copyright, ...

**解釈:** この条文は字義どおりには「自分の作品」を求めている。ただし Kaggle 運営は、Apache 2.0 で完全に再現できる生成器の公開（752757）を良い例として挙げている（752010 #3545851）。そのため、Apache-2.0 のコードを LICENSE と NOTICE を残し、クレジットを明記して使うことは容認されていると読める。ホストが一行で確認した回答はない（756131 #3552646 がその確認を求めたが、来たのは §1.1 の回答だけだった）。

---

## 3. 概要ページ（Prizes / Timeline / Evaluation、原文）

### 3.1 Prizes

> ## Leaderboard Prizes
> - 1st Place: $50,000 / 2nd Place: $25,000 / 3rd Place: $10,000 / 4th Place: $5,000 / 5th Place: $5,000 / 6th Place: $5,000（原文は 1 行ずつの箇条書き）
>
> ## Additional Prizes: $50,000
> - Mid-Competition Milestone Prize: $10,000
> - Longest Leader Prize: $10,000
> - Single Task Performance Prizes: $30,000
>
> For each additional prize, the winning notebooks or submissions need to adhere to the same requirements and restrictions regarding licensing, reproducibility, and documentation to which the winning Submission is subject (see Competition Rules).

> ## Longest Leader Prize
> Awarded to the team whose notebook(s) generates the best scoring submission on the leaderboard for the longest period of time between the competition start date and January 4th, 2027. The notebook(s) and any datasets used must be made publicly available at latest at January 4th, 2027 11:59 PM UTC and kept public until the end of the competition.

> ## Single Task Performance Prizes
> For each of the three tasks (combinatorial optimization, chemistry, and fusion), the selected submission with the best score for that specific task will receive a $10,000 prize.

- 単一課題賞は「**選んだ**提出物」（最終提出に選んだ 2 件）の中で、課題ごとに最も良いものに与えられる。
- 752010 の回答により、その提出物の 3 部品すべてに生成器が必要と読むのが安全。

### 3.2 Timeline

> * **October 22, 2026** - Start Date.
> * **November 20, 2026** - Mid-Competition Milestone Prize. ...
> * **January 4, 2027** - Longest Leader Prize. The leaderboard period this prize counts ends, and the qualifying notebooks and any datasets they use must be public by this deadline.
> * **January 13, 2027** - Entry Deadline. ...
> * **January 13, 2027** - Team Merger Deadline. ...
> * **January 20, 2027** - Final Submission Deadline.
>
> All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted.

`kaggle competitions list` で見た締切も `2027-01-20 23:59:00` だった。

### 3.3 Evaluation（提出物の形）

> You must submit a zip archive containing the following files:
> - `invsqrt.kmb` or `invsqrt.kmx`
> - `dqi.kmb` or `dqi.kmx`
> - a folder named `dfthcsos` containing the circuits `angle_k_0`, `angle_k_1`, … `angle_k_<n-1>`, ... each as `.kmb` or `.kmx`, plus `submission.npz` holding the factorization (`U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`) and the Givens tree (`tree_edges`).

**解釈:** 化学の angle_k は kmb/kmx なので、生成ロジックが必要（§1.1）。npz（分解の表）は回路ではない。学習済みの表を固定の入力にしてよいかは**未回答**（§1.2）。安全側に立つなら、学習コード、設定、乱数の種も渡す（B7a の "training code"）。

### 3.4 Data タブ

> Tests are seeded from your submission's hash plus a secret salt, so any change to a circuit gets fresh tests (paper §II.C).

---

## 4. 論文（data/verifiable_circuit_compilation.pdf、arXiv:2610.23832v2）

論文には賞の資格を定める条文はない。関係する記述は次の 3 か所。

- §III 冒頭:

  > For each benchmark, we commit to our best internal run via its SHA-256 hash and will release our full solutions at the end of the competition. With a $150,000 prize pool, we welcome anyone interested in AI-driven optimization ...

- §II.C（private salt）:

  > the circuit's SHA-256 digest with a private salt to derive the generator seed so that participants cannot perform seed grinding by repeatedly adding no-op instructions ...

- Outlook（将来の方向として。今回の規則ではない）:

  > submissions could pair a circuit generator with a proof of its correctness and cost.

**解釈:** 最終評価は private salt で行われる。そのため DQI のチケット（INFO_TAG を変えて引き直したもの）が公開リーダーボードで当たりを引いても、private の得点には効かない（`notes/GEN_PUBLIC_SURVEY.md` の記述と一致）。

---

## 5. 問いごとの答え（詳しく）

1. **最後に渡すコードが生成したものでなければならないか。** はい。
   - B7a は "must be capable of generating the winning Submission" と定め、ホストは "logic that generates the entire kmb / kmx submission file" と答えている。
   - **バイト単位で同じ**出力が要ると読む。752010 は "produces the exact circuits" と言っている。
   - 公開されている kmb/kmx（チケットや、base85 で埋め込まれたローダーを含む）を入力にとる工程が一つでもあれば対象外になる。
2. **公開されている Apache-2.0 の生成器コードを使ってよいか。** 運用上は可と読める。条件は次のとおり。
   - ライセンスの系譜を示せること（LICENSE と NOTICE を残し、作者をクレジットし、ソースの SHA-256 を記録する）。
   - 依存するコードも入手できること。
   - ライセンスのない上流は避ける。jday96314 の系譜は QuantumAI-archive が Apache 2.0 で再公開されて解決した。
   - C14a の「自分の作品」との関係はホストが明示していない。そのため、自前の工程（パスや掃引）を**ソースとして**足しておくと説明しやすい。
3. **後処理パス（のぞき穴最適化、ゲージ、HMR の前倒し、測定を先にする書き換えなど）は許されるか。** 条件つきで可（**解釈**）。
   - 生成器の出力を同じパイプラインの中で受け取って動くなら、「ファイル全体を生成するロジック」の一部になる。
   - 公開 kmb を読み込んで動かすと、同じパスでも対象外になる。
   - パスを別モジュールにしてよいか、中間ファイルを書いてよいか（756131 #3557247）は**未回答**。安全策として、入口スクリプトを一つにし、そこから全工程を決まった順に動かし、中間ファイルはすべて自前で作る。
4. **何を渡すか**（B5c と B7a）:
   - 生成コード（学習コードと推論コードを含む）。Apache 2.0 で使用許諾する。
   - ビルドと実行に必要な資源の説明（CPU、RAM、時間）と計算環境（Python、kickmix のビルド、依存パッケージ）。
   - 手法の説明（読めば再現できる程度）と、詳しい再現手順のあるコードリポジトリへのリンク。
   - Kaggle の WinningModelDocumentationGuidelines に従う。
   - 受賞の書類（資格の証明、ライセンス、税の様式。日本居住者は W-8BEN）。
5. **締切**:
   - 最終提出と最終提出 2 件の選択: 2027-01-20 23:59 UTC。
   - 最長首位賞のノートブック公開: 2027-01-04 23:59 UTC。
   - 参加とチーム統合: 2027-01-13 23:59 UTC。
   - コードの引き渡し: 競技の終了後、受賞の通知メールに応じて行う（応答は 1 週間以内、是正の要求には 1 週間以内、書類は 2 週間以内）。
   - 辞退する場合は、最終提出の締切から 1 週間以内に連絡する。
6. **3 課題すべてに適用されるか。** はい（"all benchmarks and all prizes"）。追加賞も同じ要件（Prizes ページ）。

---

## 6. このリポジトリの点検表（P30 = `build/sub/P30/pf` を基準、2026-11-21 時点）

凡例: [x] 満たしている、[ ] 未対応、[?] 規則が未確定。

### 6.1 invsqrt（c639a045、TB39、63,055.04、Q39）

- [x] 生成器から作れる。`python -m gen_invsqrt.build --base tb39`（`src/gen_invsqrt/base_tb39.py`）で、取り込み済みの ThemBones Family-C ソースから c639a045 がバイト単位で同じに出る（約 150 秒）。
  - `--own-width-step --own-squeeze` で自前のパスに置き換えても同じバイトになる（G2）。
- [x] 取り込んだソースに LICENSE と NOTICE がある（`build/gen/vendor/thembones_inv/gen/LICENSE`、`set_meta/NOTICE`）。取り込み時の SHA256 は `build/gen/vendor/MANIFEST.sha256`。
- [ ] 取り込んだ生成器を `build/` の外の、追跡されるパスに置く。今は `build/` が `.gitignore` の対象なので、引き渡し用のリポジトリに入らない。
- [ ] 入口スクリプト 1 本で `invsqrt.kmb` を出し、SHA-256 を照合する。
- [x] replay 系（M0a、`--stage all=replay`）とスプライスパッチは**対象外**。提出の経路で使っていないことを確かめる。

### 6.2 DQI（52ba9691）

- [ ] **今は対象外。** 52ba9691 は、ThemBones のチケット r46zd20Aa（既存の kmb）に `tools/dqi_measure_first.py apply IN OUT` をかけて作った。これは「公開 kmb を入力にとる最適化」に当たる。
- [ ] gen_dqi を作る。ThemBones の連鎖（kit `kv_unfused5` と 29 個の `DQI_INT_EXT` モジュール、`tools/sh/dqi_int_zc5b.sh`）で file A（2c043a9a）を**再構築**する（約 40 分、2 コア、`ulimit -v 16777216`、DQI のロックの下で）。
  - 続けて、同じパイプラインの中で INFO_TAG を引き直し（`tools/midprize_nb_reroll.py`）、自前の measure-first パスをかける。
  - 出力が 52ba9691 とバイト単位で同じになることを確かめる。
- [?] INFO_TAG の引き直しは得点に効かない（private salt）。それでも「まさにその回路」を出すために、パイプラインに含めておく。
- [x] jday96314 の系譜: 元のリポジトリは Apache 2.0 で再公開された（https://github.com/jday96314/QuantumAI-archive）。クレジットに書く。
- [ ] arsen123、manwithacat、Kirill Tymchishin、hosen42（measure-first の考え）を NOTICE とクレジットに書く。

### 6.3 化学 dfthcsos（almondlabs と自前の Givens L1 ゲージ掃引、npz a3590a30）

- [ ] **今は対象外のおそれが大きい。**
  - `tools/chem/materialize_almond.py` は、ノートブックに埋め込まれた base85 のローダー kmb（3 本）を展開し、TB の dfthcsos ディレクトリ（既存の kmb）にかぶせている。どちらも公開回路を入力にしている。
- [ ] ANGLE ローダーをすべて生成器から出す。公開されているローダーエンジンと丸めツールを使うか、自前で書く。ThemBones の入口スクリプト、チャネルゲージ、表の丸めは公開されていない（`notes/GEN_PUBLIC_SURVEY.md`）。
- [?] 分解の表（W、H2_I、U など）を固定の入力にしてよいかは未回答（752010 #3548284 と #3555775）。安全策として次のものを渡す。
  - 表を作る学習（または当てはめ）のコード、設定、乱数の種
  - `tools/chem/givens_sweep.py`（自前、決定的）
  - 固定した入力表の SHA-256
- [ ] almondlabs（Apache-2.0）の LICENSE と NOTICE を残し、クレジットを書く。

### 6.4 全体

- [ ] 入口を 1 本にする（例: `build_all.sh` か `python -m gen.build_all`）。3 課題をソースから順に生成し、zip を作り、各ファイルの SHA-256 を照合する。公開 kmb/kmx を一つも読まないこと。
- [ ] 必要な資源を記録する（CPU とコア数、RAM のピーク、時間）。DQI は 16 GB の上限、invsqrt は約 150 秒、化学は要計測。環境も記録する（Python、numba の有無、kickmix のビルド手順）。
- [ ] Apache 2.0 の LICENSE と、第三者の NOTICE を集約する。今の `NOTICE` には「第三者データを含まない」とあるので、取り込んだ生成器を入れるなら書き換える。
- [ ] 手法の説明を書く（WinningModelDocumentationGuidelines に沿う）。
- [ ] 最終提出 2 件を選ぶ（2027-01-20 23:59 UTC まで）。単一課題賞もこの 2 件から選ばれるので、2 件とも 3 部品すべてが生成器から出たものにする。
- [ ] 最長首位賞を狙うなら、ノートブックとデータセットを 2027-01-04 23:59 UTC までに公開する（今は首位ではないので対象外）。
- [x] チーム外に非公開でコードを共有しない（C6a）。公開コードはフォーラムで全員に公開されたものだけを使う。
- [x] 生成に使う外部ツールは全員が入手できる（kickmix は Qualtran の Apache 2.0、numba と numpy も公開）。LLM を開発に使うことは B6 の妥当性基準の範囲。
- [ ] 756131 #3557247（パスを別モジュールにすること、中間ファイル、参照生成器）と 752010 #3548284（学習済みの表）への回答を見張る。
