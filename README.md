# JSTS-Neg

[日本語 | [English](./README_en.md)]

## 概要

否定理解能力を評価するための日本語意味的類似度計算データセット **JSTS-Neg** の公開用リポジトリです。
JSTS-Neg は、[JGLUE](https://www.jstage.jst.go.jp/article/jnlp/30/1/30_63/_article/-char/ja)
に含まれる言語推論データセット **JSTS** を拡張して作成しました。

JSTS-Neg データセットは [data/jsts-neg-v1.3/](./data/jsts-neg-v1.3/) ディレクトリに、
JSTS-Neg の作成に使用したソースコードは [src](./src/) ディレクトリに格納しています。

## 目次

- [JSTS-Neg](#jsts-neg)
  - [概要](#概要)
  - [目次](#目次)
  - [データセットの統計情報](#データセットの統計情報)
  - [データセットの説明](#データセットの説明)
  - [ソースコードの説明](#ソースコードの説明)
    - [環境構築](#環境構築)
    - [実行方法](#実行方法)
  - [ライセンス](#ライセンス)
  - [論文情報](#論文情報)

## データセットの統計情報

|                    | 学習セット | 検証セット | 評価セット |
| ------------------ | ---------: | ---------: | ---------: |
| STS インスタンス   |      4,673 |      1,177 |      1,175 |
| 否定のミニマルペア |      5,835 |      1,475 |      1,457 |

「否定のミニマルペア」に関する詳細は、[論文](#論文情報)を参照してください。

## データセットの説明

データセットは JSON 形式です。
各インスタンスは、以下のようなフォーマットで表現されます。

```json
{
  "id": 281,
  "jsts_sentence_pair_id": 696,
  "pair_id_in_group": 1,
  "type": "s1_neg",
  "sentence1": {
    "sentence": "トランクを開けて見せていない人がいます。",
    "neg": {
      "neg_id_in_jsts_sentence": 2,
      "neg_position": "mid",
      "target_pos": "動詞"
    }
  },
  "sentence2": {
    "sentence": "開いたスーツケースの向こうに男性が寝そべっています。",
    "neg": null
  },
  "gold_label": "2",
  "annotator_labels": {
    "5": 0,
    "4": 0,
    "3": 0,
    "2": 2,
    "1": 1,
    "0": 0
  }
}
```

key, value (値) の詳細は以下の通りです。

- `id` (integer): JSTS-Neg における id
- `jsts_sentence_pair_id` (integer):
  拡張対象とした JSTS のインスタンスにおける _sentence_pair_id_
- `pair_id_in_group`(integer):
  同一の JSTS インスタンスから拡張して作成した JSTS-Neg インスタンスの集合 (グループ) における id 。
  ある JSTS インスタンス $i$ から作成した JSTS-Neg インスタンスの集合 $`I^{\prime}=\{i^{\prime}_{1}, i^{\prime}_{2}, i^{\prime}_{3}, \dots i^{\prime}_{n} \}`$ における $i^{\prime}_{k}$ の添字 $k$ が _pair_id_in_group_ に相当する。
  拡張対象とした JSTS のインスタンスの _pair_id_in_group_ は 0 としている。
- `type` (string):
  文1と文2の組み合わせに関する種類。
  値は以下のいずれか 1 つ。
  - `s1_neg`: 文1にのみ否定要素を含む
  - `s2_neg`: 文2にのみ否定要素を含む
  - `s1_neg_s2_neg`: 文1と文2の両方に否定要素を含む
  - `original`: 拡張対象とした JSTS のインスタンス (文1と2文のいずれにも否定要素を含まない)
- `sentence1` (object: 以下で説明): 文1
- `sentence2` (object: 以下で説明): 文2
- `gold_label` (string):
  正解の類似度。値は`5`, `4`, `3`, `2`, `1`, `0`のいずれか 1 つ。
- `annotator_labels` (object):
  3 人の作業者による人手アノテーションの結果

`sentence1` 及び `sentence2` の値のフォーマットは以下の通りです。

- `sentence` (string): 平文
- `neg` (object | null):
  文に含まれる否定の情報。
  否定を含まない文の値は null 。
  否定を含む文における値は以下の形式。
  - `neg_id_in_jsts_sentence` (integer):
    1 つの JSTS の文から作成した否定を含む文の集合における id 。
    ある JSTS の文 (文1と文2のいずれか) $s$ から作成した 否定を含む文の集合 $`S^{\prime}=\{s^{\prime}_{1}, s^{\prime}_{2}, s^{\prime}_{3}, \dots s^{\prime}_{n} \}`$ における $s^{\prime}_{k}$ の添字 $k$ が _neg_id_in_jsts_sentence_ に相当する。
  - `neg_position` (string): 否定要素の位置。値は以下のいずれか 1 つ。
    - `end`: 文末
    - `mid`: 文の途中
  - `target_pos` (string): 拡張において、否定要素を付与した形態素の品詞。
    値は `動詞`, `形容詞`, `形容動詞` のいずれか 1 つ。

## ソースコードの説明

JSTS-Neg の構築に利用したソースコードを公開しています。
ソースコードを実行することで、以下の動作を再現できます。

- JSTS のデータを読み込み、新たな文の組 $(s_1, s_2)$ を作成する
  (論文の構築手法における手順 1(a), 1(b), 及び 2(a))
- 人手アノテーション (手順 2(b)) の結果を読み込み、JSTS-Neg データセットを作成する

### 環境構築

このリポジトリを実行環境に保存 (fork + clone など) した上で、
以下の手順で環境構築を行ってください。
python 3.10 以降を実行できる環境を使用してください。

1. JSTS データセットのダウンロード

   [JGLUE のリポジトリにおける JSTS 格納ディレクトリ](https://github.com/yahoojapan/JGLUE/tree/main/datasets/jsts-v1.3) から
   `train-v1.3.json`, `valid-v1.3.json`, 及び `test-v1.3.json` をダウンロードし、
   本リポジトリの [data/jsts-v1.3](./data/jsts-v1.3/) ディレクトリ直下に格納してください。

2. MeCab 及び UniDic の準備

   本ソースコードでは、形態素解析器 [MeCab](https://taku910.github.io/mecab/) 及び形態素解析辞書 [UniDic](https://clrd.ninjal.ac.jp/unidic/) を使用します。
   [MeCab の公式ページ](https://taku910.github.io/mecab/) などを参照して、実行環境に MeCab 及び UniDic をインストールしてください。
   さらに、MeCab の解析用辞書を UniDic に設定してください。
   UniDic 以外の辞書 (IPA など) を利用する設定になっている場合、ソースコードが正しく動作しないので注意してください。

3. 必要な python パッケージのインストール

   [requirements.txt](./requirements.txt) を参照して、
   必要な python パッケージを実行環境にインストールしてください。
   pip を使用する場合、以下のコマンドで一括インストールできます。

   ```sh
   pip install -r requirements.txt
   ```

### 実行方法

本リポジトリのルートディレクトリで [run.sh](run.sh) を実行することにより、処理を実行することができます。
python 3.10 以降のバージョンを利用してください。

## ライセンス

JSTS-Neg データセットとソースコードは、それぞれ以下のライセンスで配布します。

- JSTS-Neg データセット: [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- ソースコード: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 論文情報

本リポジトリを利用する場合、以下の論文を引用してください。

```bibtex
@inproceedings{yuasa-etal-2026-jsts,
  title = {JSTS-Neg: Japanese Semantic Textual Similarity Dataset for Evaluating Negation Understanding Ability},
  author = {Yuasa, Reiko and Kato, Yoshihide and Matsubara, Shigeki},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  month = {May},
  year = {2026},
  pages = {12031--12041},
  address = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association (ELRA)},
  editor = {Piperidis, Stelios and Bel, Núria and van den Heuvel, Henk and Ide, Nancy and Krek, Simon and Toral, Antonio},
  doi = {10.63317/4rywvofmkvff},
  abstract = {Negation is a common linguistic phenomenon in natural language. Thus, datasets and benchmarks focused on negation are being constructed to evaluate the negation understanding abilities of language models. Negation is especially crucial when estimating the semantic similarity between sentences because it inverses their meaning. Although semantic textual similarity (STS) is one of the useful tasks to evaluate the abilities of large language models (LLMs), few STS datasets focus on negation. In this research, we introduce JSTS-Neg, a new Japanese STS dataset focusing on negation. Most instances in JSTS-Neg include negations and they are composed of both clausal and sub-clausal negations to reflect a variety of negation types. Moreover, JSTS-Neg consists of negation minimal pairs that only differ in the presence or absence of a negation cue. We evaluate the performance of existing LLMs on JSTS-Neg using negation minimal pairs to explore their abilities and limitations in understanding negation. LLMs tend to predict the similarity of two sentences ignoring negation cues in specific settings.}
}
```
