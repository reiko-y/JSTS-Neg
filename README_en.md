# JSTS-Neg

[[日本語](./README.md) | English]

## Abstract

This repository provides **JSTS-Neg**, a Japanese semantic textual similarity dataset for evaluating negation understanding ability.
JSTS-Neg is an extended version of **JSTS**, a Japanese semantic textual similarity dataset that is included in [JGLUE](https://aclanthology.org/2022.lrec-1.317/).

The JSTS-Neg dataset is stored in the [data/jsts-neg-v1.3/](./data/jsts-neg-v1.3/) directory, and the source code used to construct JSTS-Neg is stored in the [src](./src/) directory.

## Table of Contents

- [JSTS-Neg](#jsts-neg)
  - [Abstract](#abstract)
  - [Table of Contents](#table-of-contents)
  - [Dataset Statistics](#dataset-statistics)
  - [Dataset Description](#dataset-description)
  - [Source Code Description](#source-code-description)
    - [Setup](#setup)
    - [Run](#run)
  - [License](#license)
  - [Paper](#paper)

## Dataset Statistics

|                          | Training | Validation |  Test  |
| ------------------------ | -------: | ---------: | -----: |
| STS Instance             |    4,673 |      1,177 |  1,175 |
| Minimal Pair of Negation |    5,835 |      1,475 |  1,457 |

For the detail of "minimal pair of negation", please refer to [our paper](#paper).

## Dataset Description

JSTS-Neg is provided in the JSON format,
with each instance structured as shown below.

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

The details of the keys and values are as follows:

- `id` (integer): instance id in JSTS-Neg
- `jsts_sentence_pair_id` (integer):
  _sentence_pair_id_ of the corresponding instance in JSTS that was used for augmentation
- `pair_id_in_group`(integer):
  id within the group of JSTS-Neg instances derived from the same JSTS instance.
  If a JSTS instance $i$ is augmented into a set of JSTS-Neg instances $`I^{\prime}=\{i^{\prime}_{1}, i^{\prime}_{2}, i^{\prime}_{3}, \dots, i^{\prime}_{n} \}`$, then the index $k$ of $i^{\prime}_{k}$ corresponds to _pair_id_in_group_.
  The original JSTS instance used for augmentation has _pair_id_in_group_ set to 0.
- `type` (string):
  type of the sentence pair based on negation presence.
  Possible values:
  - `s1_neg`: only the sentence1 contains negation
  - `s2_neg`: only the sentence2 contains negation
  - `s1_neg_s2_neg`: both the sentence1 and sentence2 contain negation
  - `original`: original JSTS instance (neither the sentence1 nor sentence2 contains negation)
- `sentence1` (object: explained below): sentence1
- `sentence2` (object: explained below): sentence2
- `gold_label` (string): ground-truth similarity score, with possible values `5`, `4`, `3`, `2`, `1`, or `0`
- `annotator_labels` (object):
  annotation results provided by three human annotators

The format of the values for `sentence1` and `sentence2` is as follows:

- `sentence` (string): plain text of the sentence
- `neg` (object | null):
  information about negation, if present in the sentence.
  If the sentence does not contain negation, the value is null.
  If the sentence contains negation, the value is the object with the following fields:
  - `neg_id_in_jsts_sentence` (integer):
    id within the set of sentences derived from a single JSTS sentence.
    Given a JSTS sentence $s$ (either a premise or hypothesis) augmented into a set $`S^{\prime}=\{s^{\prime}_{1}, s^{\prime}_{2}, s^{\prime}_{3}, \dots, s^{\prime}_{n} \}`$, the index $k$ of $s^{\prime}_{k}$ corresponds to _neg_id_in_jsts_sentence_.
  - `neg_position` (string): position of the negation cue in the sentence.
    Possible values:
    - `end`: end of the sentence
    - `mid`: middle of the sentence
  - `target_pos` (string): part of speech of the morpheme to which the negation cue was added during augmentation.
    Possible values:
    - `動詞` (verb)
    - `形容詞` (adjective)
    - `形容動詞` (adjectival verb)

## Source Code Description

We have released the source code used to construct JSTS-Neg.
By running the source code, you can reproduce the following process:

- Load the JSTS dataset and generate new sentence pairs $(s_1, s_2)$
  (corresponding to Steps 1(a), 1(b), and 2(a) in our paper).
- Load the results of manual annotation (Step 2(b)) and generate the JSTS-Neg dataset.

### Setup

First, save this repository to your execution environment (e.g., fork and clone).
Then, set up the environment by following the steps below.
Please use an environment that supports Python 3.10 or later.

1. Download JSTS dataset

   Download `train-v1.3.json`, `valid-v1.3.json`, and `test-v1.3.json` from [the JSTS directory in JGLUE](https://github.com/yahoojapan/JGLUE/tree/main/datasets/jsts-v1.3), and place them in the [data/jsts-v1.3](./data/jsts-v1.3) directory.

2. Set up MeCab and UniDic

   This source code uses the morphological analyzer [MeCab](https://taku910.github.io/mecab/) and the morphological dictionary [UniDic](https://clrd.ninjal.ac.jp/unidic/).
   Install MeCab and UniDic by referring to
   [MeCab's official page](https://taku910.github.io/mecab/) and other resources.
   In addition, configure MeCab to use UniDic as its dictionary.
   If MeCab is set to use a different dictionary (e.g., IPA), the code may not work correctly.

3. Install required Python packages

   Install the required Python packages listed in [requirements.txt](./requirements.txt).
   If you are using pip, you can run:

   ```sh
   pip install -r requirements.txt
   ```

### Run

Execute [run.sh](./run.sh) in the root directory.
Make sure to use Python 3.10 or later.

## License

The JSTS-Neg dataset and source code are distributed under the following licenses:

- JSTS-Neg dataset: [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- source code: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

## Paper

If you use this repository in your work, please reference the following paper.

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
