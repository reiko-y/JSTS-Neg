import os
import statistics
import literals as L
import paths as P
import utils
from typing import get_args, Literal, Any
from tap import Tap


class AugmentedSentence:
    """
    negation augmented sentence
    """

    def __init__(
        self,
        s1_or_s2: L.STS_S1_OR_S2,
        sentence: str,
        aug: "NegAugmentation | None",
    ) -> None:
        self.s1_or_s2 = s1_or_s2
        self.sentence = sentence
        self.aug = aug


class NegAugmentation:
    """
    augmentation information
    """

    def __init__(
        self,
        aug_id: int,
        neg_position: L.AUGMENTED_NEG_POSITION,
        target_pos: L.AUG_TARGET_POS,
    ) -> None:
        self.aug_id = aug_id
        self.neg_position: L.AUGMENTED_NEG_POSITION = neg_position
        self.target_pos: L.AUG_TARGET_POS = target_pos


class AnnotatedLabels:
    def __init__(self, labels: dict[L.ANNOTATOR, L.STS_LABEL]) -> None:
        self.label1: L.STS_LABEL = labels["annotator01"]
        self.label2: L.STS_LABEL = labels["annotator02"]
        self.label3: L.STS_LABEL = labels["annotator03"]
        sts_labels = get_args(L.STS_LABEL)
        assert (
            self.label1 in sts_labels
            and self.label2 in sts_labels
            and self.label3 in sts_labels
        )

    def get_median_label(self) -> L.STS_LABEL:
        """
        Returns the median label.
        """

        label_list = [int(self.label1), int(self.label2), int(self.label3)]

        return str(statistics.median(label_list))

    def get_count_by_label(self) -> dict[L.STS_LABEL, int]:
        label_counts = {label: 0 for label in get_args(L.STS_LABEL)}
        label_counts[self.label1] += 1
        label_counts[self.label2] += 1
        label_counts[self.label3] += 1

        return label_counts


class NegSTSInstance:
    """
    STS instance that contains negation
    (elements of D_{neg})
    """

    def __init__(
        self,
        # ids assigned to randomly sampled data
        sampled_id: int,
        original_sentence_pair_id: int,
        new_pair_id_in_sentence: int,
        type: L.STS_AUG_COMB_PATTERN,
        sentence1: AugmentedSentence,
        sentence2: AugmentedSentence,
        labels: AnnotatedLabels,
    ) -> None:
        self.sampled_id = sampled_id
        self.original_sentence_pair_id = original_sentence_pair_id
        self.new_pair_id_in_sentence = new_pair_id_in_sentence
        self.type: L.STS_AUG_COMB_PATTERN = type
        self.sentence1 = sentence1
        self.sentence2 = sentence2
        self.labels = labels


class AugmentedDataset:
    """
    Dataset consisting of augmented STS instances (D_{neg})
    """

    def __init__(self, split: L.SPLIT, jsonl_dir: str) -> None:
        self.split = split
        self.jsonl_dir = jsonl_dir.rstrip("/")
        self.instances: list[NegSTSInstance] = []

        # load jsonl files
        for file in sorted(os.listdir(jsonl_dir)):
            if file.endswith(".jsonl"):
                self.instances.extend(
                    self._load_instances(f"{jsonl_dir}/{file}")
                )

    def _load_instances(self, jsonl_file: str) -> list[NegSTSInstance]:
        return_list: list[NegSTSInstance] = []
        loaded_jsonl = utils.load_jsonl(jsonl_file)
        for json in loaded_jsonl:
            neg_sts_instance = NegSTSInstance(
                sampled_id=json["id"],
                original_sentence_pair_id=json["original_sentence_pair_id"],
                new_pair_id_in_sentence=json["new_pair_id_in_sentence"],
                type=json["type"],
                sentence1=AugmentedSentence(
                    s1_or_s2="s1",
                    sentence=json["sentence1"]["sentence"],
                    aug=(
                        None
                        if json["sentence1"]["aug"] is None
                        else NegAugmentation(
                            aug_id=json["sentence1"]["aug"]["aug_id"],
                            neg_position=json["sentence1"]["aug"][
                                "neg_position"
                            ],
                            target_pos=json["sentence1"]["aug"]["target_pos"],
                        )
                    ),
                ),  # type: ignore
                sentence2=AugmentedSentence(
                    s1_or_s2="s2",
                    sentence=json["sentence2"]["sentence"],
                    aug=(
                        None
                        if json["sentence2"]["aug"] is None
                        else NegAugmentation(
                            aug_id=json["sentence2"]["aug"]["aug_id"],
                            neg_position=json["sentence2"]["aug"][
                                "neg_position"
                            ],
                            target_pos=json["sentence2"]["aug"]["target_pos"],
                        )
                    ),
                ),  # type: ignore
                labels=AnnotatedLabels(labels=json["labels"]),
            )
            return_list.append(neg_sts_instance)

        return return_list


class OrigSTSInstance:
    """
    Original STS instance (elements of D_{orig})
    """

    def __init__(
        self,
        # ids assigned to randomly sampled data
        sampled_id: int,
        original_sentence_pair_id: int,
        new_pair_id_in_sentence: int,
        type: L.JSTS_ORIGINAL,
        sentence1: str,
        sentence2: str,
        labels: AnnotatedLabels,
    ) -> None:
        self.sampled_id = sampled_id
        self.original_sentence_pair_id = original_sentence_pair_id
        self.new_pair_id_in_sentence = new_pair_id_in_sentence
        self.type: L.JSTS_ORIGINAL = type
        self.sentence1 = sentence1
        self.sentence2 = sentence2
        self.labels = labels


class OriginalDataset:
    """
    Dataset consisting of original STS instances (D_{orig})
    """

    def __init__(self, split: L.SPLIT, jsonl_dir: str) -> None:
        self.split = split
        self.jsonl_dir = jsonl_dir.rstrip("/")
        self.instances: list[OrigSTSInstance] = []

        # load jsonl files
        for file in sorted(os.listdir(jsonl_dir)):
            if file.endswith(".jsonl"):
                self.instances.extend(
                    self._load_instances(f"{jsonl_dir}/{file}")
                )

    def _load_instances(self, jsonl_file: str) -> list[OrigSTSInstance]:
        loaded_jsonl = utils.load_jsonl(jsonl_file)
        return_list: list[OrigSTSInstance] = [
            OrigSTSInstance(
                sampled_id=json["id"],
                original_sentence_pair_id=json["jsts_sentence_pair_id"],
                new_pair_id_in_sentence=json["pair_id_in_group"],
                type=json["type"],
                sentence1=json["sentence1"]["sentence"],
                sentence2=json["sentence2"]["sentence"],
                labels=AnnotatedLabels(labels=json["labels"]),
            )
            for json in loaded_jsonl
        ]

        return return_list

    def __getitem__(self, sentence_pair_id: int) -> OrigSTSInstance:
        for instance in self.instances:
            if instance.original_sentence_pair_id == sentence_pair_id:
                return instance
        raise ValueError(
            f"Instance with sentence_pair_id {sentence_pair_id} not found"
        )


class JSTSNegDataset:
    """
    JSTS-Neg dataset (D_{JSTS-Neg})
    """

    def __init__(
        self,
        split: L.SPLIT,
        neg_augmented_jsonl_dir: str,
        original_jsonl_dir: str,
    ) -> None:
        self.split = split
        # augmented negation dataset (D_{neg})
        self.augmented_neg_dataset = AugmentedDataset(
            split, neg_augmented_jsonl_dir
        )
        # original dataset (D_{orig})
        self.original_dataset = OriginalDataset(split, original_jsonl_dir)

        # JSTS-Neg instances (elements of D_{JSTS-Neg})
        self.instances: list[JSTSNegInstance] = self._create_dataset()

        # minimal pairs in JSTS-Neg (M)
        self.minimal_pairs = self._create_minimal_pairs()

    def _create_minimal_pairs(self) -> list["JSTSNegMinimalPair"]:
        minimal_pairs: list["JSTSNegMinimalPair"] = []

        jsts_sentence_pair_ids = set(
            [instance.jsts_sentence_pair_id for instance in self.instances]
        )

        for jsts_sentence_pair_id in jsts_sentence_pair_ids:
            # JSTS instance by jsts_sentence_pair_id
            instances_by_jsts = [
                instance
                for instance in self.instances
                if instance.jsts_sentence_pair_id == jsts_sentence_pair_id
            ]

            # create minimal pairs (elements of M_{single})
            original_instance = [
                instance
                for instance in instances_by_jsts
                if instance.type == "original"
            ]
            assert len(original_instance) == 1
            for instance in [
                instance
                for instance in instances_by_jsts
                if instance.type in ["s1_neg", "s2_neg"]
            ]:
                minimal_pair_check = JSTSNegMinimalPair.check_minimal_pair(
                    original_instance[0], instance
                )
                assert minimal_pair_check != "REVERSE"
                if minimal_pair_check is True:
                    minimal_pairs.append(
                        JSTSNegMinimalPair(
                            original_instance[0],
                            instance,
                            jsts_sentence_pair_id,
                        )
                    )

            # create minimal pairs (elements of M_{both})
            s1_neg_s2_neg_instances = [
                instance
                for instance in instances_by_jsts
                if instance.type == "s1_neg_s2_neg"
            ]
            for s1_neg_s2_neg_instance in s1_neg_s2_neg_instances:
                for instance in [
                    instance
                    for instance in instances_by_jsts
                    if instance.type in ["s1_neg", "s2_neg"]
                ]:
                    minimal_pair_check = JSTSNegMinimalPair.check_minimal_pair(
                        instance, s1_neg_s2_neg_instance
                    )
                    assert minimal_pair_check != "REVERSE"
                    if minimal_pair_check is True:
                        minimal_pairs.append(
                            JSTSNegMinimalPair(
                                instance,
                                s1_neg_s2_neg_instance,
                                jsts_sentence_pair_id,
                            )
                        )

        return minimal_pairs

    def create_jsonl(self, output_file_path: str) -> None:
        output_list: list[dict[str, Any]] = [
            {
                "id": instance.id,
                "jsts_sentence_pair_id": instance.jsts_sentence_pair_id,
                "pair_id_in_group": instance.pair_id_in_group,
                "type": instance.type,
                "sentence1": {
                    "sentence": instance.sentence1.sentence,
                    "neg": (
                        None
                        if instance.sentence1.neg is None
                        else {
                            "neg_id_in_jsts_sentence": instance.sentence1.neg.neg_id_in_jsts_sentence,
                            "neg_position": instance.sentence1.neg.neg_position,
                            "target_pos": instance.sentence1.neg.target_pos,
                        }
                    ),
                },
                "sentence2": {
                    "sentence": instance.sentence2.sentence,
                    "neg": (
                        None
                        if instance.sentence2.neg is None
                        else {
                            "neg_id_in_jsts_sentence": instance.sentence2.neg.neg_id_in_jsts_sentence,
                            "neg_position": instance.sentence2.neg.neg_position,
                            "target_pos": instance.sentence2.neg.target_pos,
                        }
                    ),
                },
                "gold_label": instance.gold_label,
                "annotator_labels": instance.annotator_labels,
            }
            for instance in self.instances
        ]

        utils.save_jsonl(output_file_path, output_list)
        print(f"\nJSTS-Neg dataset was saved to {output_file_path}")
        print()

    def _create_dataset(self) -> list["JSTSNegInstance"]:
        return_list: list["JSTSNegInstance"] = []

        previous_jsts_sentence_pair_id: int = -1
        id: int = 0
        pair_id_in_group: int = 0
        for neg_instance in self.augmented_neg_dataset.instances:
            # Original Sentence Pair
            if (
                neg_instance.original_sentence_pair_id
                != previous_jsts_sentence_pair_id
            ):
                pair_id_in_group = 0
                jsts_instance = self.original_dataset[
                    neg_instance.original_sentence_pair_id
                ]
                sentence1 = NegSentence(
                    sentence=jsts_instance.sentence1, neg=None
                )
                sentence2 = NegSentence(
                    sentence=jsts_instance.sentence2, neg=None
                )
                median_label = jsts_instance.labels.get_median_label()
                new_instance_by_jsts = JSTSNegInstance(
                    id=id,
                    jsts_sentence_pair_id=jsts_instance.original_sentence_pair_id,
                    pair_id_in_group=pair_id_in_group,
                    type="original",
                    sentence1=sentence1,
                    sentence2=sentence2,
                    gold_label=median_label,
                    annotator_labels=jsts_instance.labels.get_count_by_label(),
                )
                return_list.append(new_instance_by_jsts)
                id += 1
                pair_id_in_group += 1

            # Augmented Sentence Pair
            sentence1 = NegSentence(
                sentence=neg_instance.sentence1.sentence,
                neg=(
                    None
                    if neg_instance.sentence1.aug is None
                    else JSTSNegAugmentedNegation(
                        neg_id_in_jsts_sentence=neg_instance.sentence1.aug.aug_id,
                        neg_position=(
                            "end"
                            if neg_instance.sentence1.aug.neg_position
                            == "clausal"
                            else "mid"
                        ),
                        target_pos=neg_instance.sentence1.aug.target_pos,
                    )
                ),
            )
            sentence2 = NegSentence(
                sentence=neg_instance.sentence2.sentence,
                neg=(
                    None
                    if neg_instance.sentence2.aug is None
                    else JSTSNegAugmentedNegation(
                        neg_id_in_jsts_sentence=neg_instance.sentence2.aug.aug_id,
                        neg_position=(
                            "end"
                            if neg_instance.sentence2.aug.neg_position
                            == "clausal"
                            else "mid"
                        ),
                        target_pos=neg_instance.sentence2.aug.target_pos,
                    )
                ),
            )
            median_label = neg_instance.labels.get_median_label()
            new_instance_neg = JSTSNegInstance(
                id=id,
                jsts_sentence_pair_id=neg_instance.original_sentence_pair_id,
                pair_id_in_group=pair_id_in_group,
                type=neg_instance.type,
                sentence1=sentence1,
                sentence2=sentence2,
                gold_label=median_label,
                annotator_labels=neg_instance.labels.get_count_by_label(),
            )
            return_list.append(new_instance_neg)

            id += 1
            pair_id_in_group += 1
            previous_jsts_sentence_pair_id = (
                neg_instance.original_sentence_pair_id
            )

        return return_list


class JSTSNegInstance:
    """
    JSTS-Neg instance (element of D_{JSTS-Neg})
    """

    def __init__(
        self,
        id: int,
        jsts_sentence_pair_id: int,
        pair_id_in_group: int,  # group id (grouped by JSTS instance)
        type: (
            L.STS_AUG_COMB_PATTERN | L.JSTS_ORIGINAL
        ),  # "original", "s1_neg", "s2_neg", "s1_neg_s2_neg"
        sentence1: "NegSentence",
        sentence2: "NegSentence",
        gold_label: L.STS_LABEL,
        annotator_labels: dict[L.STS_LABEL, int] | None,
    ) -> None:
        self.id = id
        self.jsts_sentence_pair_id = jsts_sentence_pair_id
        self.pair_id_in_group = pair_id_in_group
        self.type: L.STS_AUG_COMB_PATTERN | L.JSTS_ORIGINAL = type
        self.sentence1 = sentence1
        self.sentence2 = sentence2
        self.gold_label: L.STS_LABEL = gold_label
        self.annotator_labels: dict[L.STS_LABEL, int] | None = annotator_labels


class NegSentence:
    """
    sentence that contains negation
    """

    def __init__(
        self,
        sentence: str,  # plain_sentence
        neg: "JSTSNegAugmentedNegation | None",  # negation info
    ) -> None:
        self.sentence = sentence
        self.neg = neg


class JSTSNegAugmentedNegation:
    """
    negation info in augmented sentence
    """

    def __init__(
        self,
        neg_id_in_jsts_sentence: int,
        neg_position: L.AUGMENTED_NEG_POSITION_JSTS_NEG,  # "end", "mid"
        target_pos: L.AUG_TARGET_POS,  # JAPANESE: "動詞", "形容詞", "形容動詞"
    ) -> None:
        self.neg_id_in_jsts_sentence = neg_id_in_jsts_sentence
        self.neg_position: L.AUGMENTED_NEG_POSITION_JSTS_NEG = neg_position
        self.target_pos: L.AUG_TARGET_POS = target_pos


class JSTSNegMinimalPair:
    """
    minimal pair of STS instance
    """

    def __init__(
        self,
        instance1: JSTSNegInstance,
        instance2: JSTSNegInstance,
        jsts_sentence_pair_id: int,
    ) -> None:
        self.instance1 = instance1
        self.instance2 = instance2
        self.jsts_sentence_pair_id = jsts_sentence_pair_id

        self.type: L.MINIMAL_PAIR_TYPE

        # important negation or not
        self.is_important_negation: bool = (
            True
            if self.instance1.gold_label != self.instance2.gold_label
            else False
        )

        if (
            self.instance1.jsts_sentence_pair_id
            != self.instance2.jsts_sentence_pair_id
        ):
            raise ValueError(
                f"Instances are not from the same JSTS sentence pair: ({self.instance1.jsts_sentence_pair_id}, {self.instance2.jsts_sentence_pair_id})"
            )

        # judge minimal pair type
        if (
            self.instance1.type == "original"
            and self.instance2.type == "s1_neg"
        ):
            self.type = "S1S2-S1negS2"
        elif (
            self.instance1.type == "original"
            and self.instance2.type == "s2_neg"
        ):
            self.type = "S1S2-S1S2neg"
        elif (
            self.instance1.type == "s1_neg"
            and self.instance2.type == "s1_neg_s2_neg"
            and self.instance1.sentence1.neg
            and self.instance2.sentence1.neg
            and self.instance1.sentence1.neg.neg_id_in_jsts_sentence
            == self.instance2.sentence1.neg.neg_id_in_jsts_sentence
        ):
            self.type = "S1negS2-S1negS2neg"
        elif (
            self.instance1.type == "s2_neg"
            and self.instance2.type == "s1_neg_s2_neg"
            and self.instance1.sentence2.neg
            and self.instance2.sentence2.neg
            and self.instance1.sentence2.neg.neg_id_in_jsts_sentence
            == self.instance2.sentence2.neg.neg_id_in_jsts_sentence
        ):
            self.type = "S1S2neg-S1negS2neg"
        else:
            raise ValueError(
                f"The pair is not a minimal pair: ({self.instance1.type}, {self.instance2.type})"
            )

    @classmethod
    def check_minimal_pair(
        cls, instance1: JSTSNegInstance, instance2: JSTSNegInstance
    ) -> bool | Literal["REVERSE"]:
        """
        judge if the instance pair is a minimal pair or not
        - True: the pair is a minimal pair
        - REVERSE: the pair is a minimal pair but the order is reversed
        - False: the pair is not a minimal pair
        """
        if instance1.jsts_sentence_pair_id != instance2.jsts_sentence_pair_id:
            return False
        # S1S2-S1negS2
        elif instance1.type == "original" and instance2.type == "s1_neg":
            return True
        # S1S2-S1S2neg
        elif instance1.type == "original" and instance2.type == "s2_neg":
            return True
        # S1negS2-S1negS2neg
        elif (
            instance1.type == "s1_neg"
            and instance2.type == "s1_neg_s2_neg"
            and instance1.sentence1.neg
            and instance2.sentence1.neg
            and instance1.sentence1.neg.neg_id_in_jsts_sentence
            == instance2.sentence1.neg.neg_id_in_jsts_sentence
        ):
            return True
        # S1S2neg-S1negS2neg
        elif (
            instance1.type == "s2_neg"
            and instance2.type == "s1_neg_s2_neg"
            and instance1.sentence2.neg
            and instance2.sentence2.neg
            and instance1.sentence2.neg.neg_id_in_jsts_sentence
            == instance2.sentence2.neg.neg_id_in_jsts_sentence
        ):
            return True
        # REVERSE
        elif instance2.type == "original" and instance1.type == "s1_neg":
            return "REVERSE"
        elif instance2.type == "original" and instance1.type == "s2_neg":
            return "REVERSE"
        elif (
            instance2.type == "s1_neg"
            and instance1.type == "s1_neg_s2_neg"
            and instance2.sentence1.neg
            and instance1.sentence1.neg
            and instance2.sentence1.neg.neg_id_in_jsts_sentence
            == instance1.sentence1.neg.neg_id_in_jsts_sentence
        ):
            return "REVERSE"
        elif (
            instance2.type == "s2_neg"
            and instance1.type == "s1_neg_s2_neg"
            and instance2.sentence2.neg
            and instance1.sentence2.neg
            and instance2.sentence2.neg.neg_id_in_jsts_sentence
            == instance1.sentence2.neg.neg_id_in_jsts_sentence
        ):
            return "REVERSE"
        else:
            return False


class Args(Tap):
    split: L.SPLIT


if __name__ == "__main__":
    args = Args().parse_args()
    jsts_neg_dataset = JSTSNegDataset(
        split=args.split,
        neg_augmented_jsonl_dir=P.annotation_results_dir[args.split],
        original_jsonl_dir=P.d_orig_annotation_result_dir[args.split],
    )
    jsts_neg_dataset.create_jsonl(
        output_file_path=P.jsts_neg_dataset[args.split]
    )
