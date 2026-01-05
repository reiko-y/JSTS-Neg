from typing import Literal

STS_LABEL = Literal["5", "4", "3", "2", "1", "0"]
SPLIT = Literal["train", "val", "test"]
STS_S1_OR_S2 = Literal["s1", "s2"]

JSTS_ORIGINAL = Literal["original"]
STS_AUG_COMB_PATTERN = Literal["s1_neg", "s2_neg", "s1_neg_s2_neg"]

# clausal: end; sub-clausal: middle
AUGMENTED_NEG_POSITION = Literal["clausal", "sub-clausal"]

AUGMENTED_NEG_POSITION_JSTS_NEG = Literal["end", "mid"]
AUG_TARGET_POS = Literal["動詞", "形容詞", "形容動詞"]

LLM_OUTPUT = Literal["正しい", "正しくない"]

ANNOTATOR = Literal["annotator01", "annotator02", "annotator03"]

# S1S2-S1negS2: ((S1, S2), (S1neg, S2)) -> element of M_{single}
# S1S2-S1S2neg: ((S1, S2), (S1, S2neg)) -> element of M_{single}
# S1S2neg-S1negS2neg: ((S1, S2neg), (S1neg, S2neg)) -> element of M_{both}
# S1negS2-S1negS2neg: ((S1neg, S2), (S1neg, S2neg)) -> element of M_{both}
MINIMAL_PAIR_TYPE = Literal[
    "S1S2-S1negS2", "S1S2-S1S2neg", "S1S2neg-S1negS2neg", "S1negS2-S1negS2neg"
]
