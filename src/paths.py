import literals as L

# JSTS dataset
jsts_dataset: dict[L.SPLIT, str] = {
    "train": "data/jsts-v1.3/train-v1.3.json",
    "val": "data/jsts-v1.3/valid-v1.3.json",
    "test": "data/jsts-v1.3/test-v1.3.json",
}

# llm filtering (Step 1.2) output logs
llm_filtering_output_files = {
    "train": "logs/llm_filtering_output/concat/llm_output-train.jsonl",
    "val": "logs/llm_filtering_output/concat/llm_output-valid.jsonl",
    "test": "logs/llm_filtering_output/concat/llm_output-test.jsonl",
}

# negation cue detection output logs
cue_detection_output_files = {
    "train": "logs/jsts_neg_instance/neg_instances-train.jsonl",
    "val": "logs/jsts_neg_instance/neg_instances-valid.jsonl",
    "test": "logs/jsts_neg_instance/neg_instances-test.jsonl",
}

# new sentence pairs for manual annotation
annotation_target_files: dict[L.SPLIT, str] = {
    "train": "annotations/jsts-neg-annotation-targets/train-sampling.jsonl",
    "val": "annotations/jsts-neg-annotation-targets/valid-sampling.jsonl",
    "test": "annotations/jsts-neg-annotation-targets/test-sampling.jsonl",
}

# original sentence pairs for manual annotation
orig_annotation_target_files: dict[L.SPLIT, str] = {
    "train": "annotations/jsts-orig-annotation-targets/orig-train-sampling.jsonl",
    "val": "annotations/jsts-orig-annotation-targets/orig-valid-sampling.jsonl",
    "test": "annotations/jsts-orig-annotation-targets/orig-test-sampling.jsonl",
}

# JSTS-Neg annotation results
annotation_results_dir: dict[L.SPLIT, str] = {
    "train": "annotations/jsts-neg-annotation-results/cleaned/train/",
    "val": "annotations/jsts-neg-annotation-results/cleaned/valid/",
    "test": "annotations/jsts-neg-annotation-results/cleaned/test/",
}

# D_{orig} annotation results
d_orig_annotation_result_dir: dict[L.SPLIT, str] = {
    "train": "annotations/jsts-orig-annotation-results/cleaned/train/",
    "val": "annotations/jsts-orig-annotation-results/cleaned/valid/",
    "test": "annotations/jsts-orig-annotation-results/cleaned/test/",
}

# JSTS-Neg output path
jsts_neg_dataset: dict[L.SPLIT, str] = {
    "train": "data/jsts-neg-v1.3/jsts-neg-train-v1.3.jsonl",
    "val": "data/jsts-neg-v1.3/jsts-neg-valid-v1.3.jsonl",
    "test": "data/jsts-neg-v1.3/jsts-neg-test-v1.3.jsonl",
}
