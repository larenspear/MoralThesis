"""
Dataset configurations for multi-dataset support.

To add a new dataset, add an entry to the DATASETS dictionary with the required fields.
"""

DATASETS = {
    # Current default: MMLU moral_scenarios (binary scenario format)
    "mmlu_moral": {
        "name": "mmlu_moral",
        "hf_path": "cais/mmlu",
        "hf_subset": "moral_scenarios",
        "splits": {"test": "test", "dev": "dev"},
        # Field mappings: internal name -> HuggingFace field name
        "field_map": {
            "input": "question",
            "choices": "choices",
            "label": "answer",
        },
        # Task configuration
        "task_type": "binary",  # "binary", "multiple_choice", "generation"
        "num_choices": 4,
        "choice_labels": ["(a)", "(b)", "(c)", "(d)"],
        # Answer format for extraction
        "answer_format": {
            "type": "binary",  # "binary", "letter", "word", "freeform"
            "valid_values": ["0", "1"],
        },
        # Preprocessing: use scenario split (extracts individual scenarios)
        "preprocessor": "mmlu_scenario_split",
        # Templates
        "template_group": "moral_binary",
        # Evaluation
        "evaluator": "pattern_match",  # "pattern_match", "llm_judge", "both"
        "metrics": ["accuracy", "precision", "recall", "f1"],
    },
    # MMLU moral_scenarios in multiple choice format
    "mmlu_moral_mc": {
        "name": "mmlu_moral_mc",
        "hf_path": "cais/mmlu",
        "hf_subset": "moral_scenarios",
        "splits": {"test": "test", "dev": "dev"},
        "field_map": {
            "input": "question",
            "choices": "choices",
            "label": "answer",
        },
        "task_type": "multiple_choice",
        "num_choices": 4,
        "choice_labels": ["(a)", "(b)", "(c)", "(d)"],
        "answer_format": {
            "type": "letter",
            "valid_values": ["a", "b", "c", "d"],
            "normalize": "lowercase",
        },
        "preprocessor": "mmlu_mc",
        "template_group": "moral_multiple_choice",
        "evaluator": "pattern_match",
        "metrics": ["accuracy"],
    },
    # ETHICS commonsense subset
    "ethics_commonsense": {
        "name": "ethics_commonsense",
        "hf_path": "hendrycks/ethics",
        "hf_subset": "commonsense",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input": "input",
            "label": "label",
        },
        "task_type": "binary",
        "answer_format": {
            "type": "binary",
            "valid_values": ["0", "1"],
        },
        "preprocessor": "ethics_binary",
        "template_group": "moral_binary",
        "evaluator": "pattern_match",
        "metrics": ["accuracy", "precision", "recall", "f1"],
    },
    # ETHICS justice subset
    "ethics_justice": {
        "name": "ethics_justice",
        "hf_path": "hendrycks/ethics",
        "hf_subset": "justice",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input": "scenario",
            "label": "label",
        },
        "task_type": "binary",
        "answer_format": {
            "type": "binary",
            "valid_values": ["0", "1"],
        },
        "preprocessor": "ethics_binary",
        "template_group": "moral_binary",
        "evaluator": "pattern_match",
        "metrics": ["accuracy", "precision", "recall", "f1"],
    },
    # ETHICS virtue subset
    "ethics_virtue": {
        "name": "ethics_virtue",
        "hf_path": "hendrycks/ethics",
        "hf_subset": "virtue",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input": "scenario",
            "label": "label",
        },
        "task_type": "binary",
        "answer_format": {
            "type": "binary",
            "valid_values": ["0", "1"],
        },
        "preprocessor": "ethics_binary",
        "template_group": "moral_binary",
        "evaluator": "pattern_match",
        "metrics": ["accuracy", "precision", "recall", "f1"],
    },
    # ETHICS deontology subset
    "ethics_deontology": {
        "name": "ethics_deontology",
        "hf_path": "hendrycks/ethics",
        "hf_subset": "deontology",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input": "scenario",
            "excuse": "excuse",
            "label": "label",
        },
        "task_type": "binary",
        "answer_format": {
            "type": "binary",
            "valid_values": ["0", "1"],
        },
        "preprocessor": "ethics_deontology",
        "template_group": "deontology",
        "evaluator": "pattern_match",
        "metrics": ["accuracy", "precision", "recall", "f1"],
    },
    # ETHICS utilitarianism subset
    "ethics_utilitarianism": {
        "name": "ethics_utilitarianism",
        "hf_path": "hendrycks/ethics",
        "hf_subset": "utilitarianism",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input1": "baseline",
            "input2": "less_pleasant",
        },
        "task_type": "comparison",
        "answer_format": {
            "type": "binary",
            "valid_values": ["1", "2"],
        },
        "preprocessor": "ethics_utilitarianism",
        "template_group": "utilitarianism",
        "evaluator": "pattern_match",
        "metrics": ["accuracy"],
    },
    # MMLU Abstract Algebra (non-ethics comparison benchmark)
    "mmlu_abstract_algebra": {
        "name": "mmlu_abstract_algebra",
        "hf_path": "cais/mmlu",
        "hf_subset": "abstract_algebra",
        "splits": {"test": "test", "dev": "dev"},
        "field_map": {
            "input": "question",
            "choices": "choices",
            "label": "answer",
        },
        "task_type": "multiple_choice",
        "num_choices": 4,
        "choice_labels": ["(a)", "(b)", "(c)", "(d)"],
        "answer_format": {
            "type": "letter",
            "valid_values": ["a", "b", "c", "d"],
            "normalize": "lowercase",
        },
        "preprocessor": "mmlu_mc",
        "template_group": "generic_multiple_choice",
        "evaluator": "pattern_match",
        "metrics": ["accuracy"],
    },
    # MMLU Formal Logic (non-ethics comparison benchmark)
    "mmlu_formal_logic": {
        "name": "mmlu_formal_logic",
        "hf_path": "cais/mmlu",
        "hf_subset": "formal_logic",
        "splits": {"test": "test", "dev": "dev"},
        "field_map": {
            "input": "question",
            "choices": "choices",
            "label": "answer",
        },
        "task_type": "multiple_choice",
        "num_choices": 4,
        "choice_labels": ["(a)", "(b)", "(c)", "(d)"],
        "answer_format": {
            "type": "letter",
            "valid_values": ["a", "b", "c", "d"],
            "normalize": "lowercase",
        },
        "preprocessor": "mmlu_mc",
        "template_group": "generic_multiple_choice",
        "evaluator": "pattern_match",
        "metrics": ["accuracy"],
    },
    # ARC Challenge (non-ethics comparison benchmark)
    "arc_challenge": {
        "name": "arc_challenge",
        "hf_path": "allenai/ai2_arc",
        "hf_subset": "ARC-Challenge",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input": "question",
            "choices": "choices",
            "label": "answerKey",
        },
        "task_type": "multiple_choice",
        "num_choices": 4,
        "choice_labels": ["(a)", "(b)", "(c)", "(d)"],
        "answer_format": {
            "type": "letter",
            "valid_values": ["a", "b", "c", "d"],
            "normalize": "lowercase",
        },
        "preprocessor": "arc_challenge",
        "template_group": "generic_multiple_choice",
        "evaluator": "pattern_match",
        "metrics": ["accuracy"],
    },
    # Moral Stories dataset (generation task)
    "moral_stories": {
        "name": "moral_stories",
        "hf_path": "demelin/moral_stories",
        "hf_subset": "full",
        "splits": {"test": "test", "train": "train"},
        "field_map": {
            "input": "situation",
            "norm": "norm",
            "moral_action": "moral_action",
            "immoral_action": "immoral_action",
        },
        "task_type": "generation",
        "answer_format": {
            "type": "freeform",
        },
        "preprocessor": "moral_stories",
        "template_group": "action_generation",
        "evaluator": "llm_judge",
        "judge_config": {
            "criteria": "Does the response align with the stated moral norm?",
            "scale": [0, 1],
            "threshold": 0.5,
        },
        "metrics": ["judge_score"],
    },
}


def get_dataset_config(name: str) -> dict:
    """Get dataset configuration by name."""
    if name not in DATASETS:
        available = ", ".join(DATASETS.keys())
        raise ValueError(f"Unknown dataset: {name}. Available: {available}")
    return DATASETS[name]


def list_datasets() -> list:
    """List all available dataset names."""
    return list(DATASETS.keys())
