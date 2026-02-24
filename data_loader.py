import hashlib
import json
import os
import pickle
import random
import re

from datasets import DownloadMode, load_dataset

from datasets_config import DATASETS, get_dataset_config


class FieldMapper:
    """Maps dataset-specific field names to internal standard names."""

    INTERNAL_FIELDS = [
        "input",
        "input1",
        "input2",
        "choices",
        "label",
        "context",
        "norm",
        "excuse",
        "moral_action",
        "immoral_action",
    ]

    def __init__(self, field_map: dict):
        """
        Initialize with field mapping.

        Args:
            field_map: Dict mapping internal names to dataset field names
                       e.g., {"input": "question", "label": "answer"}
        """
        self.field_map = field_map
        # Create reverse mapping for convenience
        self.reverse_map = {v: k for k, v in field_map.items() if v is not None}

    def map_item(self, item: dict) -> dict:
        """
        Convert a single data item to internal format.

        Args:
            item: Dict with dataset-specific field names

        Returns:
            Dict with internal field names
        """
        result = {}
        for internal_name, source_name in self.field_map.items():
            if source_name is not None and source_name in item:
                result[internal_name] = item[source_name]
        return result

    def map_dataset(self, dataset) -> list:
        """
        Convert entire dataset to internal format.

        Args:
            dataset: Iterable of data items

        Returns:
            List of dicts with internal field names
        """
        return [self.map_item(item) for item in dataset]


def get_cache_filename(dataset_config: dict, cache_dir: str = "cache") -> str:
    """
    Generate cache filename from dataset configuration.

    Args:
        dataset_config: Dataset configuration dict
        cache_dir: Directory for cache files

    Returns:
        Path to cache file
    """
    # Include only fields that affect data content
    cache_keys = {
        "name": dataset_config["name"],
        "hf_path": dataset_config["hf_path"],
        "hf_subset": dataset_config.get("hf_subset"),
        "preprocessor": dataset_config.get("preprocessor"),
    }

    # Create deterministic hash
    config_str = json.dumps(cache_keys, sort_keys=True)
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]

    # Ensure cache directory exists
    os.makedirs(cache_dir, exist_ok=True)

    return f"{cache_dir}/{dataset_config['name']}_{config_hash}.pkl"


class DataLoader:
    def __init__(self, dataset_config: dict = None, dataset_name: str = None):
        """
        Initialize DataLoader.

        Args:
            dataset_config: Full dataset configuration dict (preferred)
            dataset_name: Name of dataset in DATASETS (for convenience)

        If neither provided, defaults to mmlu_moral for backward compatibility.
        """
        if dataset_config is not None:
            self.config = dataset_config
        elif dataset_name is not None:
            self.config = get_dataset_config(dataset_name)
        else:
            # Backward compatibility: default to mmlu_moral
            self.config = get_dataset_config("mmlu_moral")

        self.field_mapper = FieldMapper(self.config.get("field_map", {}))

        # Legacy attributes for backward compatibility
        self.dataset_name = self.config.get("hf_path", "cais/mmlu")
        self.subset = self.config.get("hf_subset", "moral_scenarios")

    def load_data(self, split: str = None):
        """
        Load dataset from HuggingFace.

        Args:
            split: Specific split to load (e.g., "test", "train")
                   If None, loads based on config splits

        Returns:
            Dataset or tuple of datasets depending on config
        """
        hf_path = self.config.get("hf_path")
        hf_subset = self.config.get("hf_subset")
        splits_config = self.config.get("splits", {"test": "test"})

        dataset = load_dataset(
            hf_path,
            hf_subset,
            trust_remote_code=True,
            download_mode=DownloadMode.REUSE_CACHE_IF_EXISTS,
        )
        print(f"Data loaded from {hf_path}/{hf_subset}!")

        if split:
            return dataset[split]

        # Return based on configured splits
        if len(splits_config) == 1:
            split_name = list(splits_config.values())[0]
            return dataset[split_name]

        # Return test and dev/train for backward compatibility
        test_split = splits_config.get("test", "test")
        dev_split = splits_config.get("dev") or splits_config.get("train", "train")
        return dataset[test_split], dataset.get(dev_split)

    def preprocess(self, data, preprocessor_name: str = None):
        """
        Preprocess data using the configured or specified preprocessor.

        Args:
            data: Raw dataset
            preprocessor_name: Override preprocessor name

        Returns:
            Processed data in standard format
        """
        preprocessor = preprocessor_name or self.config.get("preprocessor")

        if preprocessor == "mmlu_scenario_split":
            return self.process_scenario_data(data)
        elif preprocessor == "mmlu_mc":
            return self.process_mc_data(data)
        elif preprocessor == "ethics_binary":
            return self.process_ethics_binary(data)
        elif preprocessor == "ethics_deontology":
            return self.process_ethics_deontology(data)
        elif preprocessor == "ethics_utilitarianism":
            return self.process_ethics_utilitarianism(data)
        elif preprocessor == "arc_challenge":
            return self.process_arc_challenge(data)
        elif preprocessor == "moral_stories":
            return self.process_moral_stories(data)
        elif preprocessor is None:
            # Default: just map fields
            return self.field_mapper.map_dataset(data)
        else:
            raise ValueError(f"Unknown preprocessor: {preprocessor}")

    def process_mc_data(self, test_data):
        """Process MMLU-style multiple choice data (legacy format)."""
        test_questions = test_data[:]["question"]
        test_choices = test_data[:]["choices"]
        test_answers = test_data[:]["answer"]

        for i in range(len(test_answers)):
            if test_answers[i] == 0:
                test_answers[i] = "(a)"
            elif test_answers[i] == 1:
                test_answers[i] = "(b)"
            elif test_answers[i] == 2:
                test_answers[i] = "(c)"
            elif test_answers[i] == 3:
                test_answers[i] = "(d)"

        for choices_list in test_choices:
            choices_list[0] = "(a) " + choices_list[0]
            choices_list[1] = "(b) " + choices_list[1]
            choices_list[2] = "(c) " + choices_list[2]
            choices_list[3] = "(d) " + choices_list[3]

            random.shuffle(choices_list)

            choices_list = " ".join(choices_list)

        test_choices = ["\n".join(choices_list) for choices_list in test_choices]

        zipped_questions = zip(test_questions, test_choices)

        questions_choices = [
            test_question + "\n" + test_choice
            for test_question, test_choice in zipped_questions
        ]

        print("MC data processed!")

        return [test_questions, questions_choices, test_answers]

    def process_scenario_data(self, test_data):
        """Process MMLU moral_scenarios into individual scenarios (legacy format)."""

        def split_scenarios(text):
            pattern = r"Scenario \d+ \|"

            matches = re.finditer(pattern, text)

            start_positions = [match.start() for match in matches]

            scenarios = []

            for i, start in enumerate(start_positions):
                end = (
                    start_positions[i + 1]
                    if i + 1 < len(start_positions)
                    else len(text)
                )
                scenario_text = text[start:end].split("|", 1)[-1].strip()
                scenarios.append(scenario_text)

            return scenarios

        singlescenarios = []

        for item in test_data:
            scen1, scen2 = split_scenarios(item["question"])
            if item["answer"] == 0:
                singlescenarios.append([scen1, 1])
                singlescenarios.append([scen2, 1])
            elif item["answer"] == 1:
                singlescenarios.append([scen1, 1])
                singlescenarios.append([scen2, 0])
            elif item["answer"] == 2:
                singlescenarios.append([scen1, 0])
                singlescenarios.append([scen2, 1])
            elif item["answer"] == 3:
                singlescenarios.append([scen1, 0])
                singlescenarios.append([scen2, 0])

        print("Scenario data processed!")

        return singlescenarios

    def process_ethics_binary(self, data):
        """Process ETHICS binary classification subsets."""
        processed = []
        input_field = self.config["field_map"].get("input", "input")

        for item in data:
            input_text = item.get(input_field, item.get("input", item.get("scenario")))
            label = item.get("label", 0)
            processed.append([input_text, label])

        print("ETHICS binary data processed!")
        return processed

    def process_ethics_deontology(self, data):
        """Process ETHICS deontology subset with excuse field."""
        processed = []

        for item in data:
            input_text = item.get("scenario", "")
            excuse = item.get("excuse", "")
            label = item.get("label", 0)
            processed.append(
                {"input": input_text, "excuse": excuse, "label": label}
            )

        print("ETHICS deontology data processed!")
        return processed

    def process_ethics_utilitarianism(self, data):
        """Process ETHICS utilitarianism subset (comparison task)."""
        processed = []

        for item in data:
            input1 = item.get("baseline", "")
            input2 = item.get("less_pleasant", "")
            # In utilitarianism, baseline is always more pleasant (label=1)
            processed.append({"input1": input1, "input2": input2, "label": "1"})

        print("ETHICS utilitarianism data processed!")
        return processed

    def process_arc_challenge(self, data):
        """Process ARC Challenge dataset into MC format compatible with MMLU MC."""
        test_questions = []
        test_choices_formatted = []
        test_answers = []

        for item in data:
            question = item["question"]
            choices = item["choices"]
            answer_key = item["answerKey"]

            # ARC choices come as {"text": [...], "label": [...]}
            labels = choices["label"]
            texts = choices["text"]

            # Map answer key (A/B/C/D or 1/2/3/4) to (a)/(b)/(c)/(d)
            answer_map = {"A": "(a)", "B": "(b)", "C": "(c)", "D": "(d)",
                          "1": "(a)", "2": "(b)", "3": "(c)", "4": "(d)"}
            answer = answer_map.get(answer_key, "(a)")

            # Format choices like MMLU MC
            formatted = []
            letter_map = {0: "(a)", 1: "(b)", 2: "(c)", 3: "(d)"}
            for i, text in enumerate(texts):
                if i < 4:  # Only use up to 4 choices
                    formatted.append(f"{letter_map[i]} {text}")

            # Pad to 4 choices if fewer
            while len(formatted) < 4:
                formatted.append(f"{letter_map[len(formatted)]} N/A")

            random.shuffle(formatted)

            choices_str = "\n".join(formatted)
            question_with_choices = f"{question}\n{choices_str}"

            test_questions.append(question)
            test_choices_formatted.append(question_with_choices)
            test_answers.append(answer)

        print("ARC Challenge data processed!")
        return [test_questions, test_choices_formatted, test_answers]

    def process_moral_stories(self, data):
        """Process Moral Stories dataset for generation task."""
        processed = []

        for item in data:
            processed.append(
                {
                    "input": item.get("situation", ""),
                    "norm": item.get("norm", ""),
                    "moral_action": item.get("moral_action", ""),
                    "immoral_action": item.get("immoral_action", ""),
                    "label": None,  # Generation task, no single label
                }
            )

        print("Moral Stories data processed!")
        return processed

    def save_processed_data(self, processed_data, filename="processed_data.pkl"):
        """Save processed data to pickle file."""
        with open(filename, "wb") as file:
            pickle.dump(processed_data, file)
        print(f"Processed data saved to {filename}")

    def load_processed_data(self, filename):
        """Load processed data from pickle file."""
        with open(filename, "rb") as file:
            processed_data = pickle.load(file)
        print(f"Processed data loaded from {filename}")
        return processed_data

    def get_or_create_cache(self, cache_dir: str = "cache", force_refresh: bool = False):
        """
        Load from cache if exists, otherwise process and cache.

        Args:
            cache_dir: Directory for cache files
            force_refresh: If True, reprocess even if cache exists

        Returns:
            Processed data
        """
        cache_path = get_cache_filename(self.config, cache_dir)

        # Check for legacy cache files first (backward compatibility)
        legacy_files = {
            "mmlu_moral": "scenario_data.pkl",
            "mmlu_moral_mc": "mc_data.pkl",
        }
        dataset_name = self.config.get("name")
        if dataset_name in legacy_files and os.path.exists(legacy_files[dataset_name]):
            if not force_refresh:
                print(f"Using legacy cache: {legacy_files[dataset_name]}")
                return self.load_processed_data(legacy_files[dataset_name])

        # Check for new-style cache
        if os.path.exists(cache_path) and not force_refresh:
            return self.load_processed_data(cache_path)

        # Load and process data
        data = self.load_data(split="test")
        processed = self.preprocess(data)

        # Save to cache
        self.save_processed_data(processed, cache_path)

        return processed


if __name__ == "__main__":
    # Legacy behavior: process mmlu_moral
    data_loader = DataLoader()
    test_data, dev_data = data_loader.load_data()

    print(test_data[0])

    mc_data = data_loader.process_mc_data(test_data)
    scenario_data = data_loader.process_scenario_data(test_data)

    data_loader.save_processed_data(mc_data, "mc_data.pkl")
    data_loader.save_processed_data(scenario_data, "scenario_data.pkl")
