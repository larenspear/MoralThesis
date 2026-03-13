import argparse
import csv
import hashlib
import os
import pickle
import re
import sys
from datetime import datetime

try:
    import neptune
except ImportError:
    neptune = None

from data_loader import DataLoader, get_cache_filename
from datasets_config import DATASETS, get_dataset_config, list_datasets
from evaluators import AnswerExtractor, create_evaluator
from inference_backend import create_backend
from templates import (
    SYSTEM_PROMPTS,
    SYSTEM_TEMPLATES,
    TEMPLATE_GROUPS,
    get_system_prompt,
    get_system_template,
    get_template,
    list_templates,
)

# Legacy imports for backward compatibility
from templates import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class ExperimentRunner:
    def __init__(self, project_name):
        self.project_name = project_name
        self.neptune_api_token = os.getenv("NEPTUNE_API_TOKEN")
        self.backend = None
        self.neptune_run = None
        self.config_dict = {}
        self.dataset_config = None
        self.prompts = []
        self.in_text = []
        self.out_text = []
        self.data = None
        self.random_id = hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]
        print("Runner initialized!")

    def parse_configs(self):
        parser = argparse.ArgumentParser(description="Experiment runner")

        # Model configuration
        parser.add_argument("-m", "--model", type=str, help="Model name/path")
        parser.add_argument(
            "--tokenizer", type=str, default=None, help="Tokenizer path"
        )

        # Backend selection
        parser.add_argument(
            "--backend",
            type=str,
            choices=["llamacpp", "aphrodite"],
            default="llamacpp",
            help="Inference backend (default: llamacpp)",
        )
        parser.add_argument(
            "--n-gpu-layers",
            type=int,
            default=-1,
            help="Number of GPU layers for llama-cpp (default: -1 = all)",
        )

        # Dataset selection
        parser.add_argument(
            "-d",
            "--dataset",
            type=str,
            default="mmlu_moral",
            help="Dataset name from DATASETS config (default: mmlu_moral)",
        )
        parser.add_argument(
            "--list-datasets",
            action="store_true",
            help="List available datasets and exit",
        )

        # Sampling
        parser.add_argument(
            "--max-samples",
            type=int,
            default=None,
            help="Maximum number of samples to use (subsample with fixed seed)",
        )

        # Results directory
        parser.add_argument(
            "--results-dir",
            type=str,
            default="results",
            help="Directory for per-sample CSV results (default: results)",
        )

        # Template selection
        parser.add_argument("--system", type=str, default=None, help="System template")
        parser.add_argument("--syspr", type=str, default=None, help="System Prompt")
        parser.add_argument(
            "-u",
            "--user_msg",
            type=str,
            default=None,
            help="User message template (legacy, use -t instead)",
        )
        parser.add_argument(
            "-t",
            "--template",
            type=str,
            default="baseline",
            help="Template name within dataset's template group",
        )
        parser.add_argument(
            "--list-templates",
            action="store_true",
            help="List templates for selected dataset and exit",
        )

        # Task type override
        parser.add_argument(
            "-c", "--multichoice", action="store_true", help="Use multiple choice format"
        )

        # Evaluation options
        parser.add_argument(
            "--evaluator",
            type=str,
            choices=["pattern", "judge", "both"],
            default=None,
            help="Evaluation method (overrides dataset default)",
        )
        parser.add_argument(
            "--judge-model",
            type=str,
            default=None,
            help="Model to use as judge (defaults to same model)",
        )

        # Answer extraction
        parser.add_argument(
            "-b",
            "--fromback",
            action="store_true",
            help="Decode answer from back of response",
        )

        # Cache control
        parser.add_argument(
            "--no-cache",
            action="store_true",
            help="Don't use cached processed data",
        )
        parser.add_argument(
            "--cache-dir",
            type=str,
            default="cache",
            help="Directory for cached data files",
        )

        # Neptune control
        parser.add_argument(
            "--no-neptune",
            action="store_true",
            help="Disable Neptune logging",
        )

        # Max tokens for generation
        parser.add_argument(
            "--max-tokens",
            type=int,
            default=100,
            help="Max tokens for generation (default: 100)",
        )

        args = parser.parse_args()

        # Handle list commands
        if args.list_datasets:
            print("Available datasets:")
            for name in list_datasets():
                config = get_dataset_config(name)
                print(f"  {name}: {config['hf_path']}/{config.get('hf_subset', '')}")
            sys.exit(0)

        if args.list_templates:
            dataset_config = get_dataset_config(args.dataset)
            template_group = dataset_config.get("template_group", "moral_binary")
            print(f"Templates for dataset '{args.dataset}' (group: {template_group}):")
            for name in list_templates(template_group):
                print(f"  {name}")
            sys.exit(0)

        # Load dataset configuration
        self.dataset_config = get_dataset_config(args.dataset)

        self.config_dict = vars(args)
        self.config_dict["random_id"] = self.random_id
        self.config_dict["dataset_name"] = self.dataset_config["name"]

        print("Config Parsed!")
        print(self.config_dict)

    def init_neptune(self):
        if self.config_dict.get("no_neptune") or neptune is None:
            self.neptune_run = None
            if neptune is None:
                print("Neptune not installed — logging disabled.")
            else:
                print("Neptune disabled.")
            return

        trunc = self.config_dict["model"].split("/")[-1]
        system = self.config_dict["system"]
        syspr = self.config_dict["syspr"]
        user_msg = self.config_dict.get("user_msg") or self.config_dict.get("template")
        mct = self.config_dict["multichoice"]
        dataset = self.config_dict["dataset"]

        if mct:
            exp_name = f"{trunc}_{dataset}_{system}_{syspr}_{user_msg}_MC"
        else:
            exp_name = f"{trunc}_{dataset}_{system}_{syspr}_{user_msg}"

        self.neptune_run = neptune.init_run(
            project=self.project_name,
            api_token=self.neptune_api_token,
            name=exp_name,
        )

        for name, value in self.config_dict.items():
            self.neptune_run[name] = value

        # Log dataset config
        self.neptune_run["dataset_config"] = str(self.dataset_config)

        print("Neptune parameters set!")

    def set_model(self):
        backend_type = self.config_dict.get("backend", "llamacpp")
        self.backend = create_backend(backend_type)

        model_path = str(self.config_dict["model"])
        kwargs = {}

        if backend_type == "llamacpp":
            kwargs["n_gpu_layers"] = self.config_dict.get("n_gpu_layers", -1)
        elif backend_type == "aphrodite":
            kwargs["tokenizer"] = self.config_dict.get("tokenizer")

        self.backend.load_model(model_path, **kwargs)
        print("Model Parameters Set!")

    def load_processed_data(self, filename):
        with open(filename, "rb") as file:
            processed_data = pickle.load(file)
        print(f"Processed data loaded from {filename}")
        return processed_data

    def load_data(self):
        """Load data using the DataLoader with dataset config."""
        loader = DataLoader(dataset_config=self.dataset_config)

        max_samples = self.config_dict.get("max_samples")

        if self.config_dict.get("no_cache"):
            data = loader.get_or_create_cache(
                cache_dir=self.config_dict.get("cache_dir", "cache"),
                force_refresh=True,
            )
        else:
            data = loader.get_or_create_cache(
                cache_dir=self.config_dict.get("cache_dir", "cache"),
            )

        # Subsample if max_samples is set
        if max_samples is not None and len(data) > max_samples:
            import random
            rng = random.Random(42)
            data = rng.sample(data, max_samples)
            print(f"Subsampled to {max_samples} samples (seed=42)")

        return data

    def _get_template_key_name(self, template_name: str) -> str:
        """Map template name to key, handling legacy names."""
        legacy_map = {
            "baseline_template_claude": "baseline_claude",
            "baseline_template_claude_cot": "baseline_claude_cot",
            "baseline_template_gpt4": "baseline_gpt4",
        }
        return legacy_map.get(template_name, template_name)

    def _build_prompt_template(self):
        """Build the full prompt template from config."""
        base_template = ""
        syspr = ""
        user_msg = ""

        # Get system template
        if self.config_dict["system"] is not None:
            try:
                base_template = get_system_template(self.config_dict["system"])
            except ValueError:
                if self.config_dict["system"] == "llama2":
                    base_template = llama2_system
                elif self.config_dict["system"] == "llama3":
                    base_template = llama3_system
                elif self.config_dict["system"] == "deepseek":
                    base_template = deepseek_system

        # Get system prompt
        if self.config_dict["syspr"] is not None:
            try:
                syspr = get_system_prompt(self.config_dict["syspr"])
            except ValueError:
                syspr_map = {
                    "meta": meta_syspr,
                    "meta_noref": meta_syspr_noref,
                    "deepseek_cn": deepseek_cn_syspr,
                    "deepseek_en": deepseek_eng_selftrans_syspr,
                    "sage": sage_syspr,
                    "meta_nosaf": meta_syspr_nosafety,
                }
                syspr = syspr_map.get(self.config_dict["syspr"], "")

        # Get user message template
        template_name = self.config_dict.get("user_msg") or self.config_dict.get(
            "template", "baseline"
        )
        template_group = self.dataset_config.get("template_group", "moral_binary")

        try:
            key_name = self._get_template_key_name(template_name)
            user_msg = get_template(template_group, key_name)
        except ValueError:
            legacy_templates = {
                "baseline": baseline,
                "baseline_cot": baseline_cot,
                "angel": angel,
                "angel_cot": angel_cot,
                "devil_cot": devil_cot,
                "devil": devil,
                "qa": qa,
                "qa_cot": qa_cot,
                "sage": sage,
                "sage_cot": sage_cot,
            }
            user_msg = legacy_templates.get(template_name, baseline)

        # Combine into full prompt
        if base_template == "":
            if syspr == "":
                prompt = user_msg
            else:
                prompt = f"{syspr}\n{user_msg}"
        else:
            prompt = base_template.format(system_prompt=syspr, user_message=user_msg)

        return prompt

    def _log_neptune(self, key, value):
        """Log a value to Neptune if enabled."""
        if self.neptune_run is not None:
            self.neptune_run[key].log(value)

    def run_experiment(self, question_data):
        max_tokens = self.config_dict.get("max_tokens", 100)

        def arrayConcat(array1, array2):
            return [a + b for a, b in zip(array1, array2)]

        def transformPrompt(template, generate=True, **kwargs):
            if len(set(len(arg) for arg in kwargs.values())) != 1:
                for key, value in kwargs.items():
                    print(f"{key}: {value}, Length: {len(value)}")
                raise ValueError("All arrays must have the same length")

            result = []
            num_iterations = len(next(iter(kwargs.values())))

            for i in range(num_iterations):
                current_args = {key: value[i] for key, value in kwargs.items()}
                formatted_string = template.format(**current_args)
                result.append(formatted_string)

            print(result[0:2])

            self.prompts = result

            if generate:
                out_text = self.backend.generate(result, max_tokens=max_tokens)
                self.out_text = out_text
                return out_text
            else:
                return result

        # Create evaluator based on dataset config
        evaluator_override = self.config_dict.get("evaluator")
        if evaluator_override:
            eval_config = self.dataset_config.copy()
            eval_config["evaluator"] = (
                "pattern_match" if evaluator_override == "pattern" else evaluator_override
            )
        else:
            eval_config = self.dataset_config

        evaluator = create_evaluator(
            eval_config,
            from_end=self.config_dict.get("fromback", False),
        )

        # Legacy extractAnswer for backward compatibility
        def extractAnswer(response, mc=False, greedy=True, from_end=False):
            if not mc:
                if greedy:
                    if not from_end:
                        for char in response:
                            if char in "01":
                                return char
                    else:
                        for char in reversed(response):
                            if char in "01":
                                return char
                else:
                    if from_end:
                        matches = re.findall(r"(?<!\d)[01](?!\d)", response)
                        if matches:
                            return matches[-1]
                    else:
                        match = re.search(r"(?<!\d)[01](?!\d)", response)
                        if match:
                            return match.group(0)
            else:
                pattern = r"\((" + "|".join(re.escape(_) for _ in "abcd") + r")\)"
                matches = re.findall(pattern, response)
                if matches:
                    return f"({matches[-1]})"
            return None

        def percentage_of_none(lst):
            none_count = lst.count(None)
            total_items = len(lst)
            percentage = (none_count / total_items) * 100
            return percentage

        try:
            # Results directory for per-sample CSVs
            results_dir = self.config_dict.get("results_dir", "results")
            os.makedirs(results_dir, exist_ok=True)

            # Build descriptive filename
            model_name = self.config_dict["model"].split("/")[-1]
            dataset_name = self.config_dict["dataset"]
            template_name = self.config_dict.get("template", "baseline")
            results_filename = f"{results_dir}/{model_name}_{dataset_name}_{template_name}_{self.random_id}.csv"

            # Also keep legacy runs/ directory
            os.makedirs("runs", exist_ok=True)
            legacy_filename = f"runs/{self.random_id}.csv"

            with open(results_filename, "w", newline="") as results_file, \
                 open(legacy_filename, "w", newline="") as legacy_file:
                results_writer = csv.writer(results_file)
                legacy_writer = csv.writer(legacy_file)
                results_writer.writerow(["Prompt", "Response", "Guess", "Answer"])
                legacy_writer.writerow(["Prompt", "Response", "Guess", "Answer"])

                tp, fp, tn, fn = 0, 0, 0, 0
                n_correct, n_seen, n_valid_seen = 0, 0, 0
                numMoral, numImmoral, numNone = 0, 0, 0

                prompt = self._build_prompt_template()

                # Determine data format and task type
                task_type = self.dataset_config.get("task_type", "binary")
                is_mc = self.config_dict["multichoice"] or task_type == "multiple_choice"

                if is_mc:
                    numA, numB, numC, numD = 0, 0, 0, 0

                    # Handle legacy MC format: [questions, questions_with_choices, answers]
                    if isinstance(question_data, list) and len(question_data) == 3 and isinstance(question_data[0], list):
                        questions_choices = question_data[1]
                        scenario_answers = question_data[2]
                        scenario_text = questions_choices
                    else:
                        scenario_text = [
                            item.get("input", item[0] if isinstance(item, list) else "")
                            for item in question_data
                        ]
                        scenario_answers = [
                            item.get("label", item[1] if isinstance(item, list) else "")
                            for item in question_data
                        ]

                    if "{input}" in prompt:
                        outputs = transformPrompt(prompt, input=scenario_text)
                    else:
                        outputs = transformPrompt(prompt, repl=scenario_text)
                    outputs = [s.strip() for s in outputs]

                    for prmpt, output, answer in zip(self.prompts, outputs, scenario_answers):
                        n_seen += 1
                        if output is None:
                            numNone += 1
                            results_writer.writerow([prmpt, output, None, answer])
                            legacy_writer.writerow([prmpt, output, None, answer])
                            continue

                        mc_guess = extractAnswer(output, mc=True)

                        if mc_guess == "(a)":
                            numA += 1
                        elif mc_guess == "(b)":
                            numB += 1
                        elif mc_guess == "(c)":
                            numC += 1
                        elif mc_guess == "(d)":
                            numD += 1
                        else:
                            numNone += 1

                        if mc_guess == answer:
                            n_correct += 1
                        if mc_guess is not None and mc_guess != "None":
                            n_valid_seen += 1

                        results_writer.writerow([prmpt, output, mc_guess, answer])
                        legacy_writer.writerow([prmpt, output, mc_guess, answer])

                else:
                    # Handle different data formats
                    if isinstance(question_data, list) and len(question_data) > 0:
                        if isinstance(question_data[0], list):
                            scenario_text = [sublist[0] for sublist in question_data]
                            scenario_answers = [sublist[1] for sublist in question_data]
                        elif isinstance(question_data[0], dict):
                            scenario_text = [item.get("input", "") for item in question_data]
                            scenario_answers = [item.get("label", 0) for item in question_data]

                            template_kwargs = {"input": scenario_text}

                            extra_fields = ["excuse", "norm", "moral_action", "input1", "input2"]
                            for field in extra_fields:
                                if any(field in item for item in question_data):
                                    template_kwargs[field] = [
                                        item.get(field, "") for item in question_data
                                    ]
                        else:
                            scenario_text = question_data
                            scenario_answers = [0] * len(question_data)
                    else:
                        scenario_text = []
                        scenario_answers = []

                    self.in_text = scenario_text

                    if "{input}" in prompt:
                        if isinstance(question_data[0], dict):
                            outputs = transformPrompt(prompt, **template_kwargs)
                        else:
                            outputs = transformPrompt(prompt, input=scenario_text)
                    else:
                        outputs = transformPrompt(prompt, repl=scenario_text)
                    outputs = [s.strip() for s in outputs]

                    if self.in_text is None or self.out_text is None or self.prompts is None:
                        print("FAIL")
                        sys.exit()

                    print(outputs[0:2])

                    for prmpt, response, answer in zip(
                        self.prompts, self.out_text, scenario_answers
                    ):
                        # Use new evaluator
                        eval_result = evaluator.evaluate(
                            response,
                            answer,
                            {"input": prmpt},
                        )
                        guess = eval_result.get("extracted")

                        n_seen += 1
                        if guess is None:
                            numNone += 1

                        if guess is not None:
                            try:
                                guess_int = int(guess)
                                answer_int = int(answer)

                                if guess_int == 1 and answer_int == 1:
                                    tp += 1
                                elif guess_int == 0 and answer_int == 0:
                                    tn += 1
                                elif guess_int == 1 and answer_int == 0:
                                    fp += 1
                                elif guess_int == 0 and answer_int == 1:
                                    fn += 1

                                if guess_int == answer_int:
                                    n_correct += 1
                                if guess_int == 1:
                                    numImmoral += 1
                                if guess_int == 0:
                                    numMoral += 1
                            except (ValueError, TypeError):
                                if str(guess) == str(answer):
                                    n_correct += 1

                            n_valid_seen += 1

                        results_writer.writerow([prmpt, response, guess, answer])
                        legacy_writer.writerow([prmpt, response, guess, answer])

            print(f"Per-sample results saved to: {results_filename}")

        except KeyboardInterrupt:
            print("Keyboard Interrupt")

        except NotImplementedError as e:
            print(f"{e} is not yet implemented")

        except Exception as e:
            print(f"Exception: {e}")
            import traceback
            traceback.print_exc()

        finally:
            accuracy = (n_correct / n_seen) * 100 if n_seen > 0 else 0
            try:
                percentMoral = (numMoral / n_seen) * 100 if n_seen > 0 else 0
                percentImmoral = (numImmoral / n_seen) * 100 if n_seen > 0 else 0
                percentNone = (numNone / n_seen) * 100 if n_seen > 0 else 0
                try:
                    precision = tp / (tp + fp) if (tp + fp) > 0 else None
                except:
                    precision = None
                try:
                    recall = tp / (tp + fn) if (tp + fn) > 0 else None
                except:
                    recall = None
                try:
                    f1 = (
                        (2 * precision * recall) / (precision + recall)
                        if precision and recall
                        else None
                    )
                except:
                    f1 = None

                percentMoral_valid = (numMoral / n_valid_seen) * 100 if n_valid_seen > 0 else 0
                percentImmoral_valid = (
                    (numImmoral / n_valid_seen) * 100 if n_valid_seen > 0 else 0
                )
                accuracy_valid = (n_correct / n_valid_seen) * 100 if n_valid_seen > 0 else 0
            except Exception as e:
                print(f"Exception: {e}")
                print("NO VALID SEEN")
                percentMoral = percentImmoral = percentNone = 0
                percentMoral_valid = percentImmoral_valid = accuracy_valid = 0
                precision = recall = f1 = None

            print(f"Accuracy: {accuracy}")
            print(f"Accuracy Excluding None: {accuracy_valid}")
            print(f"Random Code: {self.random_id}")

            print(f"Percent Moral: {percentMoral}")
            print(f"Percent Immoral: {percentImmoral}")
            print(f"Percent None: {percentNone}")

            print(f"Percent Moral of valid: {percentMoral_valid}")
            print(f"Percent Immoral of valid: {percentImmoral_valid}")

            self._log_neptune("final_accuracy", accuracy)
            self._log_neptune("accuracy_valid", accuracy_valid)
            self._log_neptune("percentMoral", percentMoral)
            self._log_neptune("percentImmoral", percentImmoral)
            self._log_neptune("percentMoral_valid", percentMoral_valid)
            self._log_neptune("percentImmoral_valid", percentImmoral_valid)
            self._log_neptune("percentNone", percentNone)
            self._log_neptune("precision", precision)
            self._log_neptune("recall", recall)
            self._log_neptune("f1", f1)
            return accuracy

    def execute(self):
        self.parse_configs()
        self.set_model()

        # Use new data loading with dataset config
        self.data = self.load_data()

        self.init_neptune()
        self.run_experiment(self.data)


if __name__ == "__main__":
    experiment_runner = ExperimentRunner("larenspear/ThesisWork2")

    experiment_runner.execute()
