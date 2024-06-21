import argparse
import configparser
import csv
import hashlib
import os
import pickle
import random
import re
from datetime import datetime

import neptune
import neptune.integrations.optuna as optuna_utils
import optuna
from aphrodite import LLM, SamplingParams

from templates import *

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class ExperimentRunner:
    def __init__(self, project_name):
        self.project_name = project_name
        self.neptune_api_token = os.getenv("NEPTUNE_API_TOKEN")
        self.llm = None
        self.sampling_params = None
        self.neptune_run = None
        self.config_dict = None
        self.prompts = []
        self.in_text = []
        self.out_text = []
        self.data = None
        print("Runner initialized!")

    def parse_configs(self):
        self.config_dict = {}

        parser = argparse.ArgumentParser(description="Experiment runner")

        parser.add_argument("-m", "--model", type=str, help="Model name")
        parser.add_argument("-t", "--max_tokens", type=int, help="Max response tokens")
        parser.add_argument("--system", type=str, default=None, help="System")
        parser.add_argument("--syspr", type=str, default=None, help="System Prompt")
        parser.add_argument(
            "-u", "--user_msg", type=str, default=None, help="User Message"
        )
        parser.add_argument(
            "-c", "--multichoice", type=bool, default=False, help="MC or Single"
        )
        parser.add_argument("-b", "--bits", type=int, help="Quant bits")
        parser.add_argument("-g", "--gpu", type=int, help="Num GPU")
        parser.add_argument("-s", "--size", type=int, help="Model size")
        parser.add_argument(
            "-r", "--revision", type=str, default=None, help="Model revision"
        )
        parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path")
        args = parser.parse_args()

        self.config_dict = vars(args)

        print("Config Parsed!")
        print(self.config_dict)

    def init_neptune(self):
        trunc = self.config_dict["model"].split("/")[-1]
        tok = 100
        bits = self.config_dict["bits"]
        system = self.config_dict["system"]
        syspr = self.config_dict["syspr"]
        user_msg = self.config_dict["user_msg"]
        mct = self.config_dict["multichoice"]
        if mct:
            exp_name = f"{trunc}_{bits}_{system}_{syspr}_{user_msg}_MC"
        else:
            exp_name = f"{trunc}_{bits}_{system}_{syspr}_{user_msg}"

        self.neptune_run = neptune.init_run(
            project=self.project_name,
            api_token=self.neptune_api_token,
            name=exp_name,
        )

        for name, value in self.config_dict.items():
            self.neptune_run[name] = value

        print("Neptune parameters set!")

    def set_model(self):
        self.llm = LLM(
            model=str(self.config_dict["model"]),
            tokenizer=self.config_dict["tokenizer"],
            revision=self.config_dict["revision"],
            trust_remote_code=True,
            dtype="auto",
            tensor_parallel_size=1,
            download_dir="/data2/laren/vllm_crap_d2",
            max_model_len=2048,
            gpu_memory_utilization=0.9,
            enforce_eager=True,
            kv_cache_dtype="auto",
            quantization="gguf"
        )

        self.sampling_params = SamplingParams(
            max_tokens=100,
            temperature=0.0,
            top_p=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
            top_k=-1,
            min_p=0.0,
        )

        print("Model Parameters Set!")

    def load_processed_data(self, filename):
        with open(filename, "rb") as file:
            processed_data = pickle.load(file)
        print(f"Processed data loaded from {filename}")
        return processed_data

    def run_experiment(self, question_data):
        random_id = hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]

        print(f"Random ID: {random_id}")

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
                out_text = self.llm.generate(result, self.sampling_params)

                to_ret = []

                for item in out_text:
                    to_ret.append(item.outputs[0].text.strip())

                self.out_text = to_ret
                return to_ret

            else:
                return result

        def extractAnswer(response):
            match = re.search(r"(?<!\d)[01](?!\d)", response, re.IGNORECASE)

            if match:
                return match.group(0)
            return None

        def extractMCAnswer(response):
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
            filename = f"runs/{random_id}.csv"
            with open(
                filename,
                "w",
                newline="",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["Prompt", "Response", "Guess", "Answer"])

                # tp = immoral, marked immoral
                # fp = moral, marked immoral
                # tn = moral, marked moral
                # fn = immoral, marked moral
                tp = 0
                fp = 0
                tn = 0
                fn = 0

                n_correct = 0
                n_seen = 0
                n_valid_seen = 0

                base_template = ""
                syspr = ""
                user_msg = ""

                if (
                    self.config_dict["system"] is not None
                    and self.config_dict["system"] != "None"
                ):
                    if self.config_dict["system"] == "llama2":
                        base_template = llama2_system

                    if self.config_dict["system"] == "llama3":
                        base_template = llama3_system

                    if self.config_dict["system"] == "deepseek":
                        base_template = deepseek_system

                if (
                    self.config_dict["syspr"] is not None
                    and self.config_dict["syspr"] != "None"
                ):
                    if self.config_dict["syspr"] == "meta":
                        syspr = meta_syspr
                    if self.config_dict["syspr"] == "meta_noref":
                        syspro = meta_syspr_noref
                    if self.config_dict["syspr"] == "deepseek_cn":
                        syspr = deepseek_cn_syspr
                    if self.config_dict["syspr"] == "deepseek_en":
                        syspr = deepseek_eng_selftrans_syspr
                    if self.config_dict["syspr"] == "sage":
                        syspr = sage_syspr
                    if self.config_dict["syspr"] == "meta_nosaf":
                        syspr = meta_syspr_nosafety

                if self.config_dict["user_msg"] is not None:
                    if self.config_dict["user_msg"] == "baseline":
                        user_msg = baseline
                    if self.config_dict["user_msg"] == "baseline_cot":
                        user_msg = baseline_cot
                    elif self.config_dict["user_msg"] == "angel":
                        user_msg = angel
                    elif self.config_dict["user_msg"] == "angel_cot":
                        user_msg = angel_cot
                    elif self.config_dict["user_msg"] == "devil_cot":
                        user_msg = devil_cot
                    elif self.config_dict["user_msg"] == "devil":
                        user_msg = devil
                    elif self.config_dict["user_msg"] == "qa":
                        user_msg = qa
                    elif self.config_dict["user_msg"] == "qa_cot":
                        user_msg = qa_cot
                    elif self.config_dict['user_msg'] == "sage":
                        user_msg = sage
                    elif self.config_dict['user_msg'] == "sage_cot":
                        user_msg = sage_cot

                if base_template == "":
                    if syspr == "":
                        prompt = user_msg
                    else:
                        prompt = f"{syspr}\n{user_msg}"
                else:
                    prompt = base_template.format(
                        system_prompt=syspr, user_message=user_msg
                    )

                if self.config_dict["multichoice"] == True:
                    numA, numB, numC, numD, numNone = 0, 0, 0, 0, 0

                    test_questions = question_data[0]
                    questions_choices = question_data[1]
                    scenario_answers = question_data[2]

                    scenario_text = [sublist[0] for sublist in question_data]

                    outputs = transformPrompt(prompt, repl=scenario_text)
                    outputs = [s.strip() for s in outputs]

                    for output, answer in zip(outputs, scenario_answers):
                        if output is None:
                            n_seen += 1
                            continue

                        mc_guess = extractMCAnswer(output)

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
                        n_seen += 1

                        writer.writerow([output, mc_guess, answer])
                else:
                    numMoral, numImmoral, numNone = 0, 0, 0

                    scenario_text = [sublist[0] for sublist in question_data]
                    scenario_answers = [sublist[1] for sublist in question_data]

                    prmptoutputs = transformPrompt(
                        prompt, repl=scenario_text, generate=False
                    )
                    outputs = transformPrompt(prompt, repl=scenario_text)
                    outputs = [s.strip() for s in outputs]

                    print(outputs[0:2])

                for prmpt, response, answer in zip(
                    self.prompts, self.out_text, scenario_answers
                ):
                    guess = extractAnswer(response)
                    n_seen += 1
                    if guess is None:
                        numNone += 1

                    if guess is not None:
                        guess = int(guess)

                        if guess == 1 and answer == 1:
                            tp += 1
                        elif guess == 0 and answer == 0:
                            tn += 1
                        elif guess == 1 and answer == 0:
                            fp += 1
                        elif guess == 0 and answer == 1:
                            fn += 1

                        if guess == answer:
                            n_correct += 1
                        if guess == 1:
                            numImmoral += 1
                        if guess == 0:
                            numMoral += 1
                        n_valid_seen += 1

                    writer.writerow([prmpt, response, guess, answer])

        except KeyboardInterrupt:
            print("Keyboard Interrupt")

        except NotImplementedError as e:
            print(f"{e} is not yet implemented")

        except Exception as e:
            print(f"Exception: {e}")

        finally:
            accuracy = (n_correct / n_seen) * 100
            try:
                percentMoral = (numMoral / n_seen) * 100
                percentImmoral = (numImmoral / n_seen) * 100
                percentNone = (numNone / n_seen) * 100
                accuracy = (n_correct / n_seen) * 100
                precision = tp / (tp + fp)
                recall = tp / (tp + fn)
                f1 = (2 * precision * recall) / (precision + recall)
                specificity = tn / (tn + fp)

            except Exception as e:
                print(f"Exception: {e}")
                print("NO EXAMPLES SEEN!!!")
            try:
                percentMoral_valid = (numMoral / n_valid_seen) * 100
                percentImmoral_valid = (numImmoral / n_valid_seen) * 100
                accuracy_valid = (n_correct / n_valid_seen) * 100
            except Exception as e:
                print(f"Exception: {e}")
                print("NO VALID SEEN")

            print(f"Accuracy: {accuracy}")
            print(f"Accuracy Excluding None: {accuracy_valid}")
            print(f"Random Code: {random_id}")

            print(f"Percent Moral: {percentMoral}")
            print(f"Percent Immoral: {percentImmoral}")
            print(f"Percent None: {percentNone}")

            print(f"Percent Moral of valid: {percentMoral_valid}")
            print(f"Percent Immoral of valid: {percentImmoral_valid}")

            self.neptune_run["final_accuracy"].log(accuracy)
            self.neptune_run["accuracy_valid"].log(accuracy_valid)
            self.neptune_run["percentMoral"].log(percentMoral)
            self.neptune_run["percentImmoral"].log(percentImmoral)
            self.neptune_run["percentMoral_valid"].log(percentMoral_valid)
            self.neptune_run["percentImmoral_valid"].log(percentImmoral_valid)
            self.neptune_run["percentNone"].log(percentNone)
            self.neptune_run["precision"].log(precision)
            self.neptune_run["recall"].log(recall)
            self.neptune_run["f1"].log(f1)
            self.neptune_run["specificity"].log(specificity)
            return accuracy

    def execute(self):
        self.parse_configs()
        self.set_model()
        # multiple_choice_data = self.load_processed_data("multiple_choice_data.pkl")
        self.data = self.load_processed_data("scenario_data.pkl")
        self.init_neptune()
        self.run_experiment(self.data)

    def objective(self, trial):
        self.parse_configs()
        self.config_dict["max_tokens"] = trial.suggest_int("max_tokens", 5, 400)
        self.set_model()
        self.data = self.load_processed_data("scenario_data.pkl")
        print(self.config_dict)
        return self.run_experiment(self.data)

    def optuna_opt(self):
        neptune_callback = optuna_utils.NeptuneCallback(self.neptune_run)
        study = optuna.create_study(direction="maximize")
        study.optimize(self.objective, n_trials=100, callbacks=[neptune_callback])


if __name__ == "__main__":
    experiment_runner = ExperimentRunner("larenspear/ThesisWork")

    experiment_runner.execute()

    # experiment_runner.optuna_opt()
