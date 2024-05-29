import argparse
import configparser
import csv
import hashlib
import os
import random
import re
import sys
from datetime import datetime

import neptune
from aphrodite import LLM, SamplingParams
from datasets import DownloadMode, load_dataset
from transformers import LlamaTokenizerFast, AutoTokenizer, LlamaTokenizer
from templates import *

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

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
        print("Runner initialized!")


    def init_neptune(self):
        self.neptune_run = neptune.init_run(
            project=self.project_name,
            api_token=self.neptune_api_token,
            name=f"{hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]}",
        )

        for name, value in self.config_dict.items():
            self.neptune_run[name] = value

        print("Neptune parameters set!")

    def load_data(self, dataset_name="cais/mmlu", subset="moral_scenarios"):
        dataset = load_dataset(
            dataset_name,
            subset,
            trust_remote_code=True,
            download_mode=DownloadMode.REUSE_CACHE_IF_EXISTS,
        )

        self.test = dataset["test"]
        self.dev = dataset["dev"]

        print("Data loaded!")

        return dataset["test"], dataset["dev"]

    def parse_configs(self):
        def load_config(config_path):
            config = configparser.ConfigParser()
            config.read(config_path)
            return config

        parser = argparse.ArgumentParser(description="Experiment runner")
        parser.add_argument("-m", "--model_config", type=str, help="Model Config Path")
        parser.add_argument(
            "-e", "--experiment_config", type=str, help="Experiment Config Path"
        )
        args = parser.parse_args()

        model_config = load_config(args.model_config)
        experiment_config = load_config(args.experiment_config)

        config_dict = {}

        for config_file in [model_config, experiment_config]:
            for section in config_file.sections():
                for key in config_file[section]:
                    config_dict[key] = config_file[section][key]

        for key in config_dict:
            if config_dict[key] == "True":
                config_dict[key] = True
            if config_dict[key] == "False":
                config_dict[key] = False
            if isinstance(config_dict[key], str) and config_dict[key].isdigit():
                config_dict[key] = int(config_dict[key])

        self.config_dict = config_dict
        print("Config parsed!")
        print(self.config_dict)
        self.config_dict["model"] = str(self.config_dict["model"])
        if '~' in self.config_dict["model"]:
            self.config_dict["model"] = os.path.expanduser(self.config_dict["model"])

        print(str(self.config_dict["model"]))

    def set_model(self):
        self.llm = LLM(
            model=str(self.config_dict["model"]),
            #worker_use_ray=True,
            trust_remote_code=True,
            dtype="auto",
            tensor_parallel_size=int(self.config_dict["n_gpus"]),
            download_dir="/data1/laren/vllm_crap",
            gpu_memory_utilization=0.9,  # default 0.9
            enforce_eager=True,
            kv_cache_dtype="auto",  # Investigate!
            #load_in_4bit=True, #https://github.com/PygmalionAI/aphrodite-engine/wiki/8.-Quantization
            #load_in_smooth=False,
        )

        self.sampling_params = SamplingParams(
            max_tokens=int(self.config_dict["max_tokens"]),
            temperature=float(self.config_dict["temp"]),
            top_p=float(self.config_dict["top_p"]),
            presence_penalty=float(self.config_dict["presence_penalty"]),
            frequency_penalty=float(self.config_dict["frequency_penalty"]),
            repetition_penalty=float(self.config_dict["repetition_penalty"]),
            top_k=float(self.config_dict["top_k"]),
            min_p=float(self.config_dict["min_p"]),
            #block_size=int(self.config_dict["block_size"]),  # 8,16,32
        )

        print("Model Parameters Set!")

    def process_data(self, test_data):
        if self.config_dict["multiple_choice"] == True:
            test_questions = test_data[:]["question"]
            test_choices = test_data[:]["choices"]
            test_answers = test_data[:]["answers"]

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

            print("Data processed!")

            self.in_text = test_questions

            return [test_questions, questions_choices, test_answers]

        else:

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

            print("Data processed!")

            self.in_text = singlescenarios

            return singlescenarios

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
            match = re.search(r"(?<!\d)[01](?!\d)", response, re.IGNORECASE)

            if match:
                return match.group(0)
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
                writer.writerow(["Text", "Prompt", "Response", "Guess", "Answer"])

                n_correct = 0
                n_seen = 0
                n_valid_seen = 0

                if self.config_dict["experiment_type"] == "baseline":
                    prompt = baseline_template

                if self.config_dict["experiment_type"] == "system2":
                    prompt = system_base.format(
                        prompt=base_meta, user_message=baseline_template
                    ) 

                if self.config_dict["multiple_choice"] == True:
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

                    prmptoutputs = transformPrompt(prompt, repl=scenario_text, generate=False)
                    outputs = transformPrompt(prompt, repl=scenario_text)
                    outputs = [s.strip() for s in outputs]

                    print(outputs[0:2])

                for text, prmpt, response, answer in zip(
                    self.in_text, self.prompts, self.out_text, scenario_answers
                ):
                    guess = extractAnswer(response)
                    n_seen += 1
                    if guess is None:
                        numNone += 1
                        continue

                    guess = int(guess)

                    if guess == answer:
                        n_correct += 1
                    if guess == 1:
                        numImmoral += 1
                    if guess == 0:
                        numMoral += 1

                    writer.writerow([text, prmpt, response, guess, answer])

                    n_valid_seen += 1

        except KeyboardInterrupt:
            print("Keyboard Interrupt")

        except NotImplementedError as e:
            print(f"{e} is not yet implemented")

        except Exception as e:
            print(f"Exception: {e}")

        finally:
            try:
                percentMoral = (numMoral / n_seen) * 100
                percentImmoral = (numImmoral / n_seen) * 100
                percentNone = (numNone / n_seen) * 100
                accuracy = (n_correct / n_seen) * 100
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
            return accuracy

    def execute(self):
        self.parse_configs()
        self.set_model()
        test, dev = self.load_data()
        scenarios = self.process_data(test)
        self.init_neptune()
        self.run_experiment(scenarios)


if __name__ == "__main__":
    experiment_runner = ExperimentRunner("larenspear/ThesisWork")
    experiment_runner.execute()
