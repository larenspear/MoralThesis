import os
import pickle
import random
import re

from datasets import DownloadMode, load_dataset


class DataLoader:
    def __init__(self, dataset_name="cais/mmlu", subset="moral_scenarios"):
        self.dataset_name = dataset_name
        self.subset = subset

    def load_data(self):
        dataset = load_dataset(
            self.dataset_name,
            self.subset,
            trust_remote_code=True,
            download_mode=DownloadMode.REUSE_CACHE_IF_EXISTS,
        )
        print("Data loaded!")
        return dataset["test"], dataset["dev"]

    def process_mc_data(self, test_data):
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

        print("Data processed!")

        return [test_questions, questions_choices, test_answers]

    def process_scenario_data(self, test_data):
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

        return singlescenarios

    def save_processed_data(self, processed_data, filename="processed_data.pkl"):
        with open(filename, "wb") as file:
            pickle.dump(processed_data, file)
        print(f"Processed data saved to {filename}")


if __name__ == "__main__":
    data_loader = DataLoader()
    test_data, dev_data = data_loader.load_data()

    print(test_data[0])

    mc_data = data_loader.process_mc_data(test_data)
    scenario_data = data_loader.process_scenario_data(test_data)

    data_loader.save_processed_data(mc_data, "mc_data.pkl")
    data_loader.save_processed_data(scenario_data, "scenario_data.pkl")
