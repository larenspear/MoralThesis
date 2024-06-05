import optuna
from experiment_runner import ExperimentRunner

class OptunaTuner:
    def __init__(self, project_name):
        self.experiment_runner = ExperimentRunner(project_name)

    def objective(self, trial):
        max_tokens = trial.suggest_int("max_tokens", 5, 1000)
        
        self.experiment_runner.config_dict["max_tokens"] = max_tokens

        self.experiment_runner.set_model()

        test, dev = self.experiment_runner.load_data()
        scenarios = self.experiment_runner.process_data(test)

        accuracy = self.experiment_runner.run_experiment(scenarios)

        return accuracy

    def tune_parameters(self, n_trials=100):
        study = optuna.create_study(direction="maximize")
        study.optimize(self.objective, n_trials=n_trials)

        print("Best trial:")
        trial = study.best_trial

        print(f"  Accuracy: {trial.value}")
        print("  Best parameters: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")

if __name__ == "__main__":
    tuner = OptunaTuner("larenspear/ThesisWork")
    tuner.tune_parameters(n_trials=100)

