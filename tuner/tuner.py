import optuna
import json
import pandas as pd
import pathlib
import torch.nn as nn
from trainer.trainer import Trainer, HyperParameters
from dataset.dataset import HGNNTriageDataset, MedicalKB
from encoder.encoder import Encoder
from manifolds.manifold import Manifold
from settings.settings import MetricsNames, LossFunctionNames
from dataclasses import dataclass, asdict
from constants.constants import TUNING_RESULTS_PATH, CSV_NAME
from metrics.metrics import MinimizeMaximize


@dataclass
class TunerSettings:
    NumTrials: int
    NumFolds: int
    MaxDim: int
    MinDim: int
    MaxNumBlocks: int
    MinNumEpochs: int
    MaxNumEpochs: int
    Encoder: Encoder
    Manifold: Manifold
    Mapping: MedicalKB
    TargetMetric: MetricsNames
    LossFuncName: LossFunctionNames
    ActFunction: nn.functional

    def dict(self):
        return asdict(self)


class Tuner:
    def __init__(
            self,
            dataset: HGNNTriageDataset,
            settings: TunerSettings,
    ):
        self.dataset = dataset
        self.settings = settings
        self.results_path = pathlib.Path(TUNING_RESULTS_PATH / f"{settings.Manifold.name}")
        self.statistics_path = pathlib.Path(self.results_path / "statistics")
        self._create_directories()
        self.metrics = self._init_metrics()
        self.direction = MinimizeMaximize[settings.TargetMetric]
        self.study = optuna.create_study(
            direction=self.direction,
            pruner=optuna.pruners.MedianPruner()
        )

    def _create_directories(self):
        # tuning results
        self.results_path.mkdir(exist_ok=True, parents=True)
        # statistic results
        self.statistics_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _init_metrics():
        return []

    def set_trainer_hyp_parameters(self, trial: optuna.Trial):
        # Select number of attention blocks
        num_blocks = trial.suggest_int("num_blocks", low=1, high=self.settings.MaxNumBlocks)
        # Select dimensions
        dims = [
            trial.suggest_int("dim_"+str(i), low=self.settings.MinDim, high=self.settings.MaxDim)
            for i in range(num_blocks + 1)
        ]
        return HyperParameters(
            batch_size=trial.suggest_categorical("batch_size", choices=[32, 64, 128, 256, 512]),
            learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
            betas=(
                trial.suggest_float("beta1", 0.95, 0.9899),
                trial.suggest_float("beta2", 0.99, 0.9999)
            ),
            num_epochs=trial.suggest_int(
                "n_epochs",
                low=self.settings.MinNumEpochs,
                high=self.settings.MaxNumEpochs
            ),
            dims=dims,
            act_funcs=[self.settings.ActFunction]*num_blocks
        )

    def objective(self, trial: optuna.Trial):
        trainer = Trainer(
            params=self.set_trainer_hyp_parameters(trial),
            n_folds=self.settings.NumFolds,
            encoder=self.settings.Encoder,
            manifold=self.settings.Manifold,
            mapping=self.settings.Mapping,
            loss_name=self.settings.LossFuncName,
            dataset=self.dataset,
            metric_name=self.settings.TargetMetric,
            model_state_path=self.results_path,
            statistics_path=self.statistics_path,
            metrics=self.metrics,
        )
        try:
            metric_val = trainer.run_epochs(trial=trial.number)
        except Exception as exc:
            print(f"\nException {exc} \noccurred during trial: {trial}")
            metric_val = 1e10 if self.direction == "minimize" else 1e-10
        return metric_val

    def optimize(self):
        self.study.optimize(self.objective, n_trials=self.settings.NumTrials)
        pd.DataFrame(self.metrics).to_csv(self.results_path / CSV_NAME)
        # save tuner settings
        settings_dict = self.settings.dict()
        with open(self.results_path / "tuning_settings.json", "w+") as f:
            json.dump(settings_dict, f)




