import pathlib
import json
import torch
import random
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataclasses import dataclass
from settings.settings import (
    EncoderArgKeys, ActivationFunction,
    LossFunctionNames, ArgKeys, MetricsNames
)
from encoder.encoder import Encoder
from encoder.encoder_utils import save_upload_model_state
from manifolds.manifold import Manifold
from graphs.graph import TrainTestList, ListOfBatches
from utils.utils import import_from_module_by_str
from constants.constants import LossModuleStr
from dataset.dataset import HGNNTriageDataset, MedicalKB
from sklearn.model_selection import KFold
from metrics.metrics import compute_metric, compute_all_metrics


@dataclass
class HyperParameters:
    learning_rate: float
    betas: tuple[float, float]
    dims: list[int]
    act_funcs: list[ActivationFunction]
    num_epochs: int
    batch_size: int


class Trainer(nn.Module):
    def __init__(
            self,
            params: HyperParameters,
            n_folds: int,
            encoder: Encoder(),
            manifold: Manifold,
            mapping: MedicalKB,
            loss_name: LossFunctionNames | str,
            dataset: HGNNTriageDataset,
            metric_name: MetricsNames,
            model_state_path: pathlib.Path,
            statistics_path: pathlib.Path,
            metrics: list,
    ):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.params = params
        self.n_folds = n_folds
        self.metric_name = metric_name
        self.model_state_path = model_state_path
        self.statistics_path = statistics_path
        self.minimize = "penalty" in self.metric_name.value or "loss" in self.metric_name.value
        self.manifold = manifold
        self.encoder = encoder
        self.mapping = mapping
        self.loss_func = import_from_module_by_str(name=LossModuleStr + loss_name.value)
        self.args = {
            EncoderArgKeys.ListEmbeddingDimensions: params.dims,
            EncoderArgKeys.ListActivationFunctions: params.act_funcs,
            EncoderArgKeys.NumberKBEmbeddings: dataset.num_kb_embeddings,
            EncoderArgKeys.KBEmbeddingIndices: dataset.kb_embedding_idxs,
        }
        self.dataset = dataset
        self.metrics = metrics

    def _init_model(self):
        self.model = self.encoder(
            args=self.args, manifold=self.manifold, mapping=self.mapping
        ).to(self.device)

    def _init_optimizer(self):
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.params.learning_rate,
            betas=self.params.betas
        )

    def gradient_step(self, training_batch: TrainTestList, verbose: bool = False) -> float:
        self.optimizer.zero_grad()
        loss = torch.tensor([0.0], dtype=torch.float).to(self.device)
        sex_embs, ag_embs = self.model.compute_sex_age_initial_embeddings()
        kb_embs = self.model.compute_kb_initial_embeddings()
        iterable = tqdm(training_batch, desc="Computing single gradient step") if verbose else training_batch
        for args, graph in iterable:
            args[ArgKeys.InitialSexEmbedding] = torch.cat(
                tensors=tuple(sex_embs[sex] for sex in args[ArgKeys.PatientSex]),
                dim=0
            )
            args[ArgKeys.InitialAgeGroupEmbedding] = ag_embs[args[ArgKeys.InputAgeGroup]]
            args[ArgKeys.InitialKBEmbeddings] = kb_embs[args[ArgKeys.InputAgeGroup]]
            args[ArgKeys.InputLoss] = self.model(graph=graph, args=args)
            loss += self.loss_func(args)
        loss /= len(iterable)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def run_single_epoch(
            self,
            train_data: ListOfBatches
    ) -> float:
        loss = 0.0
        if len(train_data) < 100:
            for training_batch in tqdm(train_data, desc="Running single epoch"):
                loss = self.gradient_step(training_batch)
            return loss
        running_loss = 0.0
        legs = len(train_data) // 100
        extra_data = len(train_data) % 100
        leg_count = 1
        idx = 0
        for training_batch in tqdm(train_data, desc="Running single epoch"):
            idx += 1
            running_loss += self.gradient_step(training_batch)
            if leg_count < legs:
                if idx == 100:
                    running_loss = 0.0
                    idx = 0
                    leg_count += 1
        return running_loss / (100 + extra_data)

    def run_epochs(self, trial: int = 0):
        statistics = dict()
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=0)
        best_metric_of_trial = 1e6 if self.minimize else 1e-6
        best_fold = 0
        for fold, (train_idxs, val_idxs) in enumerate(kf.split(self.dataset.training_list)):
            train_batches, val_batches = self.dataset.create_train_val_batches(
                train_idxs=train_idxs,
                val_idxs=val_idxs,
                batch_size=self.params.batch_size
            )
            self._init_model()
            self._init_optimizer()
            train_losses = []
            val_losses = []
            metric_values = []
            metric_val = 0.0
            for _ in tqdm(range(self.params.num_epochs), desc=f"Trial: {trial}, Fold: {fold}"):
                train_losses.append(self.run_single_epoch(train_batches))
                val_losses.append(compute_metric(batch=val_batches, encoder=self.model, metric_name=MetricsNames.Loss))
                metric_val = compute_metric(batch=val_batches, encoder=self.model, metric_name=self.metric_name)
                metric_values.append(metric_val)
            statistics[fold] = {
                "train_losses": train_losses,
                "val_losses": val_losses,
                self.metric_name.value: metric_values,
            }
            if (
                    (self.minimize and metric_val < best_metric_of_trial) or
                    (not self.minimize and metric_val > best_metric_of_trial)
            ):
                best_metric_of_trial = metric_val
                best_fold = fold
            save_upload_model_state(model=self.model, path=self.model_state_path, trial=trial, fold=fold, upload=False)
        self.save_best_model_state(trial=trial, best_fold=best_fold)
        with open(pathlib.Path(self.statistics_path / f"statistics_trial_{trial}"), "w") as f:
            json.dump(statistics, f)
        # compute all metrics
        mets = self._compute_all_metrics(trial)
        mets["trial"] = trial
        self.metrics.append(mets)
        return best_metric_of_trial

    def save_best_model_state(self, trial: int, best_fold: int) -> None:
        model = save_upload_model_state(
            model=self.model, path=self.model_state_path, trial=trial, fold=best_fold, upload=True
        )
        save_upload_model_state(model=model, path=self.model_state_path, trial=trial, fold=None, upload=False)

    def _compute_all_metrics(self, trial):
        model = save_upload_model_state(self.model, path=self.model_state_path, trial=trial, fold=None, upload=True)
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=0)
        target_fold = random.randint(0, self.n_folds-1)
        for fold, (train_idxs, val_idxs) in enumerate(kf.split(self.dataset.training_list)):
            if fold == target_fold:
                _, val_batches = self.dataset.create_train_val_batches(
                    train_idxs=train_idxs,
                    val_idxs=val_idxs,
                    batch_size=self.params.batch_size
                )
                return compute_all_metrics(batch=val_batches, encoder=model)

